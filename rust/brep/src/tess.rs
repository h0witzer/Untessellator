//! A face as triangles: its loops (the shared edge samples, js boundary.rs) constrained in its parameters, scaled to
//! about model units by the surface's mean rates, triangulated (spade's constrained Delaunay), the triangles outside
//! the loops left out; then refined, the boundary kept as it is, until every triangle's middle is within the
//! deflection of the surface. Its volume and area are integrated over the surface itself on those triangles (a
//! six-point rule per triangle in the parameters), so they are the surface's, not the chords'.
//!
//! A face whose loops cross in its parameters cannot be triangulated: that is the verdict, as a kernel that cannot
//! tessellate a face gives it.

use crate::boundary::Poly;
use crate::check::rates;
use crate::math::*;
use crate::model::Face;
use crate::surface::Surf;
use crate::watch::{Stop, Watch};
use spade::{AngleLimit, ConstrainedDelaunayTriangulation, Point2, RefinementParameters, Triangulation};
use std::collections::HashSet;

type Cdt = ConstrainedDelaunayTriangulation<Point2<f64>>;

/// The most an edge's chord turns, in radians, whatever the deflection: knit/preview.js's angle for OCCT's mesher (about
/// 7 degrees, so a hole small against the part is still drawn round).
pub const ANGLE: f64 = 0.12;

pub struct FaceMesh {
    /// triangles, each outward (by the face's sense)
    pub tris: Vec<[V3; 3]>,
    /// the surface's outward normal at each corner
    pub normals: Vec<[V3; 3]>,
    pub volume: f64,
    pub area: f64,
    /// triangles facing against the surface (a B-spline folding under the face)
    pub folds: usize,
}

// Dunavant's degree-4 rule: barycentric points and weights (summing to 1)
const RULE: [([f64; 3], f64); 6] = [
    ([0.108103018168070, 0.445948490915965, 0.445948490915965], 0.223381589678011),
    ([0.445948490915965, 0.108103018168070, 0.445948490915965], 0.223381589678011),
    ([0.445948490915965, 0.445948490915965, 0.108103018168070], 0.223381589678011),
    ([0.816847572980459, 0.091576213509771, 0.091576213509771], 0.109951743655322),
    ([0.091576213509771, 0.816847572980459, 0.091576213509771], 0.109951743655322),
    ([0.091576213509771, 0.091576213509771, 0.816847572980459], 0.109951743655322),
];

struct Verts {
    uv: Vec<V2>,
    /// the boundary's own 3D points (None: an inner point, on the surface)
    p3: Vec<Option<V3>>,
}

impl Verts {
    fn set(&mut self, i: usize, uv: V2, p3: Option<V3>) {
        if i >= self.uv.len() {
            self.uv.resize(i + 1, [f64::NAN; 2]);
            self.p3.resize(i + 1, None);
        }
        if self.uv[i][0].is_nan() {
            self.uv[i] = uv;
            self.p3[i] = p3;
        }
    }
}

/// Triangulates the face; Ok(Err(why)) when it cannot be.
pub fn tessellate(face: &Face, polys: &[Poly], defl: f64, origin: V3, budget: usize, watch: &Watch) -> Result<Result<FaceMesh, &'static str>, Stop> {
    let surf = &face.surf;
    let (su, sv) = rates(surf, polys);
    let mut cdt = Cdt::new();
    let mut verts = Verts { uv: Vec::new(), p3: Vec::new() };
    let mut handles: Vec<Vec<spade::handles::FixedVertexHandle>> = Vec::with_capacity(polys.len());
    for p in polys {
        let mut hs = Vec::with_capacity(p.uv.len());
        for (q, x) in p.uv.iter().zip(&p.p3) {
            watch.tick(1)?;
            let h = match cdt.insert(Point2::new(q[0] * su, q[1] * sv)) {
                Ok(h) => h,
                Err(_) => return Ok(Err("a point the triangulation refuses")),
            };
            verts.set(h.index(), *q, Some(*x));
            hs.push(h);
        }
        handles.push(hs);
    }
    watch.charge(verts.uv.len() * 64)?;
    for hs in &handles {
        let n = hs.len();
        if n < 2 {
            return Ok(Err("a loop of fewer than two points"));
        }
        for i in 0..n {
            watch.tick(1)?;
            let (a, b) = (hs[i], hs[(i + 1) % n]);
            if a == b || cdt.exists_constraint(a, b) {
                continue;
            }
            if cdt.try_add_constraint(a, b).is_empty() {
                return Ok(Err("its loops cross in its parameters"));
            }
        }
    }
    let plane = matches!(surf, Surf::Plane(..));
    // the largest triangle that keeps to the deflection where the surface bends most (analytic surfaces)
    let mut max_area: Option<f64> = None;
    if !plane {
        let mut rho = f64::INFINITY;
        for p in polys {
            for q in p.uv.iter().step_by((p.uv.len() / 32).max(1)) {
                if let Some(r) = surf.bend_radius(*q) {
                    rho = rho.min(r);
                }
            }
        }
        // the face's own size in the scaled parameters
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in polys {
            for q in &p.uv {
                lo = [lo[0].min(q[0] * su), lo[1].min(q[1] * sv)];
                hi = [hi[0].max(q[0] * su), hi[1].max(q[1] * sv)];
            }
        }
        let box_area = ((hi[0] - lo[0]) * (hi[1] - lo[1])).max(1e-300);
        let a = if rho.is_finite() {
            let l = (8.0 * rho * defl).sqrt().max(defl);
            0.43 * l * l
        } else {
            box_area / 64.0
        };
        // no more triangles than the budget gives this face
        max_area = Some(a.max(2.0 * box_area / budget.max(16) as f64));
    }
    let refine = |cdt: &mut Cdt, area: Option<f64>, angle: f64| -> HashSet<usize> {
        let mut params = RefinementParameters::<f64>::new()
            .exclude_outer_faces(true)
            .keep_constraint_edges()
            .with_angle_limit(AngleLimit::from_deg(angle))
            .with_max_additional_vertices(budget);
        if let Some(a) = area {
            params = params.with_max_allowed_area(a);
        }
        cdt.refine(params).excluded_faces.iter().map(|f| f.index()).collect()
    };
    let debug = std::env::var("BREP_DEBUG").is_ok();
    if debug {
        eprintln!("before refine: {} vertices, {} inner faces, {} constraints, rates {su} {sv}", cdt.num_vertices(), cdt.num_inner_faces(), cdt.num_constraints());
    }
    let mut outside = refine(&mut cdt, max_area, if plane { 0.0 } else { 20.0 });
    if debug {
        eprintln!("after refine: {} vertices, {} inner faces, {} outside, max_area {:?}", cdt.num_vertices(), cdt.num_inner_faces(), outside.len(), max_area);
    }
    // deviation rounds: a triangle whose middle is off the surface by more than the deflection gets a point there
    if !plane {
        for _round in 0..10 {
            let mut add: Vec<Point2<f64>> = Vec::new();
            for fh in cdt.inner_faces() {
                if outside.contains(&fh.fix().index()) {
                    continue;
                }
                watch.tick(1)?;
                let vs = fh.vertices();
                let pos = vs.map(|v| v.position());
                let uvs = pos.map(|p| [p.x / su, p.y / sv]);
                let ids = vs.map(|v| v.fix().index());
                let p3 = [0, 1, 2].map(|k| corner(&verts, surf, ids[k], uvs[k]));
                let n = cross(sub(p3[1], p3[0]), sub(p3[2], p3[0]));
                let nn = norm(n);
                if !(nn > 0.0) {
                    continue;
                }
                let m = [(uvs[0][0] + uvs[1][0] + uvs[2][0]) / 3.0, (uvs[0][1] + uvs[1][1] + uvs[2][1]) / 3.0];
                let off = dot(sub(surf.point(m), p3[0]), n).abs() / nn;
                if off > defl {
                    add.push(Point2::new((pos[0].x + pos[1].x + pos[2].x) / 3.0, (pos[0].y + pos[1].y + pos[2].y) / 3.0));
                }
            }
            if add.is_empty() || cdt.num_vertices() + add.len() > budget * 2 {
                break;
            }
            watch.charge(add.len() * 64)?;
            for p in add {
                watch.tick(1)?;
                if cdt.insert(p).is_err() {
                    return Ok(Err("a point the triangulation refuses"));
                }
            }
            outside = refine(&mut cdt, None, 20.0);
        }
    }
    // the triangles inside, outward, with the surface integrated over each
    let sgn = if face.sense { 1.0 } else { -1.0 };
    let mut out = FaceMesh { tris: Vec::new(), normals: Vec::new(), volume: 0.0, area: 0.0, folds: 0 };
    for fh in cdt.inner_faces() {
        if outside.contains(&fh.fix().index()) {
            continue;
        }
        watch.tick(1)?;
        let vs = fh.vertices();
        let uvs = vs.map(|v| {
            let p = v.position();
            let i = v.fix().index();
            if i < verts.uv.len() && !verts.uv[i][0].is_nan() {
                verts.uv[i]
            } else {
                [p.x / su, p.y / sv]
            }
        });
        let ids = vs.map(|v| v.fix().index());
        let p3 = [0, 1, 2].map(|k| corner(&verts, surf, ids[k], uvs[k]));
        let a2 = (uvs[1][0] - uvs[0][0]) * (uvs[2][1] - uvs[0][1]) - (uvs[1][1] - uvs[0][1]) * (uvs[2][0] - uvs[0][0]);
        let (mut vol, mut area) = (0.0, 0.0);
        for (b, w) in RULE {
            let q = [b[0] * uvs[0][0] + b[1] * uvs[1][0] + b[2] * uvs[2][0], b[0] * uvs[0][1] + b[1] * uvs[1][1] + b[2] * uvs[2][1]];
            let (s, du, dv) = surf.eval(q[0], q[1]);
            let n = cross(du, dv);
            vol += w * dot(sub(s, origin), n) / 3.0;
            area += w * norm(n);
        }
        out.volume += sgn * vol * a2 / 2.0;
        out.area += area * a2.abs() / 2.0;
        let nrm = uvs.map(|q| scale(surf.normal(q), sgn));
        // a triangle facing against the surface where it is (by its centroid's normal)
        let tn = cross(sub(p3[1], p3[0]), sub(p3[2], p3[0]));
        let m = [(uvs[0][0] + uvs[1][0] + uvs[2][0]) / 3.0, (uvs[0][1] + uvs[1][1] + uvs[2][1]) / 3.0];
        if dot(tn, surf.normal(m)) * a2.signum() < 0.0 && norm(tn) > 1e-12 * defl * defl {
            out.folds += 1;
        }
        if face.sense {
            out.tris.push(p3);
            out.normals.push(nrm);
        } else {
            out.tris.push([p3[0], p3[2], p3[1]]);
            out.normals.push([nrm[0], nrm[2], nrm[1]]);
        }
    }
    if out.tris.is_empty() {
        return Ok(Err("no triangles inside its loops"));
    }
    watch.charge(out.tris.len() * 144)?;
    Ok(Ok(out))
}

fn corner(verts: &Verts, surf: &Surf, i: usize, uv: V2) -> V3 {
    match verts.p3.get(i).copied().flatten() {
        Some(p) => p,
        None => surf.point(uv),
    }
}
