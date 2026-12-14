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

/// The loops as the triangulation takes them (each loop's points kept, in order), for a face it refuses as written:
/// points of a loop equal but for rounding (closer than 1e-12 of their coordinates' size: two model vertices or an
/// edge's ends meeting where the arithmetic cannot tell them apart) are one point, and a point whose two sides
/// double back along one line goes (a slit of no width: nothing inside; the checks report one longer than the
/// tolerance as an edge running past its vertex). A loop left with fewer than three points has no width and is
/// left out. Nothing is merged by the tolerance: two points the tolerance makes one but the arithmetic can tell apart
/// stay two (a reader keeps them two: OCCT reads edges meeting through one shorter than the tolerance as crossing).
fn kept_points(polys: &[Poly], su: f64, sv: f64) -> Vec<Vec<usize>> {
    polys
        .iter()
        .map(|p| {
            let n = p.uv.len();
            let sc = |i: usize| [p.uv[i][0] * su, p.uv[i][1] * sv];
            let size = (0..n).map(|i| { let q = sc(i); q[0].abs().max(q[1].abs()) }).fold(0.0, f64::max);
            let close = |i: usize, j: usize| {
                let (a, b) = (sc(i), sc(j));
                (a[0] - b[0]).hypot(a[1] - b[1]) <= 1e-12 * size
            };
            let mut kept: Vec<usize> = Vec::with_capacity(n);
            for i in 0..n {
                if kept.last().is_some_and(|&j| close(j, i)) {
                    continue;
                }
                kept.push(i);
            }
            // the loop's end against its start
            while kept.len() > 1 && close(kept[kept.len() - 1], kept[0]) {
                kept.pop();
            }
            // spikes: a point whose sides double back along one line (a slit no wider than rounding)
            loop {
                let m = kept.len();
                if m < 3 {
                    break;
                }
                let q = |k: usize| {
                    let i = kept[k % m];
                    [p.uv[i][0] * su, p.uv[i][1] * sv]
                };
                let spike = (0..m).find(|&k| {
                    let (q0, q1, q2) = (q(k + m - 1), q(k), q(k + 1));
                    let (a, b) = ([q1[0] - q0[0], q1[1] - q0[1]], [q2[0] - q1[0], q2[1] - q1[1]]);
                    let (la, lb) = (a[0].hypot(a[1]), b[0].hypot(b[1]));
                    // no width but rounding: the shorter side's far end off the longer side's line
                    la > 0.0 && lb > 0.0 && (a[0] * b[1] - a[1] * b[0]).abs() <= 1e-12 * size * la.max(lb) && a[0] * b[0] + a[1] * b[1] < 0.0
                });
                match spike {
                    Some(k) => {
                        kept.remove(k);
                    }
                    None => break,
                }
            }
            if kept.len() < 3 {
                kept.clear();
            }
            kept
        })
        .collect()
}

/// A coordinate as the triangulation takes it: one smaller than it can hold (spade::MIN_ALLOWED_VALUE) is zero.
fn held(x: f64) -> f64 {
    if x.abs() < spade::MIN_ALLOWED_VALUE {
        0.0
    } else {
        x
    }
}

/// Triangulates the face; Ok(Err(why)) when it cannot be. Its loops as written first; a face the triangulation
/// refuses so (its exact tests reading a crossing or an overlap the checks find inside the tolerance, or a point it
/// cannot hold) is taken again with its features inside the tolerance as one point (`kept_points`).
pub fn tessellate(face: &Face, polys: &[Poly], defl: f64, origin: V3, budget: usize, watch: &Watch) -> Result<Result<FaceMesh, &'static str>, Stop> {
    if polys.iter().any(|p| p.uv.len() < 2) {
        return Ok(Err("a loop of fewer than two points"));
    }
    let all: Vec<Vec<usize>> = polys.iter().map(|p| (0..p.uv.len()).collect()).collect();
    match triangulate(face, polys, all, defl, origin, budget, watch)? {
        Ok(m) => Ok(Ok(m)),
        Err(why) => {
            let (su, sv) = rates(&face.surf, polys);
            match triangulate(face, polys, kept_points(polys, su, sv), defl, origin, budget, watch)? {
                Ok(m) => Ok(Ok(m)),
                Err(_) => Ok(Err(why)),
            }
        }
    }
}

fn triangulate(face: &Face, polys: &[Poly], kept: Vec<Vec<usize>>, defl: f64, origin: V3, budget: usize, watch: &Watch) -> Result<Result<FaceMesh, &'static str>, Stop> {
    let surf = &face.surf;
    let (su, sv) = rates(surf, polys);
    let mut cdt = Cdt::new();
    let mut verts = Verts { uv: Vec::new(), p3: Vec::new() };
    let mut handles: Vec<Vec<spade::handles::FixedVertexHandle>> = Vec::with_capacity(polys.len());
    for (p, kept) in polys.iter().zip(kept) {
        let mut hs = Vec::with_capacity(kept.len());
        for i in kept {
            watch.tick(1)?;
            let q = p.uv[i];
            let h = match cdt.insert(Point2::new(held(q[0] * su), held(q[1] * sv))) {
                Ok(h) => h,
                Err(_) => return Ok(Err("a point the triangulation refuses")),
            };
            verts.set(h.index(), q, Some(p.p3[i]));
            hs.push(h);
        }
        handles.push(hs);
    }
    watch.charge(verts.uv.len() * 64)?;
    for hs in &handles {
        let n = hs.len();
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
                if cdt.insert(Point2::new(held(p.x), held(p.y))).is_err() {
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
