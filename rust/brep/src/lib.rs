//! Untessellator's own B-rep judge: the face path's solids (js/subd/faceSolid.js) checked and tessellated without a
//! geometry kernel. `judge` takes the solids as JSON (the record js/subd/faceStep.js writes as STEP) and gives one
//! verdict: closed, valid, every face tessellated; the problems found, each naming its face, edge or vertex; each
//! solid's volume and area integrated over its surfaces; and, when asked, the triangles (the studio's preview).
//!
//! It answers what OCCT's STEP reader, BRepCheck and BRepMesh answer for the face path today (js/knit/facePath.js),
//! measured against the tolerance the file declares and not healed on the way.

pub mod boundary;
pub mod check;
pub mod field;
pub mod math;
pub mod model;
pub mod nurbs;
pub mod step;
pub mod surface;
pub mod tess;
pub mod watch;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

use boundary::{polygons, Edges};
use check::{check_solid, warning, Problem};
use math::*;
use model::{Doc, Solid};
use serde::Serialize;
use std::collections::BTreeMap;
use watch::Watch;

pub struct Options {
    /// the tessellation's deflection, as a part of the solids' diagonal (the studio's preview: 1e-3)
    pub deflection: f64,
    /// most points added inside one face
    pub face_budget: usize,
    /// keep the triangles
    pub mesh: bool,
    /// problems listed (all are counted)
    pub max_problems: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { deflection: 1e-3, face_budget: 20000, mesh: false, max_problems: 200 }
    }
}

#[derive(Serialize, Default)]
pub struct SolidReport {
    pub name: String,
    pub faces: usize,
    pub edges: usize,
    pub tolerance: f64,
    /// the tolerance over the part's diagonal (a loose tolerance hides gaps a reader then closes)
    pub tolerance_ratio: f64,
    pub closed: bool,
    pub valid: bool,
    pub volume: f64,
    pub area: f64,
    pub triangles: usize,
}

#[derive(Default)]
pub struct Mesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    /// per triangle: its face, counted across the solids in order
    pub face: Vec<u32>,
    /// the edges (seams left out) as segments along the tessellation's own boundary points, 6 a segment
    pub edges: Vec<f32>,
}

#[derive(Serialize, Default)]
pub struct Report {
    pub ok: bool,
    pub closed: bool,
    pub valid: bool,
    pub tessellated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub solids: Vec<SolidReport>,
    /// each face's surface, counted across the solids in order (plane, cylinder, cone, sphere, torus, bspline)
    pub types: Vec<&'static str>,
    /// each face's area (integrated over its surface), in the same order; 0 for a face not tessellated
    pub areas: Vec<f64>,
    /// each face's share of its solid's volume (integrated over its surface, about the solid's origin: the mean of its
    /// points), in the same order; 0 for a face not tessellated
    pub volumes: Vec<f64>,
    pub counts: BTreeMap<&'static str, usize>,
    /// the worst of each measure, in model units
    pub worst: BTreeMap<&'static str, f64>,
    /// [solid, face] of every face a problem names (warnings left out)
    pub bad_faces: Vec<[usize; 2]>,
    /// [solid, face, why]
    pub untessellated: Vec<(usize, usize, &'static str)>,
    pub problems: Vec<Problem>,
    pub folds: usize,
    pub volume: f64,
    pub area: f64,
    pub triangles: usize,
    pub ms: f64,
    pub peak_bytes: usize,
    #[serde(skip)]
    pub mesh: Option<Mesh>,
}

/// The solids' diagonal (their vertices' box).
fn diagonal(solids: &[Solid]) -> f64 {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for s in solids {
        for p in &s.points {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let d = dist(lo, hi);
    if d.is_finite() && d > 0.0 {
        d
    } else {
        1.0
    }
}

/// The verdict on a document of solids.
pub fn judge(doc: &Doc, opts: &Options, watch: &Watch) -> Report {
    let t0 = watch::now_ms();
    let mut r = Report::default();
    let solids = match doc.solids.iter().enumerate().map(|(i, s)| Solid::from_input(s, i)).collect::<Result<Vec<_>, _>>() {
        Ok(s) => s,
        Err(e) => {
            r.error = Some(e);
            return r;
        }
    };
    let diag = doc.diag.filter(|d| *d > 0.0).unwrap_or_else(|| diagonal(&solids));
    let defl = opts.deflection * diag;
    let mut problems: Vec<Problem> = Vec::new();
    let mut worst: BTreeMap<&'static str, f64> = BTreeMap::new();
    let mut mesh = if opts.mesh { Some(Mesh::default()) } else { None };
    let mut face_base = 0u32;
    let mut stopped = None;
    for (si, solid) in solids.iter().enumerate() {
        let mut sr = SolidReport { name: solid.name.clone(), faces: solid.faces.len(), edges: solid.edges.len(), tolerance: solid.tol, tolerance_ratio: solid.tol / diag.max(1e-300), ..Default::default() };
        // the volume about the solid's own middle (fewer digits lost)
        let origin = {
            let n = solid.points.len().max(1) as f64;
            solid.points.iter().fold([0.0; 3], |a, p| add(a, scale(*p, 1.0 / n)))
        };
        let run = || -> Result<(Vec<Problem>, Vec<(&'static str, f64)>, Vec<Result<tess::FaceMesh, &'static str>>, Vec<Vec<V3>>), watch::Stop> {
            let mut edges = Edges::new(solid);
            edges.sample(defl, watch)?;
            // (whether curves cross is geometry, not tolerance: split down to a millionth of the part's size)
            edges.untangle(1e-6 * diag, watch)?;
            let polys: Vec<_> = (0..solid.faces.len()).map(|f| polygons(&edges, f)).collect();
            let found = check_solid(si, &edges, &polys, watch)?;
            // the tessellator's loops: crossings inside a vertex's tolerance sphere cleared
            edges.clear_at_vertices(solid.tol, watch)?;
            let polys: Vec<_> = (0..solid.faces.len()).map(|f| polygons(&edges, f)).collect();
            // the preview's edges: each edge's samples as the faces' loops have them (seams are not drawn)
            let lines: Vec<Vec<V3>> = if opts.mesh {
                (0..solid.edges.len()).filter(|&e| solid.edges[e].seam.is_none()).map(|e| edges.ts[e].iter().map(|&t| edges.joined(e, t)).collect()).collect()
            } else {
                Vec::new()
            };
            let mut meshes = Vec::with_capacity(solid.faces.len());
            for (f, face) in solid.faces.iter().enumerate() {
                let whole = boundary::complete_domain(face, &polys[f], defl, solid.tol);
                meshes.push(tess::tessellate(face, whole.as_deref().unwrap_or(&polys[f]), defl, origin, opts.face_budget, watch)?);
            }
            Ok((found.problems, found.worst, meshes, lines))
        };
        match run() {
            Err(s) => {
                stopped = Some(s);
                r.solids.push(sr);
                break;
            }
            Ok((ps, w, meshes, lines)) => {
                if let Some(out) = mesh.as_mut() {
                    for line in &lines {
                        for k in 1..line.len() {
                            if dist(line[k - 1], line[k]) > 0.0 {
                                out.edges.extend(line[k - 1].iter().chain(line[k].iter()).map(|x| *x as f32));
                            }
                        }
                    }
                }
                for (k, x) in w {
                    let e = worst.entry(k).or_insert(0.0);
                    *e = e.max(x);
                }
                sr.closed = !ps.iter().any(|p| matches!(p.kind, "free_edge" | "nonmanifold_edge" | "loop_open"));
                sr.valid = sr.closed && !ps.iter().any(|p| !warning(p.kind));
                for (f, m) in meshes.into_iter().enumerate() {
                    r.areas.push(m.as_ref().map(|m| m.area).unwrap_or(0.0));
                    r.volumes.push(m.as_ref().map(|m| m.volume).unwrap_or(0.0));
                    match m {
                        Err(why) => {
                            r.untessellated.push((si, f, why));
                            sr.valid = false;
                        }
                        Ok(m) => {
                            sr.volume += m.volume;
                            sr.area += m.area;
                            sr.triangles += m.tris.len();
                            r.folds += m.folds;
                            if m.folds > 0 {
                                problems.push(Problem { kind: "fold", solid: si, face: Some(f), edge: None, vertex: None, value: m.folds as f64, limit: 0.0, warning: true });
                            }
                            if let Some(out) = mesh.as_mut() {
                                for (t, n) in m.tris.iter().zip(&m.normals) {
                                    for k in 0..3 {
                                        out.positions.extend(t[k].iter().map(|x| *x as f32));
                                        out.normals.extend(n[k].iter().map(|x| *x as f32));
                                    }
                                    out.face.push(face_base + f as u32);
                                }
                            }
                        }
                    }
                }
                problems.extend(ps);
            }
        }
        face_base += solid.faces.len() as u32;
        r.types.extend(solid.faces.iter().map(|f| f.surf.kind()));
        r.volume += sr.volume;
        r.area += sr.area;
        r.triangles += sr.triangles;
        r.solids.push(sr);
    }
    r.stopped = stopped.map(|s| s.name());
    for p in &problems {
        *r.counts.entry(p.kind).or_insert(0) += 1;
        if !warning(p.kind) {
            if let Some(f) = p.face {
                if !r.bad_faces.contains(&[p.solid, f]) {
                    r.bad_faces.push([p.solid, f]);
                }
            }
        }
    }
    for &(s, f, _) in &r.untessellated {
        if !r.bad_faces.contains(&[s, f]) {
            r.bad_faces.push([s, f]);
        }
    }
    r.bad_faces.sort();
    problems.sort_by(|a, b| warning(a.kind).cmp(&warning(b.kind)).then((b.value / b.limit.max(1e-300)).total_cmp(&(a.value / a.limit.max(1e-300)))));
    problems.truncate(opts.max_problems);
    r.problems = problems;
    r.worst = worst;
    r.closed = r.stopped.is_none() && r.solids.iter().all(|s| s.closed);
    r.valid = r.closed && r.solids.iter().all(|s| s.valid);
    r.tessellated = r.stopped.is_none() && r.untessellated.is_empty();
    r.ok = r.closed && r.valid && r.tessellated;
    r.mesh = mesh;
    r.peak_bytes = watch.peak();
    r.ms = watch::now_ms() - t0;
    r
}

/// The verdict on solids given as JSON text.
pub fn judge_json(text: &str, opts: &Options, watch: &Watch) -> Report {
    match serde_json::from_str::<Doc>(text) {
        Ok(doc) => judge(&doc, opts, watch),
        Err(e) => Report { error: Some(format!("unreadable: {e}")), ..Default::default() },
    }
}

/// One face's loops in its parameters as the checks and the tessellator see them: per loop, its points (u, v), the
/// edge each lies on, and whether that edge's pcurves are written (debugging).
pub fn face_loops(doc: &Doc, solid: usize, face: usize, deflection: f64) -> Result<serde_json::Value, String> {
    let solids = doc.solids.iter().enumerate().map(|(i, s)| Solid::from_input(s, i)).collect::<Result<Vec<_>, _>>()?;
    let diag = doc.diag.filter(|d| *d > 0.0).unwrap_or_else(|| diagonal(&solids));
    let s = solids.get(solid).ok_or("no such solid")?;
    let mut edges = Edges::new(s);
    edges.sample(deflection * diag, &Watch::none()).map_err(|e| e.name().to_string())?;
    edges.untangle(1e-6 * diag, &Watch::none()).map_err(|e| e.name().to_string())?;
    let before = {
        let polys = polygons(&edges, face);
        let sc = crate::boundary::scaled(&s.faces[face].surf, &polys);
        crate::boundary::crossings(&sc, &Watch::none()).map_err(|e| e.name().to_string())?.into_iter().map(|(a, b)| {
            let h = crate::boundary::hook(&sc, &polys, a, b, s.tol);
            serde_json::json!({ "a": [a.0, a.1], "b": [b.0, b.1], "use_a": polys[a.0].use_of[a.1], "use_b": polys[b.0].use_of[b.1], "hook": h.map(|h| serde_json::json!({ "vertex": h.vertex, "vertices": h.vertices, "cut": h.cut.len(), "reach": h.reach })) })
        }).collect::<Vec<_>>()
    };
    edges.clear_at_vertices(s.tol, &Watch::none()).map_err(|e| e.name().to_string())?;
    let polys = polygons(&edges, face);
    let f = &s.faces[face];
    let sc = crate::boundary::scaled(&f.surf, &polys);
    let xs: Vec<serde_json::Value> = crate::boundary::crossings(&sc, &Watch::none()).map_err(|e| e.name().to_string())?.into_iter().map(|(a, b)| {
        let h = crate::boundary::hook(&sc, &polys, a, b, s.tol);
        serde_json::json!({ "a": [a.0, a.1], "b": [b.0, b.1], "hook": h.map(|h| serde_json::json!({ "vertex": h.vertex, "vertices": h.vertices, "cut": h.cut.len(), "reach": h.reach })) })
    }).collect();
    let whole = boundary::complete_domain(f, &polys, deflection * diag, s.tol);
    let tess = match tess::tessellate(f, whole.as_deref().unwrap_or(&polys), deflection * diag, [0.0; 3], 20000, &Watch::none()) {
        Ok(Ok(m)) => serde_json::json!({ "triangles": m.tris.len(), "area": m.area, "volume": m.volume, "folds": m.folds }),
        Ok(Err(why)) => serde_json::json!({ "error": why }),
        Err(stop) => serde_json::json!({ "stopped": stop.name() }),
    };
    let loops: Vec<serde_json::Value> = polys.iter().zip(&f.loops).map(|(p, l)| {
        let pts: Vec<serde_json::Value> = p.uv.iter().zip(&p.use_of).map(|(q, k)| {
            let u = &l.uses[*k];
            serde_json::json!([q[0], q[1], u.e, u.fwd, s.edges[u.e].written_pcurves()])
        }).collect();
        serde_json::json!({ "outer": p.outer, "gaps": p.gaps, "points": pts })
    }).collect();
    Ok(serde_json::json!({ "kind": f.surf.kind(), "sense": f.sense, "tol": s.tol, "tess": tess, "before": before, "crossings": xs, "loops": loops }))
}

/// How far each point (x, y, z in turn) is from the surface of face `face` (counted across the solids in order), the
/// whole surface, not only the face (a B-spline's within its net).
pub fn face_distances(solids: &[Solid], face: usize, pts: &[f64]) -> Option<Vec<f64>> {
    let mut f = face;
    for s in solids {
        if f < s.faces.len() {
            let surf = &s.faces[f].surf;
            return Some(pts.chunks_exact(3).map(|p| surf.distance([p[0], p[1], p[2]], None)).collect());
        }
        f -= s.faces.len();
    }
    None
}

/// The solids of a document, for face_distances.
pub fn solids_of(doc: &Doc) -> Result<Vec<Solid>, String> {
    doc.solids.iter().enumerate().map(|(i, s)| Solid::from_input(s, i)).collect()
}
