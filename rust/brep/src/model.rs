//! The solids as the face path builds them (js/subd/faceSolid.js, the record js/subd/faceStep.js writes), read from
//! JSON, and in the form the checks and the tessellator work on.
//!
//! A solid: vertex points; faces, each a surface (an analytic one framed as STEP frames it, or a B-spline), its sense
//! (true: its outward normal is Su x Sv) and its bounds (loops of edges, each used forward or backward); edges, each
//! from vertex v0 to v1 along its 3D curve (a cubic B-spline over [0, 1]; or an exact line or circle, as which it is
//! written, the B-spline then the in-memory curve its pcurves were fitted on) with a pcurve on each face it bounds
//! at the same parameter, or a seam with two pcurves on one face (the first for its forward use).

use crate::math::*;
use crate::nurbs::{Curve2, Curve3, Surface as BSurf};
use crate::surface::{Frame, Surf};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Doc {
    #[serde(default)]
    pub stem: Option<String>,
    /// the product's name in a written file
    #[serde(default)]
    pub name: Option<String>,
    /// a written file's time stamp (ISO 8601)
    #[serde(default)]
    pub stamp: Option<String>,
    #[serde(default)]
    pub diag: Option<f64>,
    /// how many problems the report lists (all are counted; default 200)
    #[serde(default)]
    pub max_problems: Option<usize>,
    pub solids: Vec<SolidIn>,
}

#[derive(Deserialize)]
pub struct SolidIn {
    #[serde(default)]
    pub name: Option<String>,
    pub tolerance: f64,
    pub points: Vec<V3>,
    pub faces: Vec<FaceIn>,
    pub edges: Vec<EdgeIn>,
    /// the solid's shells as face lists, the first its outside, the rest voids (absent: all faces, one shell)
    #[serde(default)]
    pub shells: Option<Vec<Vec<usize>>>,
}

#[derive(Deserialize)]
pub struct FaceIn {
    pub params: ParamsIn,
    pub sense: bool,
    pub bounds: Vec<BoundIn>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum ParamsIn {
    Analytic { analytic: AnalyticIn },
    Spline(SplineIn),
}

#[derive(Deserialize)]
pub struct AnalyticIn {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(rename = "C")]
    pub c: V3,
    pub z: V3,
    pub x: V3,
    #[serde(rename = "R", default)]
    pub big_r: Option<f64>,
    #[serde(default)]
    pub r: Option<f64>,
    #[serde(default)]
    pub angle: Option<f64>,
}

#[derive(Deserialize)]
pub struct SplineIn {
    pub poles: Vec<Vec<V3>>,
    pub tu: Vec<f64>,
    pub tv: Vec<f64>,
    #[serde(default)]
    pub pu: Option<usize>,
    #[serde(default)]
    pub pv: Option<usize>,
    /// a rational surface's weights, as the poles (u rows)
    #[serde(default)]
    pub weights: Option<Vec<Vec<f64>>>,
}

#[derive(Deserialize)]
pub struct BoundIn {
    pub outer: bool,
    #[serde(default)]
    pub edges: Vec<UseIn>,
    /// a bound that is one vertex (VERTEX_LOOP: a cone's apex, a sphere's pole), in place of edges
    #[serde(default)]
    pub vertex: Option<usize>,
}

#[derive(Deserialize)]
pub struct UseIn {
    pub e: usize,
    pub forward: bool,
}

#[derive(Deserialize)]
pub struct EdgeIn {
    pub v0: usize,
    pub v1: usize,
    #[serde(default)]
    pub curve: Option<CurveIn>,
    #[serde(default)]
    pub exact: Option<ExactIn>,
    #[serde(default)]
    pub pcurves: Vec<PcIn>,
    #[serde(default)]
    pub seam: Option<SeamIn>,
    /// an edge of no length (a cone's apex, a sphere's pole, as some readers keep them): never written
    #[serde(default)]
    pub degenerate: bool,
}

#[derive(Deserialize)]
pub struct CurveIn {
    pub p: usize,
    pub knots: Vec<f64>,
    pub poles: Vec<Vec<f64>>,
    /// a rational curve's weights
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
}

#[derive(Deserialize)]
pub struct PcIn {
    pub face: usize,
    pub pc: CurveIn,
    #[serde(default)]
    pub rev: bool,
}

#[derive(Deserialize)]
pub struct SeamIn {
    pub face: usize,
    #[serde(default)]
    pub pcurves: Vec<CurveIn>,
}

#[derive(Deserialize)]
pub struct ExactIn {
    #[serde(default)]
    pub line: Option<LineIn>,
    #[serde(default)]
    pub circle: Option<CircleIn>,
    #[serde(default)]
    pub ellipse: Option<EllipseIn>,
}

#[derive(Deserialize)]
pub struct LineIn {
    pub o: V3,
    pub d: V3,
    /// the length of the written VECTOR (any positive number; the edge's own length where known)
    #[serde(default)]
    pub len: Option<f64>,
}

#[derive(Deserialize)]
pub struct CircleIn {
    pub c: V3,
    pub n: V3,
    pub r: f64,
    pub x: V3,
}

/// c + a cos t x + b sin t (n x x), a the major radius
#[derive(Deserialize)]
pub struct EllipseIn {
    pub c: V3,
    pub n: V3,
    pub x: V3,
    pub a: f64,
    pub b: f64,
}

/// An exact edge curve, as written (LINE or CIRCLE), with no pcurves in the file.
#[derive(Clone, Debug)]
pub enum Exact {
    Line { o: V3, d: V3 },
    /// round n from x: c + r (cos a x + sin a (n x x))
    Circle { c: V3, n: V3, x: V3, y: V3, r: f64 },
    /// round n from x: c + ra cos t x + rb sin t (n x x), t the eccentric angle (STEP's parameter)
    Ellipse { c: V3, x: V3, y: V3, ra: f64, rb: f64 },
}

impl Exact {
    pub fn project(&self, p: V3) -> V3 {
        match self {
            Exact::Line { o, d } => add(*o, scale(*d, dot(sub(p, *o), *d))),
            Exact::Circle { c, n, x, y, r } => {
                let q = sub(p, *c);
                let a = dot(q, *y).atan2(dot(q, *x));
                let _ = n;
                comb(*c, r * a.cos(), *x, r * a.sin(), *y)
            }
            Exact::Ellipse { .. } => self.at_angle(self.angle(p)),
        }
    }
    /// A circle's angle of a point; an ellipse's eccentric angle of its nearest point (in (-pi, pi]).
    pub fn angle(&self, p: V3) -> f64 {
        match self {
            Exact::Circle { c, x, y, .. } => {
                let q = sub(p, *c);
                dot(q, *y).atan2(dot(q, *x))
            }
            Exact::Line { o, d } => dot(sub(p, *o), *d),
            Exact::Ellipse { c, x, y, ra, rb } => {
                // Newton on (E(t) - q) . E'(t) = 0 in the ellipse's plane, from the point's own eccentric angle
                let q = sub(p, *c);
                let (u, v) = (dot(q, *x), dot(q, *y));
                let mut t = (v / rb).atan2(u / ra);
                for _ in 0..30 {
                    let (s, k) = t.sin_cos();
                    let g = (ra * ra - rb * rb) * s * k - u * ra * s + v * rb * k;
                    let h = (ra * ra - rb * rb) * (k * k - s * s) - u * ra * k - v * rb * s;
                    if h == 0.0 {
                        break;
                    }
                    let step = g / h;
                    t -= step;
                    if step.abs() < 1e-15 {
                        break;
                    }
                }
                (t.sin()).atan2(t.cos())
            }
        }
    }
    pub fn at_angle(&self, a: f64) -> V3 {
        match self {
            Exact::Circle { c, x, y, r, .. } => comb(*c, r * a.cos(), *x, r * a.sin(), *y),
            Exact::Line { o, d } => add(*o, scale(*d, a)),
            Exact::Ellipse { c, x, y, ra, rb } => comb(*c, ra * a.cos(), *x, rb * a.sin(), *y),
        }
    }
}

pub struct Edge {
    pub v0: usize,
    pub v1: usize,
    /// the 3D B-spline (the written curve unless exact)
    pub spline: Option<Curve3>,
    pub exact: Option<Exact>,
    /// (face, pcurve, rev)
    pub pcurves: Vec<(usize, Curve2, bool)>,
    /// (face, [forward use's pcurve, backward use's])
    pub seam: Option<(usize, [Curve2; 2])>,
}

pub struct Use {
    pub e: usize,
    pub fwd: bool,
}

pub struct Loop {
    pub outer: bool,
    pub uses: Vec<Use>,
}

pub struct Face {
    pub surf: Surf,
    pub sense: bool,
    pub loops: Vec<Loop>,
}

pub struct Solid {
    pub name: String,
    pub tol: f64,
    pub points: Vec<V3>,
    pub faces: Vec<Face>,
    pub edges: Vec<Edge>,
}

fn curve2(c: &CurveIn) -> Result<Curve2, String> {
    if c.weights.is_some() {
        return Err("a rational pcurve (not judged yet)".to_string());
    }
    let poles = c.poles.iter().map(|q| if q.len() >= 2 { Ok([q[0], q[1]]) } else { Err("pcurve pole of fewer than 2 numbers".to_string()) }).collect::<Result<Vec<_>, _>>()?;
    Curve2::new(c.p, c.knots.clone(), poles)
}

fn curve3(c: &CurveIn) -> Result<Curve3, String> {
    if c.weights.is_some() {
        return Err("a rational curve (not judged yet)".to_string());
    }
    let poles = c.poles.iter().map(|q| if q.len() >= 3 { Ok([q[0], q[1], q[2]]) } else { Err("curve pole of fewer than 3 numbers".to_string()) }).collect::<Result<Vec<_>, _>>()?;
    Curve3::new(c.p, c.knots.clone(), poles)
}

fn surface(p: &ParamsIn) -> Result<Surf, String> {
    Ok(match p {
        ParamsIn::Analytic { analytic: a } => {
            let f = Frame::new(a.c, a.z, a.x)?;
            let big = a.big_r.unwrap_or(0.0);
            match a.kind.as_str() {
                "plane" => Surf::Plane(f),
                "cylinder" => Surf::Cylinder(f, big),
                "cone" => Surf::Cone(f, big, a.angle.unwrap_or(0.0).tan()),
                "sphere" => Surf::Sphere(f, big),
                "torus" => Surf::Torus(f, big, a.r.unwrap_or(0.0)),
                k => return Err(format!("no surface kind {k}")),
            }
        }
        ParamsIn::Spline(s) if s.weights.is_some() => return Err("a rational surface (not judged yet)".to_string()),
        ParamsIn::Spline(s) => Surf::BSpline(BSurf::new(s.pu.unwrap_or(3), s.pv.unwrap_or(3), s.tu.clone(), s.tv.clone(), s.poles.clone())?),
    })
}

impl Solid {
    pub fn from_input(s: &SolidIn, index: usize) -> Result<Solid, String> {
        let faces = s
            .faces
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                Ok(Face {
                    surf: surface(&f.params).map_err(|e| format!("face {fi}: {e}"))?,
                    sense: f.sense,
                    loops: f.bounds.iter().map(|b| Loop { outer: b.outer, uses: b.edges.iter().map(|u| Use { e: u.e, fwd: u.forward }).collect() }).collect(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let edges = s
            .edges
            .iter()
            .enumerate()
            .map(|(ei, e)| {
                if e.degenerate {
                    return Err(format!("edge {ei}: a degenerate edge (not judged yet)"));
                }
                let spline = e.curve.as_ref().map(curve3).transpose().map_err(|x| format!("edge {ei}: {x}"))?;
                let exact = match &e.exact {
                    Some(ExactIn { line: Some(l), .. }) => Some(Exact::Line { o: l.o, d: unit(l.d) }),
                    Some(ExactIn { circle: Some(c), .. }) => {
                        let n = unit(c.n);
                        let x = unit(sub(c.x, scale(n, dot(c.x, n))));
                        Some(Exact::Circle { c: c.c, n, x, y: cross(n, x), r: c.r })
                    }
                    Some(ExactIn { ellipse: Some(c), .. }) => {
                        if !(c.a > 0.0 && c.b > 0.0) {
                            return Err(format!("edge {ei}: an ellipse of radii {} and {}", c.a, c.b));
                        }
                        let n = unit(c.n);
                        let x = unit(sub(c.x, scale(n, dot(c.x, n))));
                        Some(Exact::Ellipse { c: c.c, x, y: cross(n, x), ra: c.a, rb: c.b })
                    }
                    _ => None,
                };
                let pcurves = e.pcurves.iter().map(|p| Ok((p.face, curve2(&p.pc)?, p.rev))).collect::<Result<Vec<_>, String>>().map_err(|x| format!("edge {ei}: {x}"))?;
                let seam = match &e.seam {
                    Some(sm) if sm.pcurves.len() == 2 => Some((sm.face, [curve2(&sm.pcurves[0])?, curve2(&sm.pcurves[1])?])),
                    Some(_) => return Err(format!("edge {ei}: a seam without two pcurves")),
                    None => None,
                };
                if e.v0 >= s.points.len() || e.v1 >= s.points.len() {
                    return Err(format!("edge {ei}: no vertex {} or {}", e.v0, e.v1));
                }
                Ok(Edge { v0: e.v0, v1: e.v1, spline, exact, pcurves, seam })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if let Some((fi, _)) = s.faces.iter().enumerate().find(|(_, f)| f.bounds.iter().any(|b| b.vertex.is_some())) {
            return Err(format!("face {fi}: a vertex loop (not judged yet)"));
        }
        for (fi, f) in faces.iter().enumerate() {
            for l in &f.loops {
                if let Some(u) = l.uses.iter().find(|u| u.e >= edges.len()) {
                    return Err(format!("face {fi}: no edge {}", u.e));
                }
            }
        }
        Ok(Solid { name: s.name.clone().unwrap_or_else(|| format!("Body {}", index + 1)), tol: s.tolerance, points: s.points.clone(), faces, edges })
    }
}

impl Edge {
    /// The pcurve of this edge's use in face f run forward (`fwd`) or backward.
    pub fn pcurve(&self, f: usize, fwd: bool) -> Option<&Curve2> {
        if let Some((sf, pcs)) = &self.seam {
            if *sf == f {
                return Some(&pcs[if fwd { 0 } else { 1 }]);
            }
        }
        self.pcurves.iter().find(|(pf, _, rev)| *pf == f && *rev == !fwd).or_else(|| self.pcurves.iter().find(|(pf, ..)| *pf == f)).map(|(_, c, _)| c)
    }
    /// Whether the file gives its pcurves (an exact line or circle's are left to the reader).
    pub fn written_pcurves(&self) -> bool {
        self.exact.is_none() || self.seam.is_some()
    }
}
