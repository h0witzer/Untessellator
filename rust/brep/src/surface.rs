//! A face's surface, parameterised as STEP (ISO 10303-42) and js/subd/analytic.js parameterise it:
//!
//! ```text
//! plane     C + u x + v y
//! cylinder  C + R (cos u x + sin u y) + v z
//! cone      C + (R + v tan a)(cos u x + sin u y) + v z      (v along the axis, R the radius at C)
//! sphere    C + R cos v (cos u x + sin u y) + R sin v z
//! torus     C + (R + r cos v)(cos u x + sin u y) + r sin v z
//! ```
//!
//! or a B-spline surface. Each gives its point and first derivatives, and the point on it nearest a given one: in
//! closed form for the analytic ones, by Gauss-Newton from a seed for a B-spline.

use crate::math::*;
use crate::nurbs;
use std::f64::consts::{FRAC_PI_2, TAU};

#[derive(Clone, Debug)]
pub struct Frame {
    pub c: V3,
    pub x: V3,
    pub y: V3,
    pub z: V3,
}

impl Frame {
    /// At c round axis z, x made square to it (y = z x x, as STEP's AXIS2_PLACEMENT_3D).
    pub fn new(c: V3, z: V3, x: V3) -> Result<Frame, String> {
        let z = unit(z);
        let x = unit(sub(x, scale(z, dot(x, z))));
        if !(norm(z) > 0.5 && norm(x) > 0.5) {
            return Err("degenerate placement".into());
        }
        Ok(Frame { c, x, y: cross(z, x), z })
    }
    /// The point's coordinates in the frame.
    pub fn local(&self, p: V3) -> V3 {
        let d = sub(p, self.c);
        [dot(d, self.x), dot(d, self.y), dot(d, self.z)]
    }
    /// The radial direction at angle u and its derivative.
    fn radial(&self, u: f64) -> (V3, V3) {
        let (s, c) = u.sin_cos();
        (comb([0.0; 3], c, self.x, s, self.y), comb([0.0; 3], -s, self.x, c, self.y))
    }
}

#[derive(Clone, Debug)]
pub enum Surf {
    Plane(Frame),
    Cylinder(Frame, f64),
    /// radius at C, tan of the half angle
    Cone(Frame, f64, f64),
    Sphere(Frame, f64),
    /// major, minor
    Torus(Frame, f64, f64),
    BSpline(nurbs::Surface),
}

/// A parameter wrapped into a turn nearest a reference.
#[inline]
fn near(x: f64, reference: f64) -> f64 {
    x + TAU * ((reference - x) / TAU).round()
}

impl Surf {
    pub fn kind(&self) -> &'static str {
        match self {
            Surf::Plane(..) => "plane",
            Surf::Cylinder(..) => "cylinder",
            Surf::Cone(..) => "cone",
            Surf::Sphere(..) => "sphere",
            Surf::Torus(..) => "torus",
            Surf::BSpline(..) => "bspline",
        }
    }
    pub fn analytic(&self) -> bool {
        !matches!(self, Surf::BSpline(_))
    }
    pub fn period_u(&self) -> Option<f64> {
        match self {
            Surf::Plane(..) | Surf::BSpline(..) => None,
            _ => Some(TAU),
        }
    }
    pub fn period_v(&self) -> Option<f64> {
        match self {
            Surf::Torus(..) => Some(TAU),
            _ => None,
        }
    }
    /// S, Su, Sv
    pub fn eval(&self, u: f64, v: f64) -> (V3, V3, V3) {
        match self {
            Surf::Plane(f) => (comb(f.c, u, f.x, v, f.y), f.x, f.y),
            Surf::Cylinder(f, r) => {
                let (e, ep) = f.radial(u);
                (comb(f.c, *r, e, v, f.z), scale(ep, *r), f.z)
            }
            Surf::Cone(f, r, t) => {
                let (e, ep) = f.radial(u);
                let rho = r + v * t;
                (comb(f.c, rho, e, v, f.z), scale(ep, rho), add(scale(e, *t), f.z))
            }
            Surf::Sphere(f, r) => {
                let (e, ep) = f.radial(u);
                let (sv, cv) = v.sin_cos();
                (comb(f.c, r * cv, e, r * sv, f.z), scale(ep, r * cv), comb([0.0; 3], -r * sv, e, r * cv, f.z))
            }
            Surf::Torus(f, big, small) => {
                let (e, ep) = f.radial(u);
                let (sv, cv) = v.sin_cos();
                let rho = big + small * cv;
                (comb(f.c, rho, e, small * sv, f.z), scale(ep, rho), comb([0.0; 3], -small * sv, e, small * cv, f.z))
            }
            Surf::BSpline(s) => s.eval(u, v),
        }
    }
    pub fn point(&self, uv: V2) -> V3 {
        self.eval(uv[0], uv[1]).0
    }
    /// The unit normal Su x Sv (zero where it degenerates).
    pub fn normal(&self, uv: V2) -> V3 {
        let (_, su, sv) = self.eval(uv[0], uv[1]);
        unit(cross(su, sv))
    }
    /// (u, v) of the surface point nearest p, and that point. A periodic parameter is given in the turn nearest
    /// the seed's, if any. A B-spline's is found by Gauss-Newton from the seed (else from a coarse grid), within its
    /// domain.
    pub fn closest(&self, p: V3, seed: Option<V2>) -> (V2, V3) {
        let uv = match self {
            Surf::Plane(f) => {
                let l = f.local(p);
                [l[0], l[1]]
            }
            Surf::Cylinder(f, _) => {
                let l = f.local(p);
                [l[1].atan2(l[0]), l[2]]
            }
            Surf::Cone(f, r, t) => {
                // onto the generator through p's azimuth: (rho, z) = (R + v tan, v), unit direction (tan, 1) / g
                let l = f.local(p);
                let rho = l[0].hypot(l[1]);
                let g = t.hypot(1.0);
                let s = ((rho - r) * t + l[2]) / g;
                [l[1].atan2(l[0]), s / g]
            }
            Surf::Sphere(f, _) => {
                let l = f.local(p);
                [l[1].atan2(l[0]), l[2].atan2(l[0].hypot(l[1]))]
            }
            Surf::Torus(f, big, _) => {
                let l = f.local(p);
                let u = l[1].atan2(l[0]);
                let (e, _) = f.radial(u);
                let w = sub(sub(p, f.c), scale(e, *big));
                [u, dot(w, f.z).atan2(dot(w, e))]
            }
            Surf::BSpline(s) => return closest_bspline(s, p, seed),
        };
        let mut uv = uv;
        if let Some(s) = seed {
            if self.period_u().is_some() {
                uv[0] = near(uv[0], s[0]);
            }
            if self.period_v().is_some() {
                uv[1] = near(uv[1], s[1]);
            }
        }
        (uv, self.point(uv))
    }
    /// The distance from p to the surface (seeded as `closest`).
    pub fn distance(&self, p: V3, seed: Option<V2>) -> f64 {
        dist(p, self.closest(p, seed).1)
    }
    /// The B-spline's domain [u0, u1, v0, v1].
    pub fn domain(&self) -> Option<[f64; 4]> {
        match self {
            Surf::BSpline(s) => Some(s.domain()),
            _ => None,
        }
    }
    /// Where a sphere's or cone's parameterisation degenerates: v at the poles (sphere) or the apex (cone).
    pub fn singular_v(&self) -> Vec<f64> {
        match self {
            Surf::Sphere(..) => vec![-FRAC_PI_2, FRAC_PI_2],
            Surf::Cone(_, r, t) if t.abs() > 1e-15 => vec![-r / t],
            _ => vec![],
        }
    }
    /// The smallest radius of curvature it can have near uv (None: flat or unknown).
    pub fn bend_radius(&self, uv: V2) -> Option<f64> {
        match self {
            Surf::Plane(..) | Surf::BSpline(..) => None,
            Surf::Cylinder(_, r) | Surf::Sphere(_, r) => Some(r.abs()),
            // across the generators: the radius there over the cosine of the half angle (along them it is flat)
            Surf::Cone(_, r, t) => Some((r + uv[1] * t).abs() * t.hypot(1.0)),
            Surf::Torus(_, big, small) => {
                let rho = (big + small * uv[1].cos()).abs();
                Some(small.abs().min(rho.max(1e-300)))
            }
        }
    }
}

/// Gauss-Newton for the B-spline point nearest p.
fn closest_bspline(s: &nurbs::Surface, p: V3, seed: Option<V2>) -> (V2, V3) {
    let [u0, u1, v0, v1] = s.domain();
    let solve = |mut uv: V2| -> (V2, V3, f64) {
        let mut best = (uv, s.eval(uv[0], uv[1]).0, f64::INFINITY);
        for _ in 0..30 {
            let (q, su, sv) = s.eval(uv[0], uv[1]);
            let r = sub(p, q);
            let d = norm(r);
            if d < best.2 {
                best = (uv, q, d);
            }
            let step = match solve2(dot(su, su), dot(su, sv), dot(sv, sv), [dot(su, r), dot(sv, r)]) {
                Some(x) => x,
                None => break,
            };
            let next = [(uv[0] + step[0]).clamp(u0, u1), (uv[1] + step[1]).clamp(v0, v1)];
            if (next[0] - uv[0]).abs() <= 1e-15 * (u1 - u0) && (next[1] - uv[1]).abs() <= 1e-15 * (v1 - v0) {
                break;
            }
            uv = next;
        }
        let (q, ..) = s.eval(uv[0], uv[1]);
        let d = dist(p, q);
        if d < best.2 {
            best = (uv, q, d);
        }
        best
    };
    let mut best = (seed.unwrap_or([u0, v0]), [0.0; 3], f64::INFINITY);
    if let Some(sd) = seed {
        best = solve([sd[0].clamp(u0, u1), sd[1].clamp(v0, v1)]);
    }
    // no seed, or the seed ended far off the surface's local scale: a coarse grid first
    if seed.is_none() {
        let n = 12;
        let mut start = [u0, v0];
        let mut d0 = f64::INFINITY;
        for i in 0..=n {
            for j in 0..=n {
                let uv = [u0 + (u1 - u0) * i as f64 / n as f64, v0 + (v1 - v0) * j as f64 / n as f64];
                let d = dist(p, s.eval(uv[0], uv[1]).0);
                if d < d0 {
                    d0 = d;
                    start = uv;
                }
            }
        }
        let r = solve(start);
        if r.2 < best.2 {
            best = r;
        }
    }
    (best.0, best.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame::new([1.0, 2.0, 3.0], [0.2, 0.3, 1.0], [1.0, 0.0, 0.1]).unwrap()
    }

    fn roundtrip(s: &Surf, uv: V2) {
        let p = s.point(uv);
        let (back, q) = s.closest(p, Some(uv));
        assert!(dist(p, q) < 1e-9, "{} {:?} -> {:?}", s.kind(), uv, back);
        assert!((back[0] - uv[0]).abs() < 1e-9 && (back[1] - uv[1]).abs() < 1e-9, "{} {:?} -> {:?}", s.kind(), uv, back);
        // derivatives by differences
        let h = 1e-6;
        let (_, su, sv) = s.eval(uv[0], uv[1]);
        let fu = scale(sub(s.point([uv[0] + h, uv[1]]), s.point([uv[0] - h, uv[1]])), 0.5 / h);
        let fv = scale(sub(s.point([uv[0], uv[1] + h]), s.point([uv[0], uv[1] - h])), 0.5 / h);
        assert!(dist(su, fu) < 1e-5 && dist(sv, fv) < 1e-5, "{} derivatives", s.kind());
    }

    #[test]
    fn analytic_closest_inverts_eval() {
        roundtrip(&Surf::Plane(frame()), [0.3, -1.2]);
        roundtrip(&Surf::Cylinder(frame(), 2.5), [1.1, 0.7]);
        roundtrip(&Surf::Cone(frame(), 2.0, 0.4), [2.1, 1.3]);
        roundtrip(&Surf::Sphere(frame(), 3.0), [0.4, 0.6]);
        roundtrip(&Surf::Torus(frame(), 5.0, 1.5), [5.9, 2.8]);
    }

    #[test]
    fn closest_off_surface() {
        let s = Surf::Cylinder(frame(), 2.0);
        let uv = [0.8, 1.5];
        let (p, su, sv) = s.eval(uv[0], uv[1]);
        let n = unit(cross(su, sv));
        let (back, _) = s.closest(add(p, scale(n, 0.3)), None);
        assert!((s.distance(add(p, scale(n, 0.3)), None) - 0.3).abs() < 1e-12);
        assert!((back[0] - uv[0]).abs() < 1e-12);
    }
}
