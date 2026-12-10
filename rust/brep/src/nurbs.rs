//! Non-rational B-spline curves (2D pcurves, 3D edge curves) and surfaces, as the face path writes them
//! (js/subd/faceStep.js): knots in full (each repeated as often as it counts), degree p, poles. Evaluated with their
//! first derivatives (The NURBS Book, A2.1 FindSpan and A2.3 DersBasisFuns).

use crate::math::*;

/// The highest degree evaluated (the face path writes cubics, degree-1 seams and sides).
pub const MAX_P: usize = 7;

/// The knot span holding u (clamped to the domain), as A2.1.
fn span(knots: &[f64], p: usize, n: usize, u: f64) -> usize {
    // n poles: the domain is [knots[p], knots[n]]
    if u >= knots[n] {
        // the last non-empty span
        let mut k = n - 1;
        while k > p && knots[k] >= knots[n] {
            k -= 1;
        }
        return k;
    }
    if u <= knots[p] {
        let mut k = p;
        while k + 1 < n && knots[k + 1] <= knots[p] {
            k += 1;
        }
        return k;
    }
    let (mut lo, mut hi) = (p, n);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if u < knots[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

/// The non-zero basis functions at u and their first derivatives: ([N], [N']) for poles span-p..=span.
fn ders(knots: &[f64], p: usize, s: usize, u: f64) -> ([f64; MAX_P + 1], [f64; MAX_P + 1]) {
    let mut ndu = [[0.0; MAX_P + 1]; MAX_P + 1];
    let mut left = [0.0; MAX_P + 1];
    let mut right = [0.0; MAX_P + 1];
    ndu[0][0] = 1.0;
    for j in 1..=p {
        left[j] = u - knots[s + 1 - j];
        right[j] = knots[s + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = if ndu[j][r] != 0.0 { ndu[r][j - 1] / ndu[j][r] } else { 0.0 };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    let mut n0 = [0.0; MAX_P + 1];
    let mut n1 = [0.0; MAX_P + 1];
    for j in 0..=p {
        n0[j] = ndu[j][p];
    }
    if p >= 1 {
        // first derivative: p (N_{i,p-1} / (u_{i+p} - u_i) - N_{i+1,p-1} / (u_{i+p+1} - u_{i+1}))
        for r in 0..=p {
            let mut d = 0.0;
            if r >= 1 {
                let den = ndu[p][r - 1];
                if den != 0.0 {
                    d += ndu[r - 1][p - 1] / den;
                }
            }
            if r < p {
                let den = ndu[p][r];
                if den != 0.0 {
                    d -= ndu[r][p - 1] / den;
                }
            }
            n1[r] = d * p as f64;
        }
    }
    (n0, n1)
}

/// A B-spline curve of dimension D (2 or 3): poles flat.
#[derive(Clone, Debug)]
pub struct Curve<const D: usize> {
    pub p: usize,
    pub knots: Vec<f64>,
    pub poles: Vec<[f64; D]>,
}

impl<const D: usize> Curve<D> {
    pub fn new(p: usize, knots: Vec<f64>, poles: Vec<[f64; D]>) -> Result<Self, String> {
        let n = poles.len();
        if p == 0 || p > MAX_P {
            return Err(format!("curve degree {p}"));
        }
        if n < p + 1 || knots.len() != n + p + 1 {
            return Err(format!("curve of {n} poles, degree {p}, {} knots", knots.len()));
        }
        if knots.windows(2).any(|w| !(w[1] >= w[0])) || !(knots[n] > knots[p]) {
            return Err("curve knots not rising".into());
        }
        Ok(Curve { p, knots, poles })
    }
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.p], self.knots[self.poles.len()])
    }
    /// The point and derivative at its own parameter u (clamped to the domain).
    pub fn eval(&self, u: f64) -> ([f64; D], [f64; D]) {
        let n = self.poles.len();
        let (a, b) = self.domain();
        let u = u.clamp(a, b);
        let s = span(&self.knots, self.p, n, u);
        let (n0, n1) = ders(&self.knots, self.p, s, u);
        let mut x = [0.0; D];
        let mut d = [0.0; D];
        for i in 0..=self.p {
            let q = self.poles[s - self.p + i];
            for k in 0..D {
                x[k] += n0[i] * q[k];
                d[k] += n1[i] * q[k];
            }
        }
        (x, d)
    }
    /// At t in [0, 1] across the domain (the face path's curves run over [0, 1] already).
    pub fn at(&self, t: f64) -> [f64; D] {
        let (a, b) = self.domain();
        self.eval(a + (b - a) * t).0
    }
    /// The derivative per unit of t in [0, 1].
    pub fn at_d(&self, t: f64) -> ([f64; D], [f64; D]) {
        let (a, b) = self.domain();
        let (x, mut d) = self.eval(a + (b - a) * t);
        for k in d.iter_mut() {
            *k *= b - a;
        }
        (x, d)
    }
    /// How many knot spans it has (non-empty ones).
    pub fn spans(&self) -> usize {
        let n = self.poles.len();
        (self.p..n).filter(|&i| self.knots[i + 1] > self.knots[i]).count()
    }
}

pub type Curve2 = Curve<2>;
pub type Curve3 = Curve<3>;

/// A B-spline surface: poles[i][j], i along u, j along v.
#[derive(Clone, Debug)]
pub struct Surface {
    pub pu: usize,
    pub pv: usize,
    pub tu: Vec<f64>,
    pub tv: Vec<f64>,
    pub nu: usize,
    pub nv: usize,
    pub poles: Vec<V3>, // nu * nv, row i at i * nv
}

impl Surface {
    pub fn new(pu: usize, pv: usize, tu: Vec<f64>, tv: Vec<f64>, rows: Vec<Vec<V3>>) -> Result<Self, String> {
        let nu = rows.len();
        let nv = rows.first().map_or(0, |r| r.len());
        if rows.iter().any(|r| r.len() != nv) {
            return Err("surface rows of different lengths".into());
        }
        if pu == 0 || pv == 0 || pu > MAX_P || pv > MAX_P {
            return Err(format!("surface degrees {pu}, {pv}"));
        }
        if nu < pu + 1 || nv < pv + 1 || tu.len() != nu + pu + 1 || tv.len() != nv + pv + 1 {
            return Err(format!("surface {nu}x{nv} poles, degrees {pu}, {pv}, knots {} {}", tu.len(), tv.len()));
        }
        for t in [&tu, &tv] {
            if t.windows(2).any(|w| !(w[1] >= w[0])) {
                return Err("surface knots not rising".into());
            }
        }
        Ok(Surface { pu, pv, nu, nv, tu, tv, poles: rows.into_iter().flatten().collect() })
    }
    /// [u0, u1, v0, v1]
    pub fn domain(&self) -> [f64; 4] {
        [self.tu[self.pu], self.tu[self.nu], self.tv[self.pv], self.tv[self.nv]]
    }
    /// S, Su, Sv at (u, v), clamped to the domain.
    pub fn eval(&self, u: f64, v: f64) -> (V3, V3, V3) {
        let [u0, u1, v0, v1] = self.domain();
        let (u, v) = (u.clamp(u0, u1), v.clamp(v0, v1));
        let su = span(&self.tu, self.pu, self.nu, u);
        let sv = span(&self.tv, self.pv, self.nv, v);
        let (nu0, nu1) = ders(&self.tu, self.pu, su, u);
        let (nv0, nv1) = ders(&self.tv, self.pv, sv, v);
        let mut s = [0.0; 3];
        let mut du = [0.0; 3];
        let mut dv = [0.0; 3];
        for i in 0..=self.pu {
            let row = (su - self.pu + i) * self.nv;
            let mut a = [0.0; 3];
            let mut b = [0.0; 3];
            for j in 0..=self.pv {
                let q = self.poles[row + sv - self.pv + j];
                for k in 0..3 {
                    a[k] += nv0[j] * q[k];
                    b[k] += nv1[j] * q[k];
                }
            }
            for k in 0..3 {
                s[k] += nu0[i] * a[k];
                du[k] += nu1[i] * a[k];
                dv[k] += nu0[i] * b[k];
            }
        }
        (s, du, dv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_bezier_matches_bernstein() {
        let c = Curve3::new(3, vec![0., 0., 0., 0., 1., 1., 1., 1.], vec![[0., 0., 0.], [1., 2., 0.], [3., 2., 0.], [4., 0., 0.]]).unwrap();
        let t: f64 = 0.3;
        let b = [(1.0 - t).powi(3), 3.0 * t * (1.0 - t).powi(2), 3.0 * t * t * (1.0 - t), t.powi(3)];
        let x: f64 = b[1] * 1.0 + b[2] * 3.0 + b[3] * 4.0;
        let (p, d) = c.eval(t);
        assert!((p[0] - x).abs() < 1e-12);
        // derivative by differences
        let h = 1e-6;
        let fd = (c.eval(t + h).0[1] - c.eval(t - h).0[1]) / (2.0 * h);
        assert!((d[1] - fd).abs() < 1e-6);
    }

    #[test]
    fn surface_derivatives() {
        let rows: Vec<Vec<V3>> = (0..4).map(|i| (0..5).map(|j| [i as f64, j as f64, ((i * j) as f64).sin()]).collect()).collect();
        let s = Surface::new(3, 2, vec![0., 0., 0., 0., 1., 1., 1., 1.], vec![0., 0., 0., 0.4, 0.7, 1., 1., 1.], rows).unwrap();
        let (u, v, h) = (0.37, 0.55, 1e-6);
        let (_, su, sv) = s.eval(u, v);
        let fu = sub(s.eval(u + h, v).0, s.eval(u - h, v).0);
        let fv = sub(s.eval(u, v + h).0, s.eval(u, v - h).0);
        for k in 0..3 {
            assert!((su[k] - fu[k] / (2.0 * h)).abs() < 1e-5);
            assert!((sv[k] - fv[k] / (2.0 * h)).abs() < 1e-5);
        }
    }
}
