//! Where two edges of a face meet at a vertex, whether one crosses the other there, proved rather than sampled.
//!
//! The method of the ssi crate's field path (an analytic surface's implicit equation composed with the other patch's
//! Bézier pieces is a polynomial in Bernstein form, and its coefficients bound it), here on curves. Edge B ends at
//! vertex V and edge A leaves it, both on face F. B also bounds a face G, and lies on G's surface S: S's implicit
//! equation composed with A's pieces says which side of S each stretch of A is on, and composed with B's pieces it
//! gives the band B's own values lie in (B lies on S only to its own deviation). A stretch of A proved above the band
//! followed by one proved below it (or the other way) crosses S there, and crosses B if that place is within the
//! tolerance of B and farther than it from V.
//!
//! Only the stretch sampling cannot test is proved: A's first sampled side and B's last share V, so they are never
//! tested against each other (fit/00005134_007: a torus 8e-8 off tangent to a plane makes its edge cross the next
//! edge 0.08 mm from their vertex, inside a 0.19 mm side). Beyond the longer of the two sides, sampling tests.
//!
//! A proved crossing is a defect only if A then gets farther past B, out of the face, than the tolerance (a lobe no
//! wider than that is a sliver, which says nothing, as a loop no wider than it does in check.rs) and than the two
//! edges' measured deviations from their faces together (they could make it alone). Fitted edges leaving
//! a vertex almost tangent to each other often cross by a hair; 00002891_000's leaves its vertex 6 degrees on the
//! wrong side and gets 3.4e-4 past (19 times the tolerance) before it turns back across, 6 micrometres out.
//! 5134_007's cross by at most 3.2e-4, a tenth of its tolerance: not defects here, though OCCT flags one (it judges
//! at the tolerances it computes on reading, 1e-6 there, not the file's).
//!
//! A B-spline face's surface has no implicit equation here: an edge on one is not tested against it.

use crate::boundary::Edges;
use crate::math::*;
use crate::model::Exact;
use crate::surface::Surf;
use crate::watch::{Stop, Watch};

/// A polynomial on [0, 1] by its Bernstein coefficients.
type Bern = Vec<f64>;

fn binom(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r
}

fn mul(a: &Bern, b: &Bern) -> Bern {
    let (m, n) = (a.len() - 1, b.len() - 1);
    let mut c = vec![0.0; m + n + 1];
    for (i, x) in a.iter().enumerate() {
        let bi = binom(m, i);
        for (j, y) in b.iter().enumerate() {
            c[i + j] += bi * binom(n, j) * x * y;
        }
    }
    for (k, v) in c.iter_mut().enumerate() {
        *v /= binom(m + n, k);
    }
    c
}

/// The same polynomial at degree n (n at least its own).
fn elevate(a: &Bern, n: usize) -> Bern {
    let mut c = a.clone();
    while c.len() - 1 < n {
        let d = c.len() - 1;
        let mut e = vec![0.0; d + 2];
        e[0] = c[0];
        e[d + 1] = c[d];
        for i in 1..=d {
            let r = i as f64 / (d + 1) as f64;
            e[i] = r * c[i - 1] + (1.0 - r) * c[i];
        }
        c = e;
    }
    c
}

/// x a + y b.
fn lin(x: f64, a: &Bern, y: f64, b: &Bern) -> Bern {
    let n = (a.len().max(b.len())) - 1;
    let (a, b) = (elevate(a, n), elevate(b, n));
    a.iter().zip(&b).map(|(p, q)| x * p + y * q).collect()
}

/// The two halves at s = 1/2 (de Casteljau).
fn halves(c: &Bern) -> (Bern, Bern) {
    let n = c.len();
    let mut w = c.clone();
    let mut left = Vec::with_capacity(n);
    let mut right = vec![0.0; n];
    for k in 0..n {
        left.push(w[0]);
        right[n - 1 - k] = w[n - 1 - k];
        for i in 0..n - 1 - k {
            w[i] = 0.5 * (w[i] + w[i + 1]);
        }
    }
    (left, right)
}

fn eval(c: &Bern, s: f64) -> f64 {
    let mut w = c.clone();
    let n = w.len();
    for k in 1..n {
        for i in 0..n - k {
            w[i] = (1.0 - s) * w[i] + s * w[i + 1];
        }
    }
    w[0]
}

/// A rational Bézier piece of an edge in homogeneous coordinates (x w, y w, z w; w), running away from the vertex as s
/// rises; w is 1 throughout on a polynomial piece.
#[derive(Clone)]
struct Piece {
    x: [Bern; 3],
    w: Bern,
}

impl Piece {
    fn at(&self, s: f64) -> V3 {
        let w = eval(&self.w, s);
        [eval(&self.x[0], s) / w, eval(&self.x[1], s) / w, eval(&self.x[2], s) / w]
    }
    /// Its two halves at s = 1/2 (de Casteljau on the homogeneous control points).
    fn halves(&self) -> (Piece, Piece) {
        let (x0, x1) = halves(&self.x[0]);
        let (y0, y1) = halves(&self.x[1]);
        let (z0, z1) = halves(&self.x[2]);
        let (w0, w1) = halves(&self.w);
        (Piece { x: [x0, y0, z0], w: w0 }, Piece { x: [x1, y1, z1], w: w1 })
    }
    fn reversed(&self) -> Piece {
        let r = |c: &Bern| c.iter().rev().copied().collect::<Bern>();
        Piece { x: [r(&self.x[0]), r(&self.x[1]), r(&self.x[2])], w: r(&self.w) }
    }
    /// A bound on |d/ds| of its point: the degree times its longest control leg, times the square of its weights'
    /// spread (1 on a polynomial piece).
    fn speed(&self) -> f64 {
        let n = self.w.len();
        let p = |i: usize| [self.x[0][i] / self.w[i], self.x[1][i] / self.w[i], self.x[2][i] / self.w[i]];
        let leg = (1..n).map(|i| dist(p(i), p(i - 1))).fold(0.0, f64::max);
        let (wl, wh) = self.w.iter().fold((f64::INFINITY, 0.0f64), |(a, b), &w| (a.min(w), b.max(w)));
        (n - 1) as f64 * leg * (wh / wl).powi(2)
    }
    /// The box round its control points (the piece lies in their hull: its weights are positive).
    fn bbox(&self) -> (V3, V3) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for i in 0..self.w.len() {
            for k in 0..3 {
                let v = self.x[k][i] / self.w[i];
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
        (lo, hi)
    }
}

/// An edge as Bézier pieces from v0 to v1: a B-spline by knot insertion, a line as one segment, a circle or ellipse as
/// arcs of at most a quarter turn, each a rational quadratic.
fn pieces(edges: &Edges, e: usize) -> Vec<Piece> {
    let edge = &edges.solid.edges[e];
    let poly = |pts: &[V3]| Piece { x: [pts.iter().map(|p| p[0]).collect(), pts.iter().map(|p| p[1]).collect(), pts.iter().map(|p| p[2]).collect()], w: vec![1.0; pts.len()] };
    match (&edge.exact, edges.range[e]) {
        (Some(Exact::Line { .. }), _) => vec![poly(&[edges.point(e, 0.0), edges.point(e, 1.0)])],
        (Some(ex @ (Exact::Circle { .. } | Exact::Ellipse { .. })), Some(r)) => {
            let (c, x, y, ra, rb) = match ex {
                Exact::Circle { c, x, y, r, .. } => (*c, *x, *y, *r, *r),
                Exact::Ellipse { c, x, y, ra, rb } => (*c, *x, *y, *ra, *rb),
                _ => unreachable!(),
            };
            let at = |a: f64, k: f64| comb(c, k * ra * a.cos(), x, k * rb * a.sin(), y);
            let n = ((r.a1 - r.a0).abs() / std::f64::consts::FRAC_PI_2).ceil().max(1.0) as usize;
            (0..n)
                .map(|i| {
                    let (a0, a1) = (r.a0 + (r.a1 - r.a0) * i as f64 / n as f64, r.a0 + (r.a1 - r.a0) * (i + 1) as f64 / n as f64);
                    let h = 0.5 * (a1 - a0);
                    let w1 = h.cos();
                    // the middle control point where the end tangents meet (an affine image of a circle's)
                    let (p0, p1, p2) = (at(a0, 1.0), at(0.5 * (a0 + a1), 1.0 / w1), at(a1, 1.0));
                    Piece { x: [vec![p0[0], w1 * p1[0], p2[0]], vec![p0[1], w1 * p1[1], p2[1]], vec![p0[2], w1 * p1[2], p2[2]]], w: vec![1.0, w1, 1.0] }
                })
                .collect()
        }
        (None, _) => match &edge.spline {
            Some(sp) => bezier(sp).iter().map(|ps| poly(ps)).collect(),
            None => vec![poly(&[edges.point(e, 0.0), edges.point(e, 1.0)])],
        },
        _ => Vec::new(),
    }
}

/// A B-spline's Bézier segments over its domain: every knot inside it inserted until it has multiplicity p (Boehm),
/// the ends too, so each span's p + 1 poles are its segment's.
fn bezier(c: &crate::nurbs::Curve3) -> Vec<Vec<V3>> {
    let p = c.p;
    let mut knots = c.knots.clone();
    let mut poles = c.poles.clone();
    let (a, b) = c.domain();
    let mut distinct: Vec<f64> = Vec::new();
    for &u in &knots {
        if u >= a && u <= b && distinct.last().is_none_or(|&l| u > l) {
            distinct.push(u);
        }
    }
    for &u in &distinct {
        loop {
            let mult = knots.iter().filter(|&&k| k == u).count();
            if mult >= p {
                break;
            }
            // the span holding u: knots[k] <= u < knots[k + 1] (the last span for u = b)
            let n = poles.len();
            let k = (p..n).rev().find(|&k| knots[k] <= u && (u < knots[k + 1] || (u == b && knots[k] < knots[k + 1]))).unwrap_or(p);
            let mut q = Vec::with_capacity(n + 1);
            for i in 0..=n {
                if i + p <= k {
                    q.push(poles[i]);
                } else if i > k {
                    q.push(poles[i - 1]);
                } else {
                    let den = knots[i + p] - knots[i];
                    let al = if den > 0.0 { (u - knots[i]) / den } else { 0.0 };
                    q.push(lerp(poles[i - 1], poles[i], al));
                }
            }
            knots.insert(k + 1, u);
            poles = q;
        }
    }
    let n = poles.len();
    (p..n).filter(|&k| knots[k + 1] > knots[k] && knots[k] >= a && knots[k + 1] <= b).map(|k| poles[k - p..=k].to_vec()).collect()
}

/// The surface's implicit equation composed with a piece (homogeneous, so its sign is the equation's at every point),
/// the piece's weight raised to the equation's degree (the same degree), and the equation's rounding there (1e-12 of
/// its terms' size: the piece's coordinates in the surface's frame and the surface's radii, to the equation's
/// degree): (F w^k, w^k, rounding). None for a B-spline.
fn compose(surf: &Surf, pc: &Piece) -> Option<(Bern, Bern, f64)> {
    let fr = match surf {
        Surf::Plane(f) | Surf::Cylinder(f, _) | Surf::Cone(f, _, _) | Surf::Sphere(f, _) | Surf::Torus(f, _, _) => f,
        Surf::BSpline(_) => return None,
    };
    // the piece in the surface's frame: an affine map on the control points
    let local = |axis: V3| -> Bern { (0..pc.w.len()).map(|i| dot(axis, [pc.x[0][i] - fr.c[0] * pc.w[i], pc.x[1][i] - fr.c[1] * pc.w[i], pc.x[2][i] - fr.c[2] * pc.w[i]])).collect() };
    let (lx, ly, lz, w) = (local(fr.x), local(fr.y), local(fr.z), pc.w.clone());
    let sq = |a: &Bern| mul(a, a);
    let (f, k) = match surf {
        Surf::Plane(_) => (lz.clone(), 1),
        Surf::Cylinder(_, r) => (lin(1.0, &lin(1.0, &sq(&lx), 1.0, &sq(&ly)), -r * r, &sq(&w)), 2),
        Surf::Cone(_, r, t) => {
            let rad = lin(*r, &w, *t, &lz);
            (lin(1.0, &lin(1.0, &sq(&lx), 1.0, &sq(&ly)), -1.0, &sq(&rad)), 2)
        }
        Surf::Sphere(_, r) => (lin(1.0, &lin(1.0, &lin(1.0, &sq(&lx), 1.0, &sq(&ly)), 1.0, &sq(&lz)), -r * r, &sq(&w)), 2),
        Surf::Torus(_, big, small) => {
            let rho2 = lin(1.0, &sq(&lx), 1.0, &sq(&ly));
            let s = lin(1.0, &lin(1.0, &rho2, 1.0, &sq(&lz)), big * big - small * small, &sq(&w));
            (lin(1.0, &sq(&s), -4.0 * big * big, &mul(&sq(&w), &rho2)), 4)
        }
        Surf::BSpline(_) => return None,
    };
    let mut wk: Bern = vec![1.0];
    for _ in 0..k {
        wk = mul(&wk, &w);
    }
    let radius = match surf {
        Surf::Cylinder(_, r) | Surf::Sphere(_, r) => r.abs(),
        Surf::Cone(_, r, _) => r.abs(),
        Surf::Torus(_, big, small) => big.abs() + small.abs(),
        _ => 0.0,
    };
    let size = (0..w.len()).fold(radius, |m, i| m.max(lx[i].abs().max(ly[i].abs()).max(lz[i].abs()) / w[i]));
    let n = f.len() - 1;
    Some((f, elevate(&wk, n), 1e-12 * size.powi(k as i32)))
}

/// Where along `a` (pieces from the vertex out) the curve passes from proved above `[lo, hi]` to proved below it or
/// back, within `r` of the vertex `v`: the piece and parameter of each such place (the middle of what lies between
/// the two proved stretches). A stretch farther than `r` from v is not cut further: sampling tests it.
fn passes(surf: &Surf, a: &[Piece], lo: f64, hi: f64, v: V3, r: f64, tol: f64, watch: &Watch) -> Result<Option<Vec<(usize, f64)>>, Stop> {
    // states along the curve, in order: +1 above, -1 below, 0 not proved either (inside or across the band), 2 out of
    // reach
    let mut runs: Vec<(i8, usize, f64, f64)> = Vec::new();
    let far = |pc: &Piece| {
        let (bl, bh) = pc.bbox();
        let d: f64 = (0..3).map(|k| (bl[k] - v[k]).max(v[k] - bh[k]).max(0.0).powi(2)).sum();
        d.sqrt() > r
    };
    for (pi, pc) in a.iter().enumerate() {
        if far(pc) {
            runs.push((2, pi, 0.0, 1.0));
            continue;
        }
        let Some((f, wk, round)) = compose(surf, pc) else { return Ok(None) };
        // the band widened by the equation's rounding: values inside it say nothing
        let (lo, hi) = (lo - round, hi + round);
        let above: Bern = f.iter().zip(&wk).map(|(x, w)| x - hi * w).collect();
        let below: Bern = f.iter().zip(&wk).map(|(x, w)| x - lo * w).collect();
        // a bound on the piece's speed (its hodograph's control points, the weights' spread allowed for): a stretch of
        // parameter width h is at most speed x h long, and one a quarter of the tolerance long is not cut further
        let speed = pc.speed();
        let mut stack = vec![(above, below, pc.clone(), 0.0f64, 1.0f64, 0u32)];
        let mut leaves: Vec<(i8, f64, f64)> = Vec::new();
        while let Some((ab, be, cp, s0, s1, depth)) = stack.pop() {
            watch.tick(1)?;
            if depth > 0 && far(&cp) {
                leaves.push((2, s0, s1));
                continue;
            }
            let state = if ab.iter().all(|&x| x > 0.0) {
                1
            } else if be.iter().all(|&x| x < 0.0) {
                -1
            } else {
                0
            };
            // proved inside the band: no part of this stretch can be proved out of it
            let inside = state == 0 && ab.iter().all(|&x| x <= 0.0) && be.iter().all(|&x| x >= 0.0);
            if state != 0 || inside || depth >= 52 || speed * (s1 - s0) <= 0.25 * tol || leaves.len() > 1 << 14 {
                leaves.push((state, s0, s1));
                continue;
            }
            let ((a0, a1), (b0, b1)) = (halves(&ab), halves(&be));
            let (c0, c1) = cp.halves();
            let m = 0.5 * (s0 + s1);
            stack.push((a1, b1, c1, m, s1, depth + 1));
            stack.push((a0, b0, c0, s0, m, depth + 1));
        }
        for (st, s0, s1) in leaves {
            runs.push((st, pi, s0, s1));
        }
    }
    let mut out = Vec::new();
    let mut last: Option<(i8, usize, f64)> = None;
    for &(st, pi, s0, s1) in &runs {
        match st {
            2 => last = None,
            1 | -1 => {
                if let Some((was, wpi, ws)) = last {
                    if was == -st {
                        // between the end of the last proved stretch and the start of this one
                        out.push(if wpi == pi { (pi, 0.5 * (ws + s0)) } else { (pi, s0) });
                    }
                }
                last = Some((st, pi, s1));
            }
            _ => {}
        }
    }
    Ok(Some(out))
}

/// The point of `pieces` nearest q: piece, parameter, point (golden section on each piece about its best of 32
/// samples).
fn closest_on(pcs: &[Piece], q: V3) -> (usize, f64, V3) {
    let mut best = (0, 0.0, pcs[0].at(0.0), f64::INFINITY);
    for (pi, pc) in pcs.iter().enumerate() {
        // a piece whose box is farther than the best so far holds nothing nearer
        let (bl, bh) = pc.bbox();
        let d: f64 = (0..3).map(|k| (bl[k] - q[k]).max(q[k] - bh[k]).max(0.0).powi(2)).sum();
        if d.sqrt() > best.3 {
            continue;
        }
        let n = 32;
        let (mut bs, mut bd) = (0.0, f64::INFINITY);
        for i in 0..=n {
            let s = i as f64 / n as f64;
            let d = dist(pc.at(s), q);
            if d < bd {
                bd = d;
                bs = s;
            }
        }
        let (mut a, mut b) = ((bs - 1.0 / n as f64).max(0.0), (bs + 1.0 / n as f64).min(1.0));
        let g = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..80 {
            let (c, d) = (b - g * (b - a), a + g * (b - a));
            if dist(pc.at(c), q) < dist(pc.at(d), q) {
                b = d;
            } else {
                a = c;
            }
        }
        for s in [bs, 0.5 * (a + b)] {
            let p = pc.at(s);
            let d = dist(p, q);
            if d < best.3 {
                best = (pi, s, p, d);
            }
        }
    }
    (best.0, best.1, best.2)
}

/// Edge B as it bounds face F: its pieces, which way the loop runs it, and the face's surface and sense.
struct Bound<'a> {
    b: &'a [Piece],
    fwd: bool,
    surf: &'a Surf,
    sense: bool,
}

impl Bound<'_> {
    /// How far p lies on the face's side of B (negative: past B, out of the face), measured in the surface across B
    /// from p's nearest point of B; None where that point is an end of B (p is beyond it, not beside it).
    fn side(&self, p: V3) -> Option<f64> {
        let (pi, s, pb) = closest_on(self.b, p);
        let last = self.b.len() - 1;
        if (pi == 0 && s <= 1e-9) || (pi == last && s >= 1.0 - 1e-9) {
            return None;
        }
        let pc = &self.b[pi];
        let h = 1e-6;
        let t = unit(sub(pc.at((s + h).min(1.0)), pc.at((s - h).max(0.0))));
        let t = if self.fwd { t } else { scale(t, -1.0) };
        // a loop has the face on its left (Su x Sv up) when the face runs with its surface, on its right when not
        let n = self.surf.normal(self.surf.closest(pb, None).0);
        let inward = unit(cross(n, t));
        let inward = if self.sense { inward } else { scale(inward, -1.0) };
        Some(dot(sub(p, pb), inward))
    }
}

/// How far `a` (pieces from the vertex out) gets past B on the face's outside, about the place (piece, parameter) it
/// was proved to cross B: walked both ways from there until it is more than the tolerance inside the face, beside
/// B no longer, or ends; steps from a quarter of the tolerance, each a quarter longer than the last.
fn past(a: &[Piece], at: (usize, f64), bd: &Bound, tol: f64) -> f64 {
    let n = a.len() as f64;
    let point = |g: f64| {
        let pi = (g.floor() as usize).min(a.len() - 1);
        a[pi].at(g - pi as f64)
    };
    let speed: Vec<f64> = a.iter().map(|pc| pc.speed().max(1e-300)).collect();
    let g0 = at.0 as f64 + at.1;
    let mut worst = 0.0f64;
    match bd.side(point(g0)) {
        Some(d) => worst = worst.max(-d),
        None => return 0.0,
    }
    for dir in [-1.0, 1.0] {
        let (mut g, mut len) = (g0, 0.25 * tol);
        for _ in 0..400 {
            let pi = (g.floor() as usize).min(a.len() - 1);
            g += dir * len / speed[pi];
            if !(0.0..=n).contains(&g) {
                break;
            }
            match bd.side(point(g)) {
                Some(d) if d <= tol => worst = worst.max(-d),
                _ => break,
            }
            len *= 1.25;
        }
    }
    worst
}

/// The length of an edge's sampled side at its end `t_end` (0 or 1): the stretch sampling tests only against sides
/// not sharing that vertex.
fn end_side(edges: &Edges, e: usize, t_end: f64) -> f64 {
    let ts = &edges.ts[e];
    if ts.len() < 2 {
        return dist(edges.point(e, 0.0), edges.point(e, 1.0));
    }
    let t = if t_end == 0.0 { ts[1] } else { ts[ts.len() - 2] };
    dist(edges.point(e, t_end), edges.point(e, t))
}

/// The farthest from its vertex any edge of face f's loops crosses the edge before it at that vertex, or the edge
/// after it, within the two edges' sides sampling does not test against each other (they share the vertex); 0 for
/// none. For each vertex of each loop, edge A leaving it is tested against the surface of the other face of edge B
/// arriving there, and B against A's: a crossing is proved by the surface's equation, kept where it lies on the other
/// edge farther than the tolerance from the vertex, and counted where the edge then gets past the other, out of the
/// face, farther than the tolerance and than the two edges' deviations from their faces (`edge_dev`, measured)
/// together. Two straight edges, edges on B-spline faces, and seams, are not tested.
pub fn corner_crossings(edges: &Edges, f: usize, tol: f64, edge_dev: &[f64], watch: &Watch) -> Result<f64, Stop> {
    let solid = edges.solid;
    let face = &solid.faces[f];
    let other = |e: usize| edges.uses[e].iter().map(|u| u.0).find(|&g| g != f);
    let mut worst = 0.0f64;
    let mut cache: std::collections::HashMap<usize, Vec<Piece>> = std::collections::HashMap::new();
    let debug = std::env::var("BREP_DEBUG").is_ok();
    for l in &face.loops {
        let m = l.uses.len();
        if m < 2 {
            continue;
        }
        for k in 0..m {
            let (ub, ua) = (&l.uses[(k + m - 1) % m], &l.uses[k]);
            if ub.e == ua.e {
                continue;
            }
            let v = {
                let e = &solid.edges[ua.e];
                solid.points[if ua.fwd { e.v0 } else { e.v1 }]
            };
            // the sides at v: A's first, B's last
            let reach_max = end_side(edges, ua.e, if ua.fwd { 0.0 } else { 1.0 }).max(end_side(edges, ub.e, if ub.fwd { 1.0 } else { 0.0 })) + tol;
            // (edge run away from v, which way that is, the edge it is tested against, which way the loop runs that)
            for (from_v, fwd_v, onto, onto_fwd) in [(ua.e, ua.fwd, ub.e, ub.fwd), (ub.e, !ub.fwd, ua.e, ua.fwd)] {
                let Some(g) = other(onto) else { continue };
                let surf = &solid.faces[g].surf;
                if matches!(surf, Surf::BSpline(_)) {
                    continue;
                }
                for e in [from_v, onto] {
                    cache.entry(e).or_insert_with(|| pieces(edges, e));
                }
                let a: Vec<Piece> = {
                    let p = &cache[&from_v];
                    if fwd_v { p.clone() } else { p.iter().rev().map(|x| x.reversed()).collect() }
                };
                let b = &cache[&onto];
                if a.is_empty() || b.is_empty() {
                    continue;
                }
                // two straight edges from one vertex meet nowhere else (one doubling back along the other is a spike,
                // the sampled test's)
                let straight = |p: &[Piece]| p.len() == 1 && p[0].w.len() == 2;
                if straight(&a) && straight(b) {
                    continue;
                }
                // the band of the other edge's own values on the surface, from the coefficients of its pieces near v
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for pc in b {
                    let (bl, bh) = pc.bbox();
                    let d: f64 = (0..3).map(|k| (bl[k] - v[k]).max(v[k] - bh[k]).max(0.0).powi(2)).sum();
                    if d.sqrt() > reach_max + tol {
                        continue;
                    }
                    let Some((fb, wk, _)) = compose(surf, pc) else { continue };
                    for (x, w) in fb.iter().zip(&wk) {
                        lo = lo.min(x / w);
                        hi = hi.max(x / w);
                    }
                }
                if !(lo <= hi) {
                    continue;
                }
                let Some(found) = passes(surf, &a, lo, hi, v, reach_max, tol, watch)? else { continue };
                let bd = Bound { b, fwd: onto_fwd, surf: &face.surf, sense: face.sense };
                for (pi, s) in found {
                    let q = a[pi].at(s);
                    let reach = dist(q, v);
                    if reach <= tol {
                        continue;
                    }
                    let (_, _, pb) = closest_on(b, q);
                    if dist(pb, q) > tol {
                        continue;
                    }
                    let out = past(&a, (pi, s), &bd, tol);
                    if debug {
                        eprintln!("crossing: face {f} edge {from_v} over edge {onto} (on face {g}'s {}) {reach:.3e} from the vertex, {out:.3e} past it, tolerance {tol:.2e}, deviations {:.2e} + {:.2e}", surf.kind(), edge_dev[from_v], edge_dev[onto]);
                    }
                    // a lobe past the other edge no wider than the tolerance is a sliver, which says nothing, and one
                    // no wider than the two edges' own deviations from their faces may be theirs alone
                    if out > tol.max(edge_dev[from_v] + edge_dev[onto]) {
                        worst = worst.max(reach);
                    }
                }
            }
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bernstein_product_and_halves() {
        // (s) (1 - s) = s - s^2: Bernstein [0, 1/2, 0] at degree 2
        let c = mul(&vec![0.0, 1.0], &vec![1.0, 0.0]);
        assert!((c[1] - 0.5).abs() < 1e-15 && c[0] == 0.0 && c[2] == 0.0);
        let (l, r) = halves(&c);
        assert!((eval(&l, 1.0) - 0.25).abs() < 1e-15 && (eval(&r, 0.0) - 0.25).abs() < 1e-15);
        assert!((eval(&c, 0.3) - 0.21).abs() < 1e-15);
    }
}
