//! Edges as written and the faces' boundary loops in their parameters, shared by the checks and the tessellator.
//!
//! An edge is evaluated at t in [0, 1]: a B-spline edge on its curve, with each face's (u, v) its written pcurve at
//! the same t; an exact edge (a LINE, CIRCLE or ELLIPSE in the file, which a reader takes from v0 to v1 its way round)
//! along that line or arc, with each face's (u, v) the surface point nearest it, in the turn its in-memory pcurve
//! gives (the reader projects it; the face path's own pcurve only picks the turn).
//!
//! Each edge is sampled once (more where its chords stray from the curve, or from either face's surface in the
//! parameters, by more than the deflection), and both its faces take those samples: their triangles then meet along
//! it exactly.

use crate::math::*;
use crate::model::{Exact, Solid};
use crate::watch::{Stop, Watch};
use std::f64::consts::TAU;

/// An exact edge's parameter range along its line (distance) or circle or ellipse (angle), from v0 to v1.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub a0: f64,
    pub a1: f64,
}

pub struct Edges<'s> {
    pub solid: &'s Solid,
    pub range: Vec<Option<Range>>,
    /// each edge's samples (t in [0, 1], rising)
    pub ts: Vec<Vec<f64>>,
    /// each edge's uses: (face, forward)
    pub uses: Vec<Vec<(usize, bool)>>,
}

impl<'s> Edges<'s> {
    pub fn new(solid: &'s Solid) -> Edges<'s> {
        let range = solid
            .edges
            .iter()
            .map(|e| {
                let ex = e.exact.as_ref()?;
                let (p0, p1) = (solid.points[e.v0], solid.points[e.v1]);
                let a0 = ex.angle(p0);
                let mut a1 = ex.angle(p1);
                if let Exact::Circle { .. } | Exact::Ellipse { .. } = ex {
                    if e.v0 == e.v1 {
                        a1 = a0 + TAU;
                    } else {
                        while a1 <= a0 {
                            a1 += TAU;
                        }
                        while a1 - a0 > TAU {
                            a1 -= TAU;
                        }
                    }
                }
                Some(Range { a0, a1 })
            })
            .collect();
        let mut uses = vec![Vec::new(); solid.edges.len()];
        for (f, face) in solid.faces.iter().enumerate() {
            for l in &face.loops {
                for u in &l.uses {
                    uses[u.e].push((f, u.fwd));
                }
            }
        }
        Edges { solid, range, ts: vec![Vec::new(); solid.edges.len()], uses }
    }

    /// The written curve's point at t.
    pub fn point(&self, e: usize, t: f64) -> V3 {
        let edge = &self.solid.edges[e];
        match (&edge.exact, self.range[e]) {
            (Some(ex), Some(r)) => ex.at_angle(r.a0 + (r.a1 - r.a0) * t),
            _ => match &edge.spline {
                Some(c) => c.at(t),
                None => lerp(self.solid.points[edge.v0], self.solid.points[edge.v1], t),
            },
        }
    }

    /// The point at t with the ends exactly on the edge's vertices (as the tessellation joins them).
    pub fn joined(&self, e: usize, t: f64) -> V3 {
        let edge = &self.solid.edges[e];
        if t <= 0.0 {
            self.solid.points[edge.v0]
        } else if t >= 1.0 {
            self.solid.points[edge.v1]
        } else {
            self.point(e, t)
        }
    }

    /// The face's (u, v) at t of this edge's use (forward or not): its written pcurve, or (an exact edge, no pcurve
    /// in the file) the surface's nearest point, in the turn of the in-memory pcurve.
    pub fn uv(&self, e: usize, f: usize, fwd: bool, t: f64) -> V2 {
        let edge = &self.solid.edges[e];
        let surf = &self.solid.faces[f].surf;
        let pc = edge.pcurve(f, fwd);
        if edge.written_pcurves() {
            if let Some(c) = pc {
                return c.at(t);
            }
        }
        // an exact edge's samples run by angle, its in-memory pcurve by its B-spline's t: the seed only picks the turn
        surf.closest(self.point(e, t), pc.map(|c| c.at(t))).0
    }

    /// Samples every edge (deflection: how far a chord may stray from the curve, in 3D and through each face).
    pub fn sample(&mut self, defl: f64, watch: &Watch) -> Result<(), Stop> {
        for e in 0..self.solid.edges.len() {
            let ts = self.sample_one(e, defl, watch)?;
            self.ts[e] = ts;
        }
        Ok(())
    }

    fn sample_one(&self, e: usize, defl: f64, watch: &Watch) -> Result<Vec<f64>, Stop> {
        let edge = &self.solid.edges[e];
        let n0 = match (&edge.exact, self.range[e]) {
            (Some(Exact::Line { .. }), _) => 1,
            (Some(Exact::Circle { .. } | Exact::Ellipse { .. }), Some(r)) => ((r.a1 - r.a0).abs() / (TAU / 16.0)).ceil().max(2.0) as usize,
            _ => edge.spline.as_ref().map_or(1, |c| (2 * c.spans()).clamp(2, 64)),
        };
        let faces: Vec<(usize, bool)> = self.uses[e].clone();
        let mut out = Vec::with_capacity(n0 + 1);
        out.push(0.0);
        let cap = 4000usize;
        // each interval: split while its middle strays
        let strays = |a: f64, b: f64| -> bool {
            let m = 0.5 * (a + b);
            let (pa, pb, pm) = (self.point(e, a), self.point(e, b), self.point(e, m));
            if dist(pm, scale(add(pa, pb), 0.5)) > defl {
                return true;
            }
            // and while its halves turn by more than half the angle, so no chord turns by more than ANGLE
            let (h0, h1) = (sub(pm, pa), sub(pb, pm));
            let (l0, l1) = (norm(h0), norm(h1));
            if l0 > 1e-6 * defl && l1 > 1e-6 * defl && dot(h0, h1) < (0.5 * crate::tess::ANGLE).cos() * l0 * l1 {
                return true;
            }
            for &(f, fwd) in &faces {
                let s = &self.solid.faces[f].surf;
                let (ua, ub, um) = (self.uv(e, f, fwd, a), self.uv(e, f, fwd, b), self.uv(e, f, fwd, m));
                let chord = s.point([0.5 * (ua[0] + ub[0]), 0.5 * (ua[1] + ub[1])]);
                if dist(chord, s.point(um)) > defl {
                    return true;
                }
            }
            false
        };
        for i in 0..n0 {
            let (a, b) = (i as f64 / n0 as f64, (i + 1) as f64 / n0 as f64);
            // depth-first, keeping the order
            let mut stack = vec![(a, b, 0u32)];
            while let Some((a, b, depth)) = stack.pop() {
                watch.tick(1)?;
                if depth < 14 && out.len() < cap && strays(a, b) {
                    let m = 0.5 * (a + b);
                    stack.push((m, b, depth + 1));
                    stack.push((a, m, depth + 1));
                } else {
                    out.push(b);
                }
            }
        }
        Ok(out)
    }
}

/// A face's loop as a polygon in its parameters: each use's samples from its start (its last sample is the next
/// use's first), each with its 3D point and which use it is on; and the gap at each junction (the end of one use's
/// pcurve to the start of the next's, measured on the surface).
#[derive(Clone)]
pub struct Poly {
    pub outer: bool,
    pub uv: Vec<V2>,
    pub p3: Vec<V3>,
    pub use_of: Vec<usize>,
    /// each point's parameter on its use's edge
    pub t_of: Vec<f64>,
    /// (use index, gap in model units) at each junction, the first use's start included
    pub gaps: Vec<(usize, f64)>,
}

/// Every loop of face f as a polygon.
pub fn polygons(edges: &Edges, f: usize) -> Vec<Poly> {
    let mut ps = loop_polygons(edges, f);
    one_point_per_vertex(edges, f, &mut ps);
    ps
}

/// A vertex the face's loops pass more than once (two loops touching at it, or one loop pinched there) is one point:
/// each use's start is its edge's own end, and two edges' ends at one vertex differ by rounding (1e-14), which a
/// triangulation's exact tests read as two points whose sides cross. Copies of a vertex within the solid's tolerance
/// of each other in the face's (scaled) parameters take the first copy's place; copies a period apart (a seam) or
/// apart round a pole stay where they are.
fn one_point_per_vertex(edges: &Edges, f: usize, ps: &mut [Poly]) {
    let face = &edges.solid.faces[f];
    let mut starts: std::collections::HashMap<usize, Vec<(usize, usize)>> = std::collections::HashMap::new();
    for (l, (p, lp)) in ps.iter().zip(&face.loops).enumerate() {
        for i in 0..p.uv.len() {
            if i == 0 || p.use_of[i] != p.use_of[i - 1] {
                let u = &lp.uses[p.use_of[i]];
                let e = &edges.solid.edges[u.e];
                starts.entry(if u.fwd { e.v0 } else { e.v1 }).or_default().push((l, i));
            }
        }
    }
    if starts.values().all(|at| at.len() < 2) {
        return;
    }
    let (su, sv) = crate::check::rates(&face.surf, ps);
    let tol = edges.solid.tol;
    for at in starts.values().filter(|at| at.len() > 1) {
        for k in 1..at.len() {
            let (l, i) = at[k];
            let q = ps[l].uv[i];
            let first = at[..k].iter().copied().find(|&(l0, i0)| {
                let q0 = ps[l0].uv[i0];
                ((q[0] - q0[0]) * su).hypot((q[1] - q0[1]) * sv) <= tol
            });
            if let Some((l0, i0)) = first {
                let (uv, p3) = (ps[l0].uv[i0], ps[l0].p3[i0]);
                ps[l].uv[i] = uv;
                ps[l].p3[i] = p3;
            }
        }
    }
}

fn loop_polygons(edges: &Edges, f: usize) -> Vec<Poly> {
    let face = &edges.solid.faces[f];
    let surf = &face.surf;
    face.loops
        .iter()
        .map(|l| {
            let mut uv = Vec::new();
            let mut p3 = Vec::new();
            let mut use_of = Vec::new();
            let mut t_of = Vec::new();
            let mut ends: Vec<(V2, V2)> = Vec::with_capacity(l.uses.len());
            for (k, u) in l.uses.iter().enumerate() {
                let ts = &edges.ts[u.e];
                let n = ts.len();
                let order: Vec<f64> = if u.fwd { ts.clone() } else { ts.iter().rev().copied().collect() };
                ends.push((edges.uv(u.e, f, u.fwd, order[0]), edges.uv(u.e, f, u.fwd, order[n - 1])));
                for &t in &order[..n - 1] {
                    uv.push(edges.uv(u.e, f, u.fwd, t));
                    p3.push(edges.joined(u.e, t));
                    use_of.push(k);
                    t_of.push(t);
                }
            }
            let m = l.uses.len();
            let gaps = (0..m)
                .map(|k| {
                    let (end, start) = (ends[(k + m - 1) % m].1, ends[k].0);
                    (k, gap(surf, end, start))
                })
                .collect();
            Poly { outer: l.outer, uv, p3, use_of, t_of, gaps }
        })
        .collect()
}

/// How far apart two parameter points are on the surface, as a reader closing a loop in the parameters sees them:
/// the parameter step scaled by the surface's own rates there (a periodic step of a whole turn is a whole turn).
pub fn gap(surf: &crate::surface::Surf, a: V2, b: V2) -> f64 {
    let (_, su, sv) = surf.eval(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]));
    let (du, dv) = (b[0] - a[0], b[1] - a[1]);
    norm(comb([0.0; 3], du, su, dv, sv)).max(dist(surf.point(a), surf.point(b)))
}

/// The sides of a face's loops (scaled to about model units) that cross another inside both: ((loop, side), (loop,
/// side)) pairs, each side from point i to the next. Sides sharing a point do not count.
pub fn crossings(scaled: &[Vec<V2>], watch: &Watch) -> Result<Vec<((usize, usize), (usize, usize))>, Stop> {
    let segs: Vec<(usize, usize)> = scaled.iter().enumerate().flat_map(|(l, p)| (0..p.len()).map(move |i| (l, i))).collect();
    let mut out = Vec::new();
    if segs.len() < 2 {
        return Ok(out);
    }
    let end = |l: usize, i: usize| scaled[l][(i + 1) % scaled[l].len()];
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut total = 0.0;
    for &(l, i) in &segs {
        let (a, b) = (scaled[l][i], end(l, i));
        for k in 0..2 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
        total += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    let cell = (2.0 * total / segs.len() as f64).max(1e-12 * (hi[0] - lo[0]).hypot(hi[1] - lo[1])).max(1e-300);
    let nx = (((hi[0] - lo[0]) / cell).ceil() as usize + 1).min(2048);
    let ny = (((hi[1] - lo[1]) / cell).ceil() as usize + 1).min(2048);
    let cw = ((hi[0] - lo[0]) / nx as f64).max(1e-300);
    let ch = ((hi[1] - lo[1]) / ny as f64).max(1e-300);
    let cx = |x: f64| (((x - lo[0]) / cw).max(0.0) as usize).min(nx - 1);
    let cy = |y: f64| (((y - lo[1]) / ch).max(0.0) as usize).min(ny - 1);
    let mut grid: std::collections::HashMap<(usize, usize), Vec<usize>> = std::collections::HashMap::new();
    for (s, &(l, i)) in segs.iter().enumerate() {
        let (a, b) = (scaled[l][i], end(l, i));
        for gx in cx(a[0].min(b[0]))..=cx(a[0].max(b[0])) {
            for gy in cy(a[1].min(b[1]))..=cy(a[1].max(b[1])) {
                grid.entry((gx, gy)).or_default().push(s);
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    for list in grid.values() {
        watch.tick(list.len() as u32)?;
        for x in 0..list.len() {
            for y in x + 1..list.len() {
                let (s1, s2) = (list[x].min(list[y]), list[x].max(list[y]));
                let ((l1, i1), (l2, i2)) = (segs[s1], segs[s2]);
                if l1 == l2 {
                    let n = scaled[l1].len();
                    if (i1 + 1) % n == i2 || (i2 + 1) % n == i1 {
                        continue;
                    }
                }
                if !seen.insert((s1, s2)) {
                    continue;
                }
                if crosses(scaled[l1][i1], end(l1, i1), scaled[l2][i2], end(l2, i2)) {
                    out.push(((l1, i1), (l2, i2)));
                }
            }
        }
    }
    Ok(out)
}

fn orient(a: V2, b: V2, c: V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether sides ab and cd cross at a point inside both (touching at an end does not count).
fn crosses(a: V2, b: V2, c: V2, d: V2) -> bool {
    let eps = 1e-12;
    let (d1, d2) = (orient(c, d, a), orient(c, d, b));
    let (d3, d4) = (orient(a, b, c), orient(a, b, d));
    let lab = (b[0] - a[0]).hypot(b[1] - a[1]);
    let lcd = (d[0] - c[0]).hypot(d[1] - c[1]);
    let (e1, e2) = (eps * lcd * lab, eps * lab * lcd);
    ((d1 > e1 && d2 < -e1) || (d1 < -e1 && d2 > e1)) && ((d3 > e2 && d4 < -e2) || (d3 < -e2 && d4 > e2))
}

/// Scaled copies of the loops (the surface's mean rates, as the tessellator scales them).
pub fn scaled(surf: &crate::surface::Surf, ps: &[Poly]) -> Vec<Vec<V2>> {
    let (su, sv) = crate::check::rates(surf, ps);
    ps.iter().map(|p| p.uv.iter().map(|q| [q[0] * su, q[1] * sv]).collect()).collect()
}

impl<'s> Edges<'s> {
    /// Splits the samples of the sides that cross in some face's loops, round after round, until none cross or the
    /// crossing sides are as short as the tolerance (the loops then cross for real): a coarse polygon of a narrow
    /// loop can cross where its curves do not. Returns the faces left with crossings.
    pub fn untangle(&mut self, tol: f64, watch: &Watch) -> Result<Vec<usize>, Stop> {
        let left = self.split_crossings(tol, watch)?;
        Ok(left)
    }

    /// Hooks cut for the tessellator: a loop crossing itself next to one of its vertices (see `hook`) loses the
    /// points of the hook, the vertex kept, round by round. The edges lose those samples on every face they bound.
    pub fn clear_at_vertices(&mut self, vtol: f64, watch: &Watch) -> Result<(), Stop> {
        let nf = self.solid.faces.len();
        for f in 0..nf {
            for _round in 0..64 {
                let ps = polygons(self, f);
                let sc = scaled(&self.solid.faces[f].surf, &ps);
                let mut drop: Vec<(usize, f64)> = Vec::new();
                // spikes: a sample whose two sides double back along one line (zero width; a triangulation counts
                // the doubled side once and loses which side is inside)
                for (l, p) in sc.iter().enumerate() {
                    let n = p.len();
                    if n < 3 {
                        continue;
                    }
                    for i in 0..n {
                        if i == 0 || ps[l].use_of[i] != ps[l].use_of[i - 1] {
                            continue;
                        }
                        let (q0, q1, q2) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
                        let (a, b) = ([q1[0] - q0[0], q1[1] - q0[1]], [q2[0] - q1[0], q2[1] - q1[1]]);
                        let (la, lb) = (a[0].hypot(a[1]), b[0].hypot(b[1]));
                        if la > 0.0 && lb > 0.0 && (a[0] * b[1] - a[1] * b[0]).abs() <= 1e-9 * la * lb && a[0] * b[0] + a[1] * b[1] < 0.0 {
                            drop.push((self.solid.faces[f].loops[l].uses[ps[l].use_of[i]].e, ps[l].t_of[i]));
                        }
                    }
                }
                let crossing = if drop.is_empty() { crossings(&sc, watch)? } else { Vec::new() };
                for (a, b) in crossing {
                    if let Some(h) = hook(&sc, &ps, a, b, vtol).filter(|h| h.reach <= vtol || h.vertices == 1) {
                        let l = a.0;
                        for j in h.cut {
                            drop.push((self.solid.faces[f].loops[l].uses[ps[l].use_of[j]].e, ps[l].t_of[j]));
                        }
                    }
                }
                if drop.is_empty() {
                    break;
                }
                for (e, t) in drop {
                    let ts = &mut self.ts[e];
                    if let Some(at) = ts.iter().position(|x| *x == t) {
                        if at > 0 && at + 1 < ts.len() {
                            ts.remove(at);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn split_crossings(&mut self, tol: f64, watch: &Watch) -> Result<Vec<usize>, Stop> {
        let nf = self.solid.faces.len();
        let mut left = Vec::new();
        for f in 0..nf {
            for _round in 0..24 {
                let ps = polygons(self, f);
                let sc = scaled(&self.solid.faces[f].surf, &ps);
                let xs = crossings(&sc, watch)?;
                if xs.is_empty() {
                    break;
                }
                let mut split: Vec<(usize, f64)> = Vec::new();
                for &(a, b) in &xs {
                    for (l, i) in [a, b] {
                        let p = &ps[l];
                        let j = (i + 1) % p.uv.len();
                        let k = p.use_of[i];
                        let u = &self.solid.faces[f].loops[l].uses[k];
                        // the side's parameters on its edge (its far end the next use's start: the edge's own end)
                        let t0 = p.t_of[i];
                        let t1 = if p.use_of[j] == k && j != 0 { p.t_of[j] } else if u.fwd { 1.0 } else { 0.0 };
                        if dist(p.p3[i], if p.use_of[j] == k && j != 0 { p.p3[j] } else { self.joined(u.e, t1) }) > tol {
                            split.push((u.e, 0.5 * (t0 + t1)));
                        }
                    }
                }
                if split.is_empty() {
                    left.push(f);
                    break;
                }
                for (e, t) in split {
                    let ts = &mut self.ts[e];
                    let at = ts.partition_point(|x| *x < t);
                    if ts.get(at).is_none_or(|x| (*x - t).abs() > 1e-15) && at > 0 {
                        ts.insert(at, t);
                    }
                }
            }
        }
        Ok(left)
    }
}

fn seg_dist(a: V2, b: V2, c: V2, d: V2) -> f64 {
    let pd = |p: V2, a: V2, b: V2| {
        let (ax, ay) = (b[0] - a[0], b[1] - a[1]);
        let l2 = ax * ax + ay * ay;
        let t = if l2 > 0.0 { (((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / l2).clamp(0.0, 1.0) } else { 0.0 };
        (p[0] - a[0] - t * ax).hypot(p[1] - a[1] - t * ay)
    };
    if crosses(a, b, c, d) {
        return 0.0;
    }
    pd(a, c, d).min(pd(b, c, d)).min(pd(c, a, b)).min(pd(d, a, b))
}

/// The pairs of different loops of a face that come within `gap` of each other (scaled parameters, about model
/// units), with their nearest approach: two loops that do not share a vertex and touch within the tolerance are one
/// boundary to a reader (OCCT: IntersectingWires).
pub fn touching(scaled: &[Vec<V2>], gap: f64, watch: &Watch) -> Result<Vec<((usize, usize), (usize, usize), f64)>, Stop> {
    let mut out: Vec<((usize, usize), (usize, usize), f64)> = Vec::new();
    if scaled.len() < 2 {
        return Ok(out);
    }
    let end = |l: usize, i: usize| scaled[l][(i + 1) % scaled[l].len()];
    let segs: Vec<(usize, usize)> = scaled.iter().enumerate().flat_map(|(l, p)| (0..p.len()).map(move |i| (l, i))).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut total = 0.0;
    for &(l, i) in &segs {
        let (a, b) = (scaled[l][i], end(l, i));
        for k in 0..2 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
        total += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    let cell = (2.0 * total / segs.len() as f64).max(2.0 * gap).max(1e-300);
    let nx = (((hi[0] - lo[0]) / cell).ceil() as usize + 1).min(2048);
    let ny = (((hi[1] - lo[1]) / cell).ceil() as usize + 1).min(2048);
    let cw = ((hi[0] - lo[0]) / nx as f64).max(1e-300);
    let ch = ((hi[1] - lo[1]) / ny as f64).max(1e-300);
    let cx = |x: f64| (((x - lo[0]) / cw).max(0.0) as usize).min(nx - 1);
    let cy = |y: f64| (((y - lo[1]) / ch).max(0.0) as usize).min(ny - 1);
    let mut grid: std::collections::HashMap<(usize, usize), Vec<usize>> = std::collections::HashMap::new();
    for (s, &(l, i)) in segs.iter().enumerate() {
        let (a, b) = (scaled[l][i], end(l, i));
        for gx in cx(a[0].min(b[0]) - gap)..=cx(a[0].max(b[0]) + gap) {
            for gy in cy(a[1].min(b[1]) - gap)..=cy(a[1].max(b[1]) + gap) {
                grid.entry((gx, gy)).or_default().push(s);
            }
        }
    }
    let mut best: std::collections::HashMap<(usize, usize), ((usize, usize), (usize, usize), f64)> = std::collections::HashMap::new();
    for list in grid.values() {
        watch.tick(list.len() as u32)?;
        for x in 0..list.len() {
            for y in x + 1..list.len() {
                let ((l1, i1), (l2, i2)) = (segs[list[x]], segs[list[y]]);
                if l1 == l2 {
                    continue;
                }
                let (a, b, c, d) = (scaled[l1][i1], end(l1, i1), scaled[l2][i2], end(l2, i2));
                // (loops sharing a vertex meet there by design)
                if a == c || a == d || b == c || b == d {
                    continue;
                }
                let dd = seg_dist(a, b, c, d);
                if dd < gap {
                    let k = (l1.min(l2), l1.max(l2));
                    let e = best.entry(k).or_insert(((l1, i1), (l2, i2), f64::INFINITY));
                    if dd < e.2 {
                        *e = ((l1, i1), (l2, i2), dd);
                    }
                }
            }
        }
    }
    out.extend(best.into_values());
    out.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    Ok(out)
}

/// Where sides ab and cd cross.
pub fn crossing_point(a: V2, b: V2, c: V2, d: V2) -> V2 {
    let (r, q) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
    let den = r[0] * q[1] - r[1] * q[0];
    if den.abs() < 1e-300 {
        return a;
    }
    let t = ((c[0] - a[0]) * q[1] - (c[1] - a[1]) * q[0]) / den;
    [a[0] + t * r[0], a[1] + t * r[1]]
}

/// The vertices of a face's loops (each use's first point) in the scaled parameters.
pub fn vertex_points(scaled: &[Vec<V2>], ps: &[Poly]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (l, p) in ps.iter().enumerate() {
        for i in 0..p.uv.len() {
            if i == 0 || p.use_of[i] != p.use_of[i - 1] {
                out.push((l, i));
            }
        }
    }
    let _ = scaled;
    out
}

/// A hook: sides i and j of one loop cross, and one of the two stretches of the loop between them stays near one of
/// its vertices V. Of the two, the stretch nearer its own nearest vertex (3D) is taken; `reach` is how far it goes
/// from V. Within V's tolerance sphere that is no defect. Beyond it, with V the stretch's only vertex, the edge runs
/// past its vertex and back. `cut` is the stretch's points that are not vertices (the tessellator drops them).
pub struct Hook {
    pub vertex: usize,
    pub vertices: usize,
    pub cut: Vec<usize>,
    pub reach: f64,
}

pub fn hook(scaled: &[Vec<V2>], ps: &[Poly], a: (usize, usize), b: (usize, usize), vtol: f64) -> Option<Hook> {
    let _ = vtol;
    if a.0 != b.0 {
        return None;
    }
    let (l, n) = (a.0, scaled[a.0].len());
    let p3 = &ps[l].p3;
    let is_vertex = |j: usize| j == 0 || ps[l].use_of[j] != ps[l].use_of[j - 1];
    let (i, j) = (a.1.min(b.1), a.1.max(b.1));
    let best = [(i + 1..=j).collect::<Vec<usize>>(), (j + 1..=i + n).map(|k| k % n).collect()]
        .into_iter()
        .filter_map(|st| {
            let verts: Vec<usize> = st.iter().copied().filter(|&k| is_vertex(k)).collect();
            verts
                .iter()
                .map(|&v| (v, st.iter().map(|&k| dist(p3[k], p3[v])).fold(0.0, f64::max)))
                .min_by(|x, y| x.1.total_cmp(&y.1))
                .map(|(v, reach)| (v, reach, verts.len(), st))
        })
        .min_by(|x, y| x.1.total_cmp(&y.1))?;
    let (vertex, reach, vertices, st) = best;
    Some(Hook { vertex, vertices, cut: st.into_iter().filter(|&k| !is_vertex(k)).collect(), reach })
}

/// How a face's loops bound it, by their running in the (scaled) parameters, not by the file's outer flag: loops
/// running the face's way (`material`), the other way (`holes`), and loops no wider than the tolerance (`slivers`,
/// 2 area / length <= tol: a slit or a crack, whose running says nothing).
pub struct Bounds {
    pub material: Vec<usize>,
    pub holes: Vec<usize>,
    pub slivers: Vec<(usize, f64, f64)>,
}

pub fn bounds(sense: bool, scaled: &[Vec<V2>], tol: f64) -> Bounds {
    let want = if sense { 1.0 } else { -1.0 };
    let mut out = Bounds { material: Vec::new(), holes: Vec::new(), slivers: Vec::new() };
    for (i, p) in scaled.iter().enumerate() {
        if p.len() < 2 {
            continue;
        }
        let a = 0.5 * crate::check::area2(p);
        let len: f64 = (0..p.len()).map(|k| (p[(k + 1) % p.len()][0] - p[k][0]).hypot(p[(k + 1) % p.len()][1] - p[k][1])).sum();
        if 2.0 * a.abs() <= len * tol {
            out.slivers.push((i, 2.0 * a.abs() / len.max(1e-300), tol));
        } else if a * want > 0.0 {
            out.material.push(i);
        } else {
            out.holes.push(i);
        }
    }
    out
}

/// A face of a sphere or torus with no loop running its way is the whole surface less its holes. For the
/// tessellator: its loops moved by whole turns into one parameter window, and the window's edge added as a loop
/// running the face's way, seam sides sampled alike (the same points in 3D). None when the face needs none, or when
/// the holes leave no room for the seam.
pub fn complete_domain(face: &crate::model::Face, polys: &[Poly], defl: f64, tol: f64) -> Option<Vec<Poly>> {
    use crate::surface::Surf;
    let surf = &face.surf;
    let (pi, half) = (std::f64::consts::PI, std::f64::consts::FRAC_PI_2);
    let (r_u, r_v, torus) = match surf {
        Surf::Sphere(_, r) => (r.abs(), r.abs(), false),
        Surf::Torus(_, big, small) => (big.abs() + small.abs(), small.abs(), true),
        _ => return None,
    };
    let sc = scaled(surf, polys);
    let bd = bounds(face.sense, &sc, tol);
    if !bd.material.is_empty() || bd.holes.is_empty() {
        return None;
    }
    // a window [u0, u0 + 2 pi) (and [v0, v0 + 2 pi) on a torus) that no loop crosses
    let seam_at = |axis: usize| -> Option<f64> {
        let mut iv: Vec<(f64, f64)> = polys
            .iter()
            .filter(|p| !p.uv.is_empty())
            .map(|p| {
                let lo = p.uv.iter().map(|q| q[axis]).fold(f64::INFINITY, f64::min);
                let hi = p.uv.iter().map(|q| q[axis]).fold(f64::NEG_INFINITY, f64::max);
                let a = lo.rem_euclid(TAU);
                (a, a + (hi - lo))
            })
            .collect();
        iv.sort_by(|x, y| x.0.total_cmp(&y.0));
        let (mut best, mut at) = (0.0, None);
        let mut reach = iv.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max) - TAU; // what wraps past 2 pi
        for &(a, b) in &iv {
            if a - reach > best {
                best = a - reach;
                at = Some(0.5 * (a + reach));
            }
            reach = reach.max(b);
        }
        let _ = pi;
        at.filter(|_| best > 1e-9)
    };
    let u0 = seam_at(0)?;
    let v0 = if torus { seam_at(1)? } else { -half };
    let v1 = if torus { v0 + TAU } else { half };
    let shift = |p: &Poly, axis: usize, w0: f64| -> f64 {
        let lo = p.uv.iter().map(|q| q[axis]).fold(f64::INFINITY, f64::min);
        -((lo - w0) / TAU).floor() * TAU
    };
    let mut out: Vec<Poly> = polys
        .iter()
        .map(|p| {
            let du = shift(p, 0, u0);
            let dv = if torus { shift(p, 1, v0) } else { 0.0 };
            Poly { outer: false, uv: p.uv.iter().map(|q| [q[0] + du, q[1] + dv]).collect(), ..p.clone() }
        })
        .collect();
    let steps = |span: f64, r: f64| -> usize {
        let a = if r > defl { 2.0 * (1.0 - defl / r).acos() } else { 0.5 }.min(crate::tess::ANGLE);
        ((span / a.max(1e-3)).ceil() as usize).clamp(4, 2000)
    };
    let (nu, nv) = (steps(TAU, r_u), steps(v1 - v0, r_v));
    let u1 = u0 + TAU;
    let mut uv: Vec<V2> = Vec::new();
    for k in 0..nu {
        uv.push([u0 + TAU * k as f64 / nu as f64, v0]);
    }
    for k in 0..nv {
        uv.push([u1, v0 + (v1 - v0) * k as f64 / nv as f64]);
    }
    for k in 0..nu {
        uv.push([u1 - TAU * k as f64 / nu as f64, v1]);
    }
    for k in 0..nv {
        uv.push([u0, v1 - (v1 - v0) * k as f64 / nv as f64]);
    }
    if !face.sense {
        uv.reverse();
    }
    let n = uv.len();
    out.push(Poly { outer: true, p3: uv.iter().map(|q| surf.point(*q)).collect(), uv, use_of: vec![0; n], t_of: vec![0.0; n], gaps: Vec::new() });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Face;
    use crate::surface::{Frame, Surf};

    /// A loop as the checks see it: points with the use each starts or lies on (lifted to z = 0 for 3D).
    fn poly(pts: &[(f64, f64, usize)]) -> Poly {
        Poly {
            outer: true,
            uv: pts.iter().map(|p| [p.0, p.1]).collect(),
            p3: pts.iter().map(|p| [p.0, p.1, 0.0]).collect(),
            use_of: pts.iter().map(|p| p.2).collect(),
            t_of: vec![0.5; pts.len()],
            gaps: Vec::new(),
        }
    }

    #[test]
    fn crossing_point_of_two_sides() {
        let x = crossing_point([0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]);
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12);
    }

    // a unit square whose first edge runs 0.1 past its end vertex (1, 0) and back
    fn overshoot() -> Poly {
        poly(&[(0.0, 0.0, 0), (0.5, 0.0, 0), (1.1, 0.05, 0), (1.0, 0.0, 1), (1.0, 0.5, 1), (1.0, 1.0, 2), (0.5, 1.0, 2), (0.0, 1.0, 3), (0.0, 0.5, 3)])
    }

    #[test]
    fn hook_inside_the_tolerance_is_cut() {
        let p = overshoot();
        let sc = vec![p.uv.clone()];
        let xs = crossings(&sc, &Watch::none()).unwrap();
        assert_eq!(xs.len(), 1, "{xs:?}");
        let h = hook(&sc, std::slice::from_ref(&p), xs[0].0, xs[0].1, 0.2).expect("a hook");
        assert_eq!((h.vertex, h.vertices, h.cut.clone()), (3, 1, vec![2]));
        assert!((h.reach - (0.1f64).hypot(0.05)).abs() < 1e-12);
        // the reach is measured in 3D whatever the tolerance: beyond 0.05 it is an overshoot (check_loops' verdict)
        assert!(h.reach > 0.05);
    }

    #[test]
    fn bounds_by_running_and_slivers() {
        let ccw = vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
        let cw_hole = vec![[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 1.0]];
        let slit = vec![[3.0, 3.0], [3.5, 3.0], [3.5, 3.001], [3.0, 3.001]];
        let b = bounds(true, &[ccw.clone(), cw_hole.clone(), slit.clone()], 0.01);
        assert_eq!((b.material, b.holes, b.slivers.iter().map(|s| s.0).collect::<Vec<_>>()), (vec![0], vec![1], vec![2]));
        // a face running the other way swaps them
        let b = bounds(false, &[ccw, cw_hole], 0.01);
        assert_eq!((b.material, b.holes), (vec![1], vec![0]));
    }

    #[test]
    fn sphere_less_a_hole_gets_its_window() {
        let surf = Surf::Sphere(Frame::new([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).unwrap(), 10.0);
        let face = Face { surf, sense: true, loops: Vec::new() };
        // a cap's rim running clockwise in (u, v): the face is the sphere less the cap
        let n = 24;
        let rim: Vec<(f64, f64, usize)> = (0..n).map(|k| {
            let a = -TAU * k as f64 / n as f64;
            (1.0 + 0.3 * a.cos(), 0.2 + 0.3 * a.sin(), 0)
        }).collect();
        let polys = vec![poly(&rim)];
        let whole = complete_domain(&face, &polys, 0.01, 1e-6).expect("a window");
        assert_eq!(whole.len(), 2);
        let w = &whole[1];
        let a = crate::check::area2(&w.uv) / 2.0;
        assert!(a > 0.0, "the window runs the face's way");
        assert!((a - TAU * std::f64::consts::PI).abs() < 1e-9, "the whole (u, v) domain: {a}");
        // the hole inside the window, the seam clear of it
        let (u0, u1) = (w.uv.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min), w.uv.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max));
        assert!(whole[0].uv.iter().all(|q| q[0] > u0 && q[0] < u1));
        // the seam sides alike in 3D
        let side = |u: f64| -> Vec<V3> { w.uv.iter().filter(|q| (q[0] - u).abs() < 1e-12).map(|q| face.surf.point(*q)).collect() };
        let (a, b) = (side(u0), side(u1));
        assert!(!a.is_empty() && a.len() == b.len());
        // a face with a loop running its way needs none
        let ccw: Vec<(f64, f64, usize)> = rim.iter().rev().copied().collect();
        assert!(complete_domain(&face, &[poly(&ccw)], 0.01, 1e-6).is_none());
    }
}
