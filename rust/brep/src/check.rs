//! What makes a solid one a CAD reader takes as it is: the checks OCCT's BRepCheck makes, measured against the
//! tolerance the file declares, plus a few it does not make (a face's parameters past its surface's).
//!
//! - Topology: every edge used twice, the two uses running opposite ways (a seam twice by its face); each loop's uses
//!   end to start; each solid's faces one connected shell.
//! - Geometry: each edge's ends on its vertices; each edge on each face it bounds (sampled where the tessellation
//!   samples it and between); each written pcurve on its edge; each vertex on its faces.
//! - Each face in its parameters: its loops closed (no gap between one use's pcurve and the next's), crossing neither
//!   themselves nor each other, one outer loop round the others, each running the way the face's sense says (counter-
//!   clockwise seen from outside); a periodic face no more than a turn round; a cone's not across its apex, a
//!   sphere's not past a pole; a B-spline face's within its surface's parameters.

use crate::boundary::{Edges, Poly};
use crate::math::*;
use crate::surface::Surf;
use crate::watch::{Stop, Watch};
use serde::Serialize;

#[derive(Serialize, Clone, Debug)]
pub struct Problem {
    pub kind: &'static str,
    pub solid: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex: Option<usize>,
    /// what was measured (a distance in model units, a count, ...)
    pub value: f64,
    /// what it may be
    pub limit: f64,
    /// only a warning: the solid stays valid
    pub warning: bool,
}

/// Kinds that only warn: the solid stays valid.
pub fn warning(kind: &str) -> bool {
    matches!(kind, "fold" | "unused_edge" | "short_edge" | "loops_touch" | "near_seam" | "vertex_crossing" | "sliver_loop" | "outer_flag" | "past_net_edge")
}

pub struct Found {
    pub problems: Vec<Problem>,
    /// the worst of each measure, in model units
    pub worst: Vec<(&'static str, f64)>,
}

struct Ctx<'a> {
    s: usize,
    out: &'a mut Vec<Problem>,
}

impl Ctx<'_> {
    fn add(&mut self, kind: &'static str, face: Option<usize>, edge: Option<usize>, vertex: Option<usize>, value: f64, limit: f64) {
        self.out.push(Problem { kind, solid: self.s, face, edge, vertex, value, limit, warning: warning(kind) });
    }
}

/// The topology and geometry checks of one solid (its edges sampled already).
pub fn check_solid(s: usize, edges: &Edges, polys: &[Vec<Poly>], watch: &Watch) -> Result<Found, Stop> {
    let solid = edges.solid;
    let tol = solid.tol;
    let mut problems = Vec::new();
    let mut c = Ctx { s, out: &mut problems };
    let mut worst = vec![("edge_on_face", 0.0f64), ("pcurve_on_edge", 0.0), ("vertex_on_edge", 0.0), ("vertex_on_face", 0.0), ("loop_gap", 0.0)];
    let mut bump = |k: usize, x: f64| {
        if x > worst[k].1 {
            worst[k].1 = x;
        }
    };

    // topology: each edge's uses
    for (e, us) in edges.uses.iter().enumerate() {
        let edge = &solid.edges[e];
        match us.len() {
            0 => c.add("unused_edge", None, Some(e), None, 0.0, 2.0),
            1 => c.add("free_edge", Some(us[0].0), Some(e), None, 1.0, 2.0),
            2 => {
                if us[0].1 == us[1].1 {
                    c.add("same_direction", Some(us[0].0), Some(e), None, 2.0, 2.0);
                }
                let seam = edge.seam.as_ref().map(|(f, _)| *f);
                if us[0].0 == us[1].0 && seam != Some(us[0].0) {
                    c.add("seam_unmarked", Some(us[0].0), Some(e), None, 2.0, 2.0);
                }
                if let Some(sf) = seam {
                    if us.iter().any(|u| u.0 != sf) {
                        c.add("seam_elsewhere", Some(sf), Some(e), None, 2.0, 2.0);
                    }
                }
            }
            n => c.add("nonmanifold_edge", Some(us[0].0), Some(e), None, n as f64, 2.0),
        }
        for &(f, fwd) in us {
            if edge.pcurve(f, fwd).is_none() && edge.written_pcurves() {
                c.add("no_pcurve", Some(f), Some(e), None, 0.0, 1.0);
            }
        }
    }
    // each loop's uses end to start
    for (f, face) in solid.faces.iter().enumerate() {
        for l in &face.loops {
            let m = l.uses.len();
            if m == 0 {
                c.add("empty_loop", Some(f), None, None, 0.0, 1.0);
                continue;
            }
            for k in 0..m {
                let (a, b) = (&l.uses[k], &l.uses[(k + 1) % m]);
                let (ea, eb) = (&solid.edges[a.e], &solid.edges[b.e]);
                let end = if a.fwd { ea.v1 } else { ea.v0 };
                let start = if b.fwd { eb.v0 } else { eb.v1 };
                if end != start {
                    c.add("loop_open", Some(f), Some(b.e), Some(start), dist(solid.points[end], solid.points[start]), 0.0);
                }
            }
        }
    }
    // one connected shell
    {
        let n = solid.faces.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(p: &mut Vec<usize>, mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for us in &edges.uses {
            for w in us.windows(2) {
                let (a, b) = (root(&mut parent, w[0].0), root(&mut parent, w[1].0));
                parent[a] = b;
            }
        }
        let pieces = (0..n).filter(|&i| root(&mut parent, i) == i).count();
        if pieces > 1 {
            c.add("not_connected", None, None, None, pieces as f64, 1.0);
        }
    }

    // geometry: each edge's ends on its vertices, the edge on its faces, its written pcurves on it
    // (each edge's farthest from its faces, measured)
    let mut edge_dev = vec![0.0f64; solid.edges.len()];
    for (e, edge) in solid.edges.iter().enumerate() {
        watch.tick(8)?;
        let (p0, p1) = (solid.points[edge.v0], solid.points[edge.v1]);
        let (a, b) = match (&edge.exact, &edge.spline) {
            (Some(ex), _) => (dist(p0, ex.project(p0)), dist(p1, ex.project(p1))),
            (None, Some(sp)) => (dist(p0, sp.at(0.0)), dist(p1, sp.at(1.0))),
            _ => (0.0, 0.0),
        };
        for (v, d) in [(edge.v0, a), (edge.v1, b)] {
            bump(2, d);
            if d > tol {
                c.add("vertex_off_edge", None, Some(e), Some(v), d, tol);
            }
        }
        let ts = &edges.ts[e];
        // the samples and the middles between them
        let mut check: Vec<f64> = Vec::with_capacity(2 * ts.len());
        for w in ts.windows(2) {
            check.push(w[0]);
            check.push(0.5 * (w[0] + w[1]));
        }
        check.push(1.0);
        let mut length = 0.0;
        let mut prev = edges.point(e, 0.0);
        for &t in &check[1..] {
            let q = edges.point(e, t);
            length += dist(prev, q);
            prev = q;
        }
        if length <= tol && edges.uses[e].len() == 2 && edge.v0 != edge.v1 {
            c.add("short_edge", edges.uses[e].first().map(|u| u.0), Some(e), None, length, tol);
        }
        let mut faces_done: Vec<usize> = Vec::new();
        for &(f, fwd) in &edges.uses[e] {
            let surf = &solid.faces[f].surf;
            if !faces_done.contains(&f) {
                faces_done.push(f);
                let mut worst_d = 0.0f64;
                for &t in &check {
                    let p = edges.point(e, t);
                    let d = surf.distance(p, Some(edges.uv(e, f, fwd, t)));
                    worst_d = worst_d.max(d);
                }
                watch.tick(check.len() as u32)?;
                edge_dev[e] = edge_dev[e].max(worst_d);
                bump(0, worst_d);
                if worst_d > tol {
                    c.add("edge_off_face", Some(f), Some(e), None, worst_d, tol);
                }
            }
            // a written pcurve: its points through the surface on the edge's curve (at its own parameter, else the
            // nearest point of the curve, as a reader making them agree would find)
            if edge.written_pcurves() {
                if let (Some(pc), Some(sp)) = (edge.pcurve(f, fwd), &edge.spline) {
                    let mut worst_d = 0.0f64;
                    for &t in &check {
                        let q = surf.point(pc.at(t));
                        let mut d = dist(q, sp.at(t));
                        if d > tol {
                            d = d.min(nearest_on_curve(sp, q, t));
                        }
                        worst_d = worst_d.max(d);
                    }
                    bump(1, worst_d);
                    if worst_d > tol {
                        c.add("pcurve_off_edge", Some(f), Some(e), None, worst_d, tol);
                    }
                }
            }
        }
    }
    // each vertex on each face it bounds (at the start of each use)
    for (f, face) in solid.faces.iter().enumerate() {
        for l in &face.loops {
            for u in &l.uses {
                let edge = &solid.edges[u.e];
                let v = if u.fwd { edge.v0 } else { edge.v1 };
                let t0 = if u.fwd { 0.0 } else { 1.0 };
                let d = face.surf.distance(solid.points[v], Some(edges.uv(u.e, f, u.fwd, t0)));
                bump(3, d);
                if d > tol {
                    c.add("vertex_off_face", Some(f), Some(u.e), Some(v), d, tol);
                }
            }
        }
    }

    // each face in its parameters
    for (f, face) in solid.faces.iter().enumerate() {
        watch.tick(16)?;
        let ps = &polys[f];
        for (li, p) in ps.iter().enumerate() {
            for &(k, g) in &p.gaps {
                bump(4, g);
                if g > tol {
                    c.add("loop_gap", Some(f), Some(face.loops[li].uses[k].e), None, g, tol);
                }
            }
        }
        let uses: Vec<Vec<(usize, bool)>> = face.loops.iter().map(|l| l.uses.iter().map(|u| (u.e, u.fwd)).collect()).collect();
        let seam_edge = |e: usize| solid.edges[e].seam.is_some();
        // an edge crossing the one before it at their vertex, proved on the other's surface (field.rs): sampling
        // misses one inside the first chord
        let proved = crate::field::corner_crossings(edges, f, tol, &edge_dev, watch)?;
        loops_in_parameters(&mut c, f, face.sense, &face.surf, ps, &uses, &seam_edge, tol, proved, watch)?;
        let projected = |e: usize| !solid.edges[e].written_pcurves();
        cone_side(&mut c, f, &face.surf, ps, &uses, &projected, tol);
    }
    drop(bump);
    Ok(Found { problems, worst })
}

/// The point of the curve nearest q, from t (Newton on the squared distance).
fn nearest_on_curve(c: &crate::nurbs::Curve3, q: V3, t0: f64) -> f64 {
    let mut t = t0;
    let mut best = f64::INFINITY;
    for _ in 0..20 {
        let (p, d) = c.at_d(t);
        let r = sub(p, q);
        best = best.min(norm(r));
        let dd = dot(d, d);
        if !(dd > 1e-300) {
            break;
        }
        let step = -dot(r, d) / dd;
        let next = (t + step).clamp(0.0, 1.0);
        if (next - t).abs() < 1e-14 {
            break;
        }
        t = next;
    }
    best.min(dist(c.at(t), q))
}

/// Twice the signed area of a closed polygon (counter-clockwise positive).
pub fn area2(uv: &[V2]) -> f64 {
    let n = uv.len();
    (0..n).map(|i| {
        let (a, b) = (uv[i], uv[(i + 1) % n]);
        a[0] * b[1] - a[1] * b[0]
    }).sum()
}

/// Whether point q is inside the polygon (crossing count).
pub fn inside(uv: &[V2], q: V2) -> bool {
    let n = uv.len();
    let mut c = false;
    for i in 0..n {
        let (a, b) = (uv[i], uv[(i + 1) % n]);
        if (a[1] > q[1]) != (b[1] > q[1]) {
            let x = a[0] + (q[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if x > q[0] {
                c = !c;
            }
        }
    }
    c
}

/// A cone has two halves meeting at its apex. An edge written without pcurves is placed on a face by a reader at
/// its nearest points on the cone, on either half (OCCT's projection takes the nearer). A point of such an edge
/// nearer the half the face is not on than the half it is on, and farther than the tolerance from the apex, a reader
/// puts on the other half: the loop folds across the apex there (OCCT: SelfIntersectingWire, UnorientableShape). The
/// worst such point of the face: how far it is off its own half (value) against how far off the other (limit).
fn cone_side(c: &mut Ctx, f: usize, surf: &Surf, ps: &[Poly], uses: &[Vec<(usize, bool)>], projected: &dyn Fn(usize) -> bool, tol: f64) {
    let Surf::Cone(fr, r, t) = surf else { return };
    let (r, t) = (*r, *t);
    if t.abs() < 1e-15 {
        return;
    }
    let apex = -r / t;
    let mut worst: Option<(f64, f64, usize)> = None;
    for (l, p) in ps.iter().enumerate() {
        for i in 0..p.p3.len() {
            let (e, _) = uses[l][p.use_of[i]];
            // a point the face's own placement already puts past the apex is for the apex checks
            if !projected(e) || r + p.uv[i][1] * t < 0.0 {
                continue;
            }
            let q = fr.local(p.p3[i]);
            let (rho, z) = (q[0].hypot(q[1]), q[2]);
            let to_apex = rho.hypot(z - apex);
            if to_apex <= tol {
                continue;
            }
            // in the point's half-plane: its own half is rho = r + z t >= 0, the other rho = -(r + z t) >= 0
            let half = |s: f64| {
                let zs = (z + t * (s * rho - r)) / (1.0 + t * t);
                if s * (r + zs * t) >= 0.0 {
                    (s * (r + zs * t) - rho).hypot(zs - z)
                } else {
                    to_apex
                }
            };
            let (own, other) = (half(1.0), half(-1.0));
            if other < own && worst.is_none_or(|w| own > w.0) {
                worst = Some((own, other, e));
            }
        }
    }
    if let Some((own, other, e)) = worst {
        c.add("cone_other_half", Some(f), Some(e), None, own, other);
    }
}

/// The surface's mean rates |Su|, |Sv| over the points: the scale that makes its parameters about model units.
pub fn rates(surf: &Surf, ps: &[Poly]) -> (f64, f64) {
    let (mut a, mut b, mut n) = (0.0, 0.0, 0usize);
    for p in ps {
        let step = (p.uv.len() / 64).max(1);
        for q in p.uv.iter().step_by(step) {
            let (_, su, sv) = surf.eval(q[0], q[1]);
            a += norm(su);
            b += norm(sv);
            n += 1;
        }
    }
    if n == 0 {
        return (1.0, 1.0);
    }
    let (a, b) = (a / n as f64, b / n as f64);
    (if a > 1e-300 { a } else { 1.0 }, if b > 1e-300 { b } else { 1.0 })
}



fn loops_in_parameters(
    c: &mut Ctx,
    f: usize,
    sense: bool,
    surf: &Surf,
    ps: &[Poly],
    faces_loops: &[Vec<(usize, bool)>],
    seam_edge: &dyn Fn(usize) -> bool,
    tol: f64,
    proved_overshoot: f64,
    watch: &Watch,
) -> Result<(), Stop> {
    if ps.is_empty() {
        c.add("no_loops", Some(f), None, None, 0.0, 1.0);
        return Ok(());
    }
    let (su, sv) = rates(surf, ps);
    let scaled: Vec<Vec<V2>> = ps.iter().map(|p| p.uv.iter().map(|q| [q[0] * su, q[1] * sv]).collect()).collect();
    // one loop running the face's way, the others inside it running the other way (a sphere or torus may have
    // none running its way: the whole surface less its holes); loops no wider than the tolerance say nothing
    let bd = crate::boundary::bounds(sense, &scaled, tol);
    for &(_, w, t) in &bd.slivers {
        c.add("sliver_loop", Some(f), None, None, w, t);
    }
    let closed_surface = matches!(surf, Surf::Sphere(..) | Surf::Torus(..));
    match bd.material.len() {
        1 => {
            let o = bd.material[0];
            if !ps[o].outer {
                c.add("outer_flag", Some(f), None, None, 0.0, 0.0);
            }
            for &h in &bd.holes {
                // a point of the hole a little inside it (the middle of its first side, nudged off it)
                if !inside(&scaled[o], scaled[h][0]) && !inside(&scaled[o], mid(&scaled[h])) {
                    c.add("hole_outside", Some(f), None, None, 0.0, 0.0);
                }
            }
        }
        0 if closed_surface && !bd.holes.is_empty() => {
            for &h in &bd.holes {
                for &g in &bd.holes {
                    if g != h && inside(&scaled[g], scaled[h][0]) && inside(&scaled[g], mid(&scaled[h])) {
                        c.add("hole_in_hole", Some(f), None, None, 0.0, 0.0);
                    }
                }
            }
        }
        0 if bd.holes.is_empty() => {}
        0 => {
            let a = bd.holes.iter().map(|&h| 0.5 * area2(&scaled[h])).fold(0.0, |x: f64, y| if y.abs() > x.abs() { y } else { x });
            c.add("loop_orientation", Some(f), None, None, a, 0.0);
        }
        n => c.add("outer_count", Some(f), None, None, n as f64, 1.0),
    }
    // crossings (the edges' samples were split where their sides crossed, as far as the tolerance: what is left is
    // real)
    {
        let mut self_cross = vec![0usize; scaled.len()];
        let mut cross_pairs = 0usize;
        let mut at_vertex = 0usize;
        let mut overshoot = proved_overshoot;
        for (a, b) in crate::boundary::crossings(&scaled, watch)? {
            match crate::boundary::hook(&scaled, ps, a, b, tol) {
                // inside the vertex's tolerance sphere: no defect
                Some(h) if h.reach <= tol => at_vertex += 1,
                // an edge running past its vertex and back
                Some(h) if h.vertices == 1 => overshoot = overshoot.max(h.reach),
                _ if a.0 == b.0 => self_cross[a.0] += 1,
                _ => cross_pairs += 1,
            }
        }
        if at_vertex > 0 {
            c.add("vertex_crossing", Some(f), None, None, at_vertex as f64, 0.0);
        }
        // a loop doubling back along one line at a vertex: the zero-width limit of an edge running past its vertex
        // and back (no crossing to find); its reach the shorter of the two sides
        for (l, q) in scaled.iter().enumerate() {
            let n = q.len();
            if n < 3 {
                continue;
            }
            let size = q.iter().map(|x| x[0].abs().max(x[1].abs())).fold(0.0, f64::max);
            for i in 0..n {
                if !(i == 0 || ps[l].use_of[i] != ps[l].use_of[i - 1]) {
                    continue;
                }
                let (q0, q1, q2) = (q[(i + n - 1) % n], q[i], q[(i + 1) % n]);
                let (a, b) = ([q1[0] - q0[0], q1[1] - q0[1]], [q2[0] - q1[0], q2[1] - q1[1]]);
                let (la, lb) = (a[0].hypot(a[1]), b[0].hypot(b[1]));
                // no width but rounding: the shorter side's far end off the longer side's line
                if la > 0.0 && lb > 0.0 && (a[0] * b[1] - a[1] * b[0]).abs() <= 1e-12 * size * la.max(lb) && a[0] * b[0] + a[1] * b[1] < 0.0 {
                    let p3 = &ps[l].p3;
                    let reach = dist(p3[(i + n - 1) % n], p3[i]).min(dist(p3[i], p3[(i + 1) % n]));
                    if reach > tol {
                        overshoot = overshoot.max(reach);
                    }
                }
            }
        }
        if overshoot > 0.0 {
            c.add("edge_overshoot", Some(f), None, None, overshoot, tol);
        }
        for &n in &self_cross {
            if n > 0 {
                c.add("loop_self_crossing", Some(f), None, None, n as f64, 0.0);
            }
        }
        if cross_pairs > 0 {
            c.add("loops_cross", Some(f), None, None, cross_pairs as f64, 0.0);
        } else {
            // two loops within the tolerance of each other: at a seam a reader placing a curve can put it a turn
            // round, across the seam (OCCT: IntersectingWires); elsewhere a warning, the tolerance being loose
            let seam_at = |l: usize, i: usize| {
                let k = ps[l].use_of[i];
                faces_loops.get(l).and_then(|uses| uses.get(k)).is_some_and(|&(e, _)| seam_edge(e))
            };
            for ((l1, i1), (l2, i2), d) in crate::boundary::touching(&scaled, tol, watch)? {
                let kind = if seam_at(l1, i1) || seam_at(l2, i2) { "near_seam" } else { "loops_touch" };
                c.add(kind, Some(f), None, None, d, tol);
            }
        }
    }
    // the parameters the face spans against its surface's
    let all = ps.iter().flat_map(|p| p.uv.iter());
    let (mut u0, mut u1, mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for q in all {
        u0 = u0.min(q[0]);
        u1 = u1.max(q[0]);
        v0 = v0.min(q[1]);
        v1 = v1.max(q[1]);
    }
    let slack = |span: f64| 1e-9 * span.abs().max(1.0);
    let (su_, sv_) = (su.max(1e-300), sv.max(1e-300));
    if let Some(p) = surf.period_u() {
        if u1 - u0 > p + slack(p) + tol / su_ {
            c.add("wraps_u", Some(f), None, None, u1 - u0, p);
        }
    }
    if let Some(p) = surf.period_v() {
        if v1 - v0 > p + slack(p) + tol / sv_ {
            c.add("wraps_v", Some(f), None, None, v1 - v0, p);
        }
    }
    match surf {
        Surf::Sphere(..) => {
            let lim = std::f64::consts::FRAC_PI_2;
            if v0 < -lim - 1e-9 || v1 > lim + 1e-9 {
                c.add("past_pole", Some(f), None, None, v0.abs().max(v1.abs()), lim);
            }
        }
        Surf::Cone(_, r, t) => {
            // the apex strictly inside the face's span along the axis (by more than the tolerance)
            if t.abs() > 1e-15 {
                let va = -r / t;
                let margin = tol / t.hypot(1.0).max(1e-300) * 1.0;
                if v0 < va - margin && v1 > va + margin {
                    c.add("across_apex", Some(f), None, None, (v1 - v0).abs(), 0.0);
                }
            }
        }
        Surf::BSpline(s) => {
            // loops past the net's edge: how far (3D) the boundary is from the net there, the net not extended
            let [a0, a1, b0, b1] = s.domain();
            let (eu, ev) = (1e-6 * (a1 - a0), 1e-6 * (b1 - b0));
            let mut worst: Option<f64> = None;
            for p in ps {
                for (q, x) in p.uv.iter().zip(&p.p3) {
                    if q[0] < a0 - eu || q[0] > a1 + eu || q[1] < b0 - ev || q[1] > b1 + ev {
                        let d = dist(*x, surf.point(*q));
                        worst = Some(worst.unwrap_or(0.0).max(d));
                    }
                }
            }
            if let Some(d) = worst {
                c.add(if d <= tol { "past_net_edge" } else { "outside_surface" }, Some(f), None, None, d, tol);
            }
        }
        _ => {}
    }
    Ok(())
}

fn mid(p: &[V2]) -> V2 {
    if p.len() < 2 {
        return p[0];
    }
    [0.5 * (p[0][0] + p[1][0]), 0.5 * (p[0][1] + p[1][1])]
}
