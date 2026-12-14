/**
 * knit/own/build.js — the knitter's B-rep in our own record (rust/brep's model, the one js/subd/faceSolid.js builds and
 * js/knit/brep.js judges and writes), in place of OpenCASCADE. The corners and edges are build.js buildTopo's own
 * (meshTopology, the corner on every surface or on a contact locus, the edge from the surfaces, ssi's curve, the line
 * or circle through the chain, else the spline through it); what OCCT's builders and ShapeFix did is done here:
 *
 *   face     the patch's surface framed as STEP parameterises it (subd/analytic.js, a B-spline as given), its sense
 *            (true: Su x Sv points out of the solid, judged over the patch's triangles), bounded by its edges in mesh
 *            winding
 *   seam     a face whose loops go round its surface (a cylinder's wall, a torus's ring) gets a seam on the
 *            surface's closing line, placed where every loop that goes round crosses it once and no other loop does,
 *            the rims split there; a face with one rim round a pole or an apex closes over it
 *   pcurves  every edge's curve projected into each face's parameters, fitted at the edge's own parameter
 *   tolerance  the largest gap measured: a corner off one of its surfaces, an edge off one of its faces, a pcurve off
 *            its edge, times 1.5 (faceSolid's rule), at least 1e-7 x diagonal
 *
 * The result (an OwnShape) is what knit/own/check.js judges and writes; faceOf maps each label to its face index.
 */

import { distNormal, projectOnto, unfoldChain, interpolateChain, unit, sub, add, dot, scale, norm, cross,
  tangentLocus, ontoLocus, cornerOnLocus, exactCurve, revolvedCircle, onCurve, planeSection, ellipseAngle, ellipseFollows } from '../geometry.js';
import { meshTopology, BODY_STRIDE } from '../mesh.js';
import { BUILD, flagsOf, ssiArcs, tangentPinches, facetArc, arcCrosses, bulgeVolume, EXACT_EDGE_TOL, CONTACT_TOL } from '../build.js';
import { AnalyticSurface, ANALYTIC } from '../../subd/analytic.js';
import { Surface, nzBasis } from '../../nurbs.js';
import { fitCurve, curveAt } from '../../subd/faceSolid.js';

const TAU = 2 * Math.PI;
const bump = (info, k, n = 1) => { info[k] = (info[k] ?? 0) + n; };

// ── edge curves ───────────────────────────────────────────────────────────────────────────────────────────────
//
// An edge runs from vertex v0 to v1 over t in [0, 1]: a line (o + t len d), a circle (c + r (cos t span x + sin t span
// y), round n), an ellipse (c + a cos w x + b sin w y at eccentric angle w = t0 + t span, round n, x its major axis) or
// a B-spline ({p, knots flat on [0, 1], poles}). at(t) its point.

function lineEdge(p0, p1) {
  const d = sub(p1, p0), L = norm(d);
  if (!(L > 0)) return null;
  return { kind: 'line', line: { o: p0, d: scale(d, 1 / L), len: L } };
}

function circleEdge(c, n, x, r, span) {
  return { kind: 'circle', circle: { c, n, x, y: cross(n, x), r, span } };
}

function ellipseEdge(c, n, x, a, b, t0, span) {
  return { kind: 'ellipse', ellipse: { c, n, x, y: cross(n, x), a, b, t0, span } };
}

/** A B-spline edge through pts (closed: back to pts[0], tangent there) as build.js chainEdge builds it. */
function splineEdge(pts, closed) {
  const { poles, knots, mults, degree, t } = interpolateChain(pts, closed);
  const k0 = knots[0], k1 = knots[knots.length - 1], span = k1 - k0 || 1;
  const flat = [];
  knots.forEach((k, i) => { for (let j = 0; j < mults[i]; j++) flat.push((k - k0) / span); });
  flat[0] = 0; flat[flat.length - 1] = 1;
  const curve = { p: degree, knots: flat, poles: poles.map((q) => [...q]) };
  // (a chain through one point twice has no curve: OCCT's Geom_BSplineCurve refuses its knots, and the solve here
  // gives NaN poles, which no file may carry)
  if (!curve.poles.every((q) => q.every(Number.isFinite))) throw new Error('a spline through a repeated point');
  return { kind: 'spline', curve };
}

/** pts less each point within 1e-9 x scaleLen of the one kept before it (an open chain keeps its last point). */
function dedupe(pts, closed, scaleLen) {
  const out = [pts[0]];
  for (const q of pts.slice(1)) if (norm(sub(q, out[out.length - 1])) > 1e-9 * scaleLen) out.push(q);
  if (!closed && out.length > 1) out[out.length - 1] = pts[pts.length - 1];
  return out;
}

function at(e, t) {
  if (e.kind === 'line') return add(e.line.o, scale(e.line.d, t * e.line.len));
  if (e.kind === 'circle') {
    const { c, x, y, r, span } = e.circle, a = t * span;
    return add(c, add(scale(x, r * Math.cos(a)), scale(y, r * Math.sin(a))));
  }
  if (e.kind === 'ellipse') {
    const { c, x, y, a, b, t0, span } = e.ellipse, w = t0 + t * span;
    return add(c, add(scale(x, a * Math.cos(w)), scale(y, b * Math.sin(w))));
  }
  return curveAt(e.curve, t)[0];
}

/**
 * A sphere's poles where they have the most room from its face's boundary (edges sampled): the frame's poles off the
 * face's points (AnalyticSurface's: across their mean direction), or one in the middle of the face (along it), the
 * face then closing over it. Across suits a cap under 45 degrees (90 - its radius of room), along one over 45 (a
 * hemisphere's rim is where across puts its poles: 00007313_000). True when the axis turned along.
 */
function poleRoom(S, bounds, pts) {
  const c = [0, 0, 0];
  for (const q of pts) for (let k = 0; k < 3; k++) c[k] += q[k] / pts.length;
  const m = unit(sub(c, S.C));
  if (!m.every(Number.isFinite)) return false;
  const B = [];
  for (const e of bounds) for (let k = 0; k <= 16; k++) B.push(unit(sub(at(e, k / 16), S.C)));
  const room = (z) => Math.min(...B.map((b) => Math.acos(Math.min(1, Math.abs(dot(z, b))))));
  if (!B.length || room(m) <= room(S.z)) return false;
  const a = Math.abs(m[0]) < 0.6 ? [1, 0, 0] : Math.abs(m[1]) < 0.6 ? [0, 1, 0] : [0, 0, 1];
  S.z = m;
  S.x = unit(sub(a, scale(m, dot(a, m))));
  S.y = cross(S.z, S.x);
  return true;
}

/**
 * The iso line of a cubic B-spline surface S at coordinate k = c (0: u, 1: v) from w0 to w1 of the other coordinate,
 * exactly: a B-spline curve on the other coordinate's knots, its poles each row of S's poles blended by the basis at
 * c, cut to [w0, w1] and run over [0, 1] from w0. null where S is not cubic that way or [w0, w1] leaves its knots.
 */
function isoSpline(S, k, c, w0, w1) {
  const p = k === 0 ? S.pv : S.pu, t = k === 0 ? S.tv : S.tu;
  if (p !== 3) return null;
  const lo = Math.min(w0, w1), hi = Math.max(w0, w1);
  if (!(hi > lo) || lo < t[0] || hi > t[t.length - 1]) return null;
  const b = nzBasis(k === 0 ? S.tu : S.tv, k === 0 ? S.pu : S.pv, c, 0), B = b.ders[0];
  const n = k === 0 ? S.nv : S.nu, poles = [];
  for (let j = 0; j < n; j++) {
    const q = [0, 0, 0];
    for (let i = 0; i < B.length; i++) {
      const o = (k === 0 ? (b.first + i) * S.nv + j : j * S.nv + b.first + i) * 3;
      for (let a = 0; a < 3; a++) q[a] += B[i] * S.P[o + a];
    }
    poles.push(q);
  }
  const t0 = t[0], t1 = t[t.length - 1], a = (lo - t0) / (t1 - t0);
  let cv = { p, knots: Array.from(t, (v) => (v - t0) / (t1 - t0)), poles }, z = (hi - t0) / (t1 - t0);
  if (a > 0) { cv = splitSpline(cv, a)[1]; z = (z - a) / (1 - a); }
  if (z < 1) cv = splitSpline(cv, z)[0];
  if (w1 < w0) cv = { p, knots: cv.knots.map((v) => 1 - v).reverse(), poles: [...cv.poles].reverse() };
  return cv;
}

/** Boehm knot insertion of x into a clamped B-spline until its multiplicity is p + 1 - ... : the curve split at x. */
function splitSpline(c, x) {
  const p = c.p;
  let knots = [...c.knots], poles = c.poles.map((q) => [...q]);
  let mult = knots.filter((k) => k === x).length;
  while (mult < p) {
    let k = 0;
    while (k + 1 < knots.length && knots[k + 1] <= x) k++;
    // x in [knots[k], knots[k + 1]): new poles k - p + 1 .. k
    const Q = [];
    for (let i = 0; i <= poles.length; i++) {
      if (i <= k - p) Q.push(poles[i]);
      else if (i > k) Q.push(poles[i - 1]);
      else {
        const den = knots[i + p] - knots[i], a = den > 0 ? (x - knots[i]) / den : 0;
        Q.push(poles[i - 1].map((v, j) => (1 - a) * v + a * poles[i][j]));
      }
    }
    knots.splice(k + 1, 0, x);
    poles = Q;
    mult++;
  }
  // the pole at x: index of the last knot equal to x minus p
  let last = -1;
  for (let i = 0; i < knots.length; i++) if (knots[i] === x) last = i;
  const cut = last - p;               // poles[cut] is the curve's point at x
  const left = { p, knots: [...knots.slice(0, last + 1), x], poles: poles.slice(0, cut + 1) };
  const right = { p, knots: [x, ...knots.slice(last + 1 - p)], poles: poles.slice(cut) };
  const re = (cv) => { const a = cv.knots[0], b = cv.knots[cv.knots.length - 1], s = b - a || 1; return { p, knots: cv.knots.map((k) => (k - a) / s), poles: cv.poles }; };
  return [re(left), re(right)];
}

/** Two clamped B-splines of one degree joined end to start (C0 at the joint), over [0, 1] by their parameter lengths. */
function joinSplines(a, b, wa = 0.5) {
  const p = a.p;
  const ka = a.knots.map((k) => k * wa), kb = b.knots.map((k) => wa + k * (1 - wa));
  return { p, knots: [...ka.slice(0, ka.length - 1), ...kb.slice(p + 1)], poles: [...a.poles, ...b.poles.slice(1)] };
}

/** Raise a B-spline of degree < 3 to a cubic (only lines and quadratic Beziers come from interpolateChain). */
function cubic(c) {
  if (c.p === 3) return c;
  if (c.p === 1 && c.poles.length === 2) {
    const [a, b] = c.poles;
    return { p: 3, knots: [0, 0, 0, 0, 1, 1, 1, 1], poles: [a, a.map((v, k) => v + (b[k] - v) / 3), a.map((v, k) => v + (2 * (b[k] - v)) / 3), b] };
  }
  if (c.p === 2 && c.poles.length === 3) {
    const [a, m, b] = c.poles;
    return { p: 3, knots: [0, 0, 0, 0, 1, 1, 1, 1], poles: [a, a.map((v, k) => v + (2 / 3) * (m[k] - v)), b.map((v, k) => v + (2 / 3) * (m[k] - v)), b] };
  }
  throw new Error(`no cubic for a degree ${c.p} curve of ${c.poles.length} poles`);
}

/**
 * Each cone a face is on gets the half its triangles are on (params.side: 1 along the axis from the apex, -1 against
 * it), so its corners are placed on that half (geometry.js distNormal): a fit's cone is a double cone, and a corner
 * projected from a mesh point nearer the other half lands on it (00001025_001: nearly flat cones, corners on the
 * other half 0.11 mm off their faces, which a reader places across the apex). A cone whose faces lie on both halves
 * stays double.
 */
function coneSides(mesh, surfaces) {
  const { V, T, F } = mesh;
  const vote = new Map();
  for (let t = 0; t < T.length; t++) {
    const s = surfaces.get(F[t]);
    if (!s || s[0] !== 'cone') continue;
    const p = s[1], a = unit(p.axis), [i, j, k] = T[t];
    const c = [0, 1, 2].map((d) => (V[i][d] + V[j][d] + V[k][d]) / 3);
    vote.set(F[t], (vote.get(F[t]) ?? 0) + Math.sign(dot(sub(c, p.apex), a)));
  }
  const side = new Map();
  for (const [g, n] of vote) {
    const p = surfaces.get(g)[1], s = Math.sign(n), was = side.get(p);
    side.set(p, was === undefined || was === s ? s : 0);
  }
  for (const [p, s] of side) { if (s) p.side = s; else delete p.side; }
}

// ── the build ───────────────────────────────────────────────────────────────────────────────────────────────────

export function buildTopo(eng, mesh, surfaces, { facetLabels = null, only = null, variantOf = null, topo: topoIn = null, ssiCache = undefined } = {}) {
  const { V, T, F, diag: scaleLen } = mesh;
  const info = {};
  const facets = facetLabels ?? new Set();
  const forced = facets.size ? [...F.keys()].filter((t) => facets.has(F[t])) : null;
  const topo = topoIn ?? meshTopology(mesh, forced);
  const { fb, facesAt, corners, chains } = topo;
  Object.assign(info, topo.info);
  const pinchPos = new Map();
  if (BUILD.PINCH) surfaces = tangentPinches(mesh, surfaces, topo, pinchPos, info);
  coneSides(mesh, surfaces);
  const surf = (f) => surfaces.get(f) ?? null;
  const ck = (v, b) => v * BODY_STRIDE + b;
  const inside = only ? (g) => only.has(g) : () => true;
  const baseFlags = flagsOf(null);
  const flagsAt = (groups) => {
    if (variantOf) for (const g of groups) { const v = variantOf.get(g); if (v) return flagsOf(v); }
    return baseFlags;
  };
  const patchTris = new Map();
  for (let t = 0; t < T.length; t++) {
    let l = patchTris.get(F[t]);
    if (!l) patchTris.set(F[t], (l = []));
    l.push(t);
  }
  const labelsSorted = [...patchTris.keys()].sort((a, b) => a - b);

  // corners: build.js buildTopo's place(), unchanged
  const cornerPos = new Map(), arcsOf = new Map();
  const place = (c) => {
    const fl = flagsAt(facesAt.get(c));
    const v = Math.floor(c / BODY_STRIDE);
    const ss = [...facesAt.get(c)].map(surf).filter(Boolean);
    let x = pinchPos.get(c) ?? (ss.length ? projectOnto(ss, V[v], scaleLen) : V[v]);
    const onAll = (y) => y && ss.every(([k, p]) => Math.abs(distNormal(k, p, y)[0]) <= CONTACT_TOL * scaleLen);
    if (fl.contact && !pinchPos.has(c) && ss.length >= 3) {
      const loci = [];
      for (let i = 0; i < ss.length; i++) for (let j = i + 1; j < ss.length; j++) { const L = tangentLocus(ss[i], ss[j], scaleLen); if (L) loci.push(L); }
      if (loci.length >= 2) {
        const y = cornerOnLocus(loci[0], [], x, scaleLen, loci.slice(1));
        if (onAll(y)) { bump(info, 'corner_on_contact'); bump(info, 'corner_on_loci'); return y; }
      }
    }
    if (fl.contact && !pinchPos.has(c)) tangent: for (let i = 0; i < ss.length; i++) for (let j = i + 1; j < ss.length; j++) {
      const L = tangentLocus(ss[i], ss[j], scaleLen);
      if (!L) continue;
      const y = cornerOnLocus(L, ss.filter((_, k) => k !== i && k !== j), x, scaleLen);
      if (onAll(y)) { bump(info, 'corner_on_contact'); return y; }
      break tangent;
    }
    if (fl.exact && !pinchPos.has(c) && ss.length >= 3) {
      for (let i = 0; i < ss.length; i++) {
        for (let j = i + 1; j < ss.length; j++) {
          const L = revolvedCircle(ss[i], ss[j], x, scaleLen);
          if (!L) continue;
          const y = cornerOnLocus(L, ss.filter((_, k) => k !== i && k !== j), x, scaleLen);
          if (onAll(y)) { bump(info, 'corner_on_circle'); return y; }
        }
      }
    }
    return x;
  };
  const points = [], vid = new Map();
  for (const c of corners) {
    if (only && ![...facesAt.get(c)].some(inside)) continue;
    const x = place(c);
    cornerPos.set(c, x);
    vid.set(c, points.length);
    points.push(x);
  }
  const cornerAt = (c) => cornerPos.get(c) ?? (corners.has(c) ? place(c) : null);

  // edges: build.js buildTopo's, each as a curve record in place of an OCCT edge
  const ssiArc = BUILD.SSI ? ssiArcs(mesh, surf, patchTris, info, ssiCache) : () => null;
  const edges = [];
  // corners that are one point (within 1e-9 x diagonal): one corner, and a chain between them with no length no edge
  // (OCCT's ShapeFix_Wire closed the gap such a dropped edge left; its STEP reader merges such vertices)
  const same = new Map();
  const cornerOf = (c) => { while (same.has(c)) c = same.get(c); return c; };
  for (const { a, b, path } of chains) {
    if (only && !inside(a) && !(b >= 0 && inside(b))) continue;
    const fl = flagsAt([a, b]);
    const ss = [surf(a), b >= 0 ? surf(b) : null].filter(Boolean);
    const bd = fb.get(a);
    let locus = fl.contact && ss.length === 2 ? tangentLocus(ss[0], ss[1], scaleLen) : null;
    if (locus) for (const v of [path[0], path[path.length - 1]]) {
      const cp = cornerPos.get(ck(v, bd));
      const on = cp && ontoLocus(locus, cp);
      if (!cp || !on || norm(sub(on, cp)) > CONTACT_TOL * scaleLen) { locus = null; break; }
    }
    const pts = path.map((i) => {
      const cp = cornerPos.get(ck(i, bd));
      if (cp) return cp;
      const x = ss.length ? projectOnto(ss, V[i], scaleLen) : V[i];
      return (locus && ontoLocus(locus, x)) || x;
    });
    if (locus) bump(info, 'edges_on_contact');
    const closed = path[0] === path[path.length - 1];
    const bothPlanes = ss.length === 2 && ss[0][0] === 'plane' && ss[1][0] === 'plane';
    const fa = facets.has(a) ? a : b >= 0 && facets.has(b) ? b : null;
    let cut = null;
    if (BUILD.FACET_ARCS && fa !== null && !closed && path.length === 2 && ss.length === 1 && ss[0][0] !== 'plane' && ss[0][0] !== 'bspline') {
      const q = T[patchTris.get(fa)[0]].map((v) => cornerAt(ck(v, bd)));
      if (q.every(Boolean)) cut = facetArc(q, pts[0], pts[1], ss[0], scaleLen);
      if (cut && arcCrosses(cut, q, arcsOf.get(fa) ?? [], scaleLen)) { cut = null; bump(info, 'facet_arc_crossing'); }
      if (cut) { bump(info, 'facet_arcs'); arcsOf.set(fa, [...(arcsOf.get(fa) ?? []), cut]); }
    }
    const straight = bothPlanes || (fa !== null && !cut);
    const s = ck(path[0], bd), t = ck(path[path.length - 1], bd);
    const v0 = vid.get(s), v1 = vid.get(t);
    if (v0 === undefined || v1 === undefined) { bump(info, 'edge_failed'); continue; }
    const p0 = points[v0], p1 = points[v1];
    if (!closed && cornerOf(s) !== cornerOf(t) && norm(sub(p0, p1)) <= 1e-9 * scaleLen) {
      // two corners at one point are one corner; a chain between them with no length is no edge
      same.set(cornerOf(t), cornerOf(s));
      bump(info, 'corners_merged');
      if (straight || path.every((i) => norm(sub(V[i], V[path[0]])) <= 1e-9 * scaleLen)) { bump(info, 'edge_too_short'); continue; }
    }
    let rec = null;
    try {
      if (cut) rec = splineEdge(cut, false);
      else if (straight && !closed) {
        rec = lineEdge(p0, p1);
      } else {
        const body = closed ? pts.slice(0, -1) : pts;
        let clean = unfoldChain(dedupe(body, closed, scaleLen), closed, info);
        if (clean.length < 2 || (closed && clean.length < 3)) { bump(info, 'edge_too_short'); continue; }
        const arc = fl.ssi && ss.length === 2 && !locus ? ssiArc(a, b, clean, closed) : null;
        if (arc) { clean = dedupe(arc, closed, scaleLen); bump(info, 'edges_ssi'); }
        const ring = closed ? [...clean, clean[0]] : clean, tolE = EXACT_EDGE_TOL * scaleLen;
        let ex = null;
        if (fl.exact && ss.length === 2) {
          const known = locus?.circle ? { circle: { ...locus.circle, x: unit(sub(clean[0], locus.circle.c)) } }
            : locus ? null : revolvedCircle(ss[0], ss[1], clean[0], scaleLen);
          if (known && onCurve(known, ring, tolE)) {
            rec = exactEdge(known, ring, closed, p0, p1, tolE);
            if (rec) { ex = known; bump(info, 'edges_from_surfaces'); }
          }
          // a plane through a cylinder or a cone: the ellipse they cut, from the surfaces, ahead of any line or circle
          // through the chain (a circle within the tolerance of an ellipse still misses it: where two edges meet
          // tangent, as a plane's edges on a cylinder and a sphere closing it, that moved their crossing 1000 times as
          // far along them and the loop crossed itself: 00126686_0)
          if (!ex && !locus) {
            const E = planeSection(ss[0], ss[1], tolE);
            if (E && onCurve(E, ring, tolE)) { rec = exactEdge(E, ring, closed, p0, p1, tolE); if (rec) { ex = E; bump(info, 'edges_from_surfaces'); } }
          }
          if (!ex) ex = exactCurve(ring, tolE);
        }
        if (!rec && ex) rec = exactEdge(ex, ring, closed, p0, p1, tolE);
        if (rec) bump(info, `edges_${rec.kind}`);
        else rec = splineEdge(clean, closed);
      }
    } catch {
      bump(info, 'edge_exception');
      continue;
    }
    if (!rec) { bump(info, 'edge_failed'); continue; }
    edges.push({ ...rec, a, b, s, t, v0, v1, closed: v0 === v1, bound: !!only && b >= 0 && inside(a) !== inside(b) });
  }

  if (same.size) for (const e of edges) {
    e.s = cornerOf(e.s); e.t = cornerOf(e.t); e.v0 = vid.get(e.s); e.v1 = vid.get(e.t); e.closed = e.v0 === e.v1;
  }

  // faces: their surfaces, senses and loops in mesh winding
  const byFace = new Map();
  edges.forEach((e, i) => {
    if (inside(e.a)) (byFace.get(e.a) ?? byFace.set(e.a, []).get(e.a)).push({ s: e.s, t: e.t, e: i, rev: false });
    if (e.b >= 0 && inside(e.b)) (byFace.get(e.b) ?? byFace.set(e.b, []).get(e.b)).push({ s: e.t, t: e.s, e: i, rev: true });
  });
  const faces = [];
  for (const f of labelsSorted) {
    if (!inside(f)) continue;
    const tris = patchTris.get(f);
    const sp = surf(f);
    const facet = facets.has(f);
    if (!sp && !facet) { bump(info, 'face_no_surface'); continue; }
    // a patch with no boundary is a whole closed surface (a ball, a ring): its natural bounds, below
    const natural = !byFace.get(f);
    if (natural && (facet || !(sp[0] === 'sphere' || sp[0] === 'torus'))) { bump(info, 'face_no_edges'); continue; }
    let S, kind, params = null;
    if (facet) {
      const q = T[tris[0]].map((v) => cornerPos.get(ck(v, fb.get(f))));
      const nrm = q.every(Boolean) ? cross(sub(q[1], q[0]), sub(q[2], q[0])) : [0, 0, 0];
      if (norm(nrm) <= 1e-12 * scaleLen * scaleLen) { bump(info, 'facet_degenerate'); continue; }
      kind = 'plane';
      S = new AnalyticSurface('plane', { origin: q[0], normal: unit(nrm) }, q);
    } else {
      [kind, params] = sp;
      const seen = new Set();
      for (const t of tris) for (const v of T[t]) seen.add(v);
      try {
        S = ANALYTIC.has(kind) ? new AnalyticSurface(kind, params, [...seen].map((v) => V[v])) : kind === 'bspline' ? Surface.fromParams(params) : null;
      } catch { S = null; }
      if (!S) { bump(info, 'surface_failed'); continue; }
      if (kind === 'sphere' && !natural && poleRoom(S, byFace.get(f).map((u) => edges[u.e]), [...seen].map((v) => V[v]))) bump(info, 'sphere_poles_inside');
    }
    // sense: Su x Sv against the mesh's outward normals over the patch
    let vote = 0, meanV = 0, areaSum = 0;
    if (facet) vote = 1;
    else for (const t of tris) {
      const cen = T[t].reduce((acc, v) => [acc[0] + V[v][0] / 3, acc[1] + V[v][1] / 3, acc[2] + V[v][2] / 3], [0, 0, 0]);
      const r = S.closest(cen);
      vote += dot(S.normal(r.u, r.v)[1], mesh.N[t]) * mesh.area[t];
      meanV += r.v * mesh.area[t]; areaSum += mesh.area[t];
    }
    // loops: end corner -> an unused edge starting there
    const todo = natural ? [] : byFace.get(f).slice(), loops = [];
    while (todo.length) {
      const first = todo.shift(), loop = [first];
      let cur = first.t;
      while (cur !== first.s) {
        const k = todo.findIndex((u) => u.s === cur);
        if (k < 0) break;
        const u = todo.splice(k, 1)[0];
        loop.push(u);
        cur = u.t;
      }
      if (cur !== first.s) bump(info, 'open_loop');
      loops.push(loop.map(({ e, rev }) => ({ e, rev })));
    }
    const periodic = ANALYTIC.has(kind) ? !!S.periodicU : !!params?.u_periodic;
    const period = [periodic ? (ANALYTIC.has(kind) ? TAU : S.dom[1] - S.dom[0]) : 0, S.periodicV ? TAU : 0];
    faces.push({ label: f, kind, S, params, sense: vote >= 0, loops, tris, facet, periodic, period, meanV: areaSum > 0 ? meanV / areaSum : 0,
      analytic: ANALYTIC.has(kind) || facet });
    if (natural) { naturalBounds(faces[faces.length - 1], points, edges, scaleLen); bump(info, 'natural_faces'); }
  }

  // a B-spline fit that stops short of its edges: extended past them (the same surface inside, continued outside)
  for (const fc of faces) if (fc.kind === 'bspline') extendToEdges(fc, edges, scaleLen, info);
  // adjacent faces on one surface are one face (a surface painted as several groups): their edges between them are
  // no curve of two surfaces (two coaxial tori "meet" in a circle round the axis wherever the paint put the edge:
  // 00004020_016's ring of ten strips), so they go before seams, with build.js tidy's tolerances
  const nMerged = mergeSameDomain(points, edges, faces, 1e-7 * scaleLen, 1e-9, scaleLen);
  if (nMerged) bump(info, 'merged_same_surface', nMerged);
  // the record's inputs as they are before seams split edges: tidy (unify) assembles merged faces from them again
  const pre = { points: points.slice(), edges: edges.map((e) => ({ ...e })), faces: faces.map((f) => ({ ...f, loops: f.loops.map((l) => l.map((u) => ({ ...u }))) })), scaleLen };
  const shape = assemble(mesh, { points, edges, faces, info, scaleLen, surfaces: surf });
  Object.defineProperty(shape, '_pre', { value: pre });
  shape._mesh = { oriented: !!mesh.oriented };
  shape._patchArea = new Map();
  for (const [g, tris] of patchTris) { let A = 0; for (const t of tris) A += mesh.area[t]; shape._patchArea.set(g, A); }
  const faceOf = new Map();
  shape.faces.forEach((fc, i) => { if (!fc.dropped) for (const g of fc.labels ?? [fc.label]) faceOf.set(g, i); });
  Object.defineProperty(faceOf, '_shape', { value: shape });
  const boundaryEdges = new Set();
  if (only) shape.edges.forEach((e, i) => { if (e.bound) boundaryEdges.add(i); });
  return { shape, faceOf, info, ratios: shape.ratios, boundaryEdges, bulge: only ? 0 : bulgeVolume(mesh, surfaces, facets) };
}

/** An exact line or circle edge from v0 (p0) to v1 (p1) following the chain's direction (build.js exactEdge). */
function exactEdge(ex, pts, closed, p0, p1, tol = 0) {
  if (ex.line) return closed ? null : lineEdge(p0, p1);
  if (ex.ellipse) {
    // from p0's eccentric angle round n the way pts[1] lies (else n turned over, which turns the angles), to p1's
    let E = ex.ellipse;
    const from = (E) => { const w0 = ellipseAngle(E, p0), d = ellipseAngle(E, pts[1]) - w0; return [w0, ((d % TAU) + TAU) % TAU]; };
    let [w0, d1] = from(E);
    if (d1 > Math.PI) { E = { ...E, n: scale(E.n, -1) }; [w0, d1] = from(E); }
    let span = closed ? TAU : ((ellipseAngle(E, p1) - w0) % TAU + TAU) % TAU;
    if (!(span > 1e-9)) return null;
    // (pts the chain's ring, a closed one ending on its first point)
    if (!ellipseFollows(E, w0, span, pts, tol)) return null;
    return ellipseEdge(E.c, unit(E.n), E.x, E.a, E.b, w0, span);
  }
  let { c, n, x } = ex.circle;
  const angle = (q, nn) => {
    const w = sub(q, c), y = cross(nn, x);
    let t = Math.atan2(dot(w, y), dot(w, x));
    return t < 0 ? t + TAU : t;
  };
  if (angle(pts[1], n) > Math.PI) n = scale(n, -1);
  const t1 = closed ? TAU : angle(pts[pts.length - 1], n);
  if (!(t1 > 1e-9)) return null;
  return circleEdge(c, unit(n), unit(sub(x, scale(unit(n), dot(x, unit(n))))), ex.circle.r, t1);
}

// ── seams, pcurves, tolerance: the record ─────────────────────────────────────────────────────────────────────

/** Samples along an edge in its own direction: [{x, t}], enough to follow it round a surface. */
function samplesOf(e, scaleLen) {
  let n;
  if (e.kind === 'line') n = 8;
  else if (e.kind === 'circle') n = Math.max(8, Math.ceil(e.circle.span / (Math.PI / 32)));
  else if (e.kind === 'ellipse') n = Math.max(8, Math.ceil(e.ellipse.span / (Math.PI / 32)));
  else n = Math.max(8, 4 * (e.curve.poles.length - 1));
  const out = [];
  for (let k = 0; k <= n; k++) out.push({ x: at(e, k / n), t: k / n });
  return out;
}

function assemble(mesh, { points, edges, faces, info, scaleLen }) {
  const absTol = 1e-9 * scaleLen;           // EXACT: an exact edge's or seam's points on its surface within this
  // seams: every face whose surface closes round
  for (const f of faces) if (!f.natural && (f.periodic || (f.kind === 'torus'))) {
    // the rule for rims and holes first; where it fails, undone and the general composition; where that fails too,
    // the first rule's failure as it was (its splits kept, the face dropped)
    const sctx = { points, edges, faces, info, scaleLen };
    let mark = checkpoint(f, sctx), why = null;
    try { seamFace(f, sctx); } catch (err) { why = String(err?.message ?? err).slice(0, 100); }
    if (!why) { sctx.journal = null; continue; }
    rollback(mark, f, sctx);
    mark = checkpoint(f, sctx);
    try {
      composeSeams(f, sctx);
      sctx.journal = null;
      bump(info, 'seams_composed');
      continue;
    } catch (err) {
      rollback(mark, f, sctx);
      bump(info, 'compose_failed');
      (info.compose_why ??= []).length < 8 && info.compose_why.push(`${f.label} ${f.kind}: ${String(err?.message ?? err).slice(0, 80)}`);
    }
    try { seamFace(f, sctx); } catch (err) { f.failed = `seam: ${String(err?.message ?? err).slice(0, 100)}`; bump(info, 'seam_failed'); }
  }
  // pcurves: each edge on each face that needs one (no plane needs one for an exact edge: a reader projects it)
  const pcs = edges.map(() => []);
  let edgeTol = 0;
  const faceGap = faces.map(() => 0);     // each face's largest gap (its edges' and corners' distances): who sets the tolerance
  const gap = (fi, d) => { if (d > faceGap[fi]) faceGap[fi] = d; if (d > edgeTol) edgeTol = d; };
  const usesOf = edges.map(() => []);
  faces.forEach((f, fi) => { if (!f.failed) for (const l of f.loops) for (const u of l) usesOf[u.e].push({ fi, rev: u.rev }); });
  edges.forEach((e, ei) => {
    if (e.seamOf !== undefined) {
      // a seam's gap: its curve from its face's surface along each of its two pcurves
      let fi = faces.indexOf(e.seamOf);
      if (fi < 0) fi = faces.findIndex((g) => g.label === e.seamOf.label);
      if (fi < 0 || faces[fi].failed) return;
      const S = faces[fi].S;
      for (const pc of e.seam.pcurves) for (let j = 0; j <= 16; j++) {
        const [u, v] = curveAt(pc, j / 16)[0];
        gap(fi, norm(sub(at(e, j / 16), S.eval(u, v).S)));
      }
      return;
    }
    for (const { fi, rev } of usesOf[ei]) {
      const f = faces[fi];
      if (pcs[ei].some((p) => p.face === fi)) continue;       // an edge a face uses twice (a slit): one pcurve
      if (f.kind === 'plane' && e.kind !== 'spline') {
        // its gap from the plane still counts
        for (let k = 0; k <= 8; k++) gap(fi, Math.abs(f.S.signedDistance(at(e, k / 8))[0]));
        continue;
      }
      const r = pcurveOn(f, e, scaleLen);
      if (r.error) { f.failed = r.error; bump(info, 'pcurve_failed'); continue; }
      pcs[ei].push({ face: fi, pc: r.pc, rev });
      gap(fi, r.tol);
    }
  });
  // corners off their surfaces
  const vFaces = points.map(() => new Set());
  faces.forEach((f, fi) => { if (!f.failed) for (const l of f.loops) for (const u of l) { vFaces[edges[u.e].v0].add(fi); vFaces[edges[u.e].v1].add(fi); } });
  vFaces.forEach((fs, v) => { for (const fi of fs) { const r = nearestOn(faces[fi].S, points[v]); gap(fi, norm(sub(r.S, points[v]))); } });
  // the record (faces that failed are left out: their labels go missing, which the repair reads)
  const outFaces = faces.map((f) => ({
    label: f.label, labels: f.labels, kind: f.kind, dropped: !!f.failed, why: f.failed ?? null, facet: f.facet,
    params: f.kind === 'bspline' ? { poles: f.params.poles, tu: f.params.tu, tv: f.params.tv, pu: f.params.pu ?? 3, pv: f.params.pv ?? 3 } : f.S.stepParams(),
    sense: f.sense,
    bounds: f.bounds ?? f.loops.map((l, li) => ({ outer: li === outerOf(f, l, f.loops, pcs, edges), edges: l.map((u) => ({ e: u.e, forward: !u.rev })) })),
  }));
  const outEdges = edges.map((e, ei) => {
    const o = { v0: e.v0, v1: e.v1, curve: null, exact: null, pcurves: pcs[ei], bound: e.bound, a: e.a, b: e.b };
    if (e.kind === 'line') o.exact = { line: { o: e.line.o, d: e.line.d, len: e.line.len } };
    else if (e.kind === 'circle') o.exact = { circle: { c: e.circle.c, n: e.circle.n, r: e.circle.r, x: e.circle.x } };
    else if (e.kind === 'ellipse') o.exact = { ellipse: { c: e.ellipse.c, n: e.ellipse.n, x: e.ellipse.x, a: e.ellipse.a, b: e.ellipse.b } };
    else o.curve = e.curve;
    if (e.seam) {
      // (a natural face's seams are made with the build's own face, which unify's copies stand in for: by label)
      const fi = faces.indexOf(e.seamOf);
      o.seam = { face: fi >= 0 ? fi : faces.findIndex((g) => g.label === e.seamOf.label), pcurves: e.seam.pcurves };
    }
    return o;
  });
  return { own: true, points, faces: outFaces, edges: outEdges, tolerance: Math.max(1.5 * edgeTol, 1e-7 * scaleLen), diag: scaleLen, faceGap,
    ratios: new Map(), info };
}

/** Which loop of a face is its outer one: the largest in its parameters (faceSolid's rule). */
function outerOf(f, loop, loops, pcs, edges) {
  if (loops.length === 1) return 0;
  if (f._outer !== undefined) return f._outer;
  const areas = loops.map((l) => {
    let a = 0;
    const pts = [];
    for (const u of l) {
      const e = edges[u.e];
      const n = e.kind === 'line' ? 2 : 16;
      for (let j = 0; j < n; j++) {
        const t = u.rev ? 1 - j / n : j / n, x = at(e, t);
        const r = f.S.closest(x, pts.length ? pts[pts.length - 1] : null);
        pts.push([r.u, r.v]);
      }
    }
    for (let i = 0; i < pts.length; i++) { const p = pts[i], q = pts[(i + 1) % pts.length]; a += p[0] * q[1] - p[1] * q[0]; }
    return Math.abs(a);
  });
  f._outer = areas.indexOf(Math.max(...areas));
  return f._outer;
}

/**
 * A pcurve of edge e on face f: e's points at 8 x spans + 1 parameters (24 at least) projected onto f's surface, each
 * from the last (u, and a torus's v, unwrapped along the edge), placed in the face's window (by its middle; ends on the
 * seam snapped onto it), fitted on the edge's own knots (a line or circle: a cubic on [0, 1] split 8 ways), refined
 * until it follows the edge within its own fit or the refinements run out. {pc, tol} or {error}.
 */
function pcurveOn(f, e, scaleLen) {
  const S = f.S, periodicU = f.periodic, P = f.period[0] || TAU, Pv = f.period[1] || TAU;
  const base = e.kind === 'spline' ? cubic(e.curve).knots : [0, 0, 0, 0, 1, 1, 1, 1];
  // the edge's points and the surface's own distance from them, by parameter: a finer split samples them again
  // (j / m and 2j / 2m are one double)
  const pt = new Map(), ownAt = new Map();
  const ptAt = (t) => { let x = pt.get(t); if (!x) pt.set(t, (x = at(e, t))); return x; };
  const ownOf = (t) => { let d = ownAt.get(t); if (d === undefined) { const x = ptAt(t); ownAt.set(t, (d = norm(sub(nearestOn(S, x).S, x)))); } return d; };
  let best = null;
  for (const split of [1, 2, 4, 8, 16]) {
    const knots = refine(base, e.kind === 'spline' ? split : 8 * split), spans = new Set(knots).size - 1, m = Math.max(24, 8 * spans);
    const ts = Array.from({ length: m + 1 }, (_, j) => j / m), uv = [];
    let prev = null, guess = null;
    for (const t of ts) {
      const x = ptAt(t);
      // (the guess is the last point as the surface gave it: unwrapped, it can lie outside the domain, where a
      // B-spline's polynomial runs on rather than round, and Newton set off from there finds a side of the domain)
      const r = nearestOn(S, x, guess);
      guess = [r.u, r.v];
      let u = r.u, v = r.v;
      if (prev && periodicU) { while (u - prev[0] > P / 2) u -= P; while (prev[0] - u > P / 2) u += P; }
      if (prev && S.periodicV) { while (v - prev[1] > Pv / 2) v -= Pv; while (prev[1] - v > Pv / 2) v += Pv; }
      uv.push([u, v]);
      prev = [u, v];
    }
    const win = (k, lo, hi) => {
      const Pk = hi - lo, a = Math.min(...uv.map((q) => q[k])), b = Math.max(...uv.map((q) => q[k]));
      const shift = Math.floor(((a + b) / 2 - lo) / Pk) * Pk;
      if (b - shift > hi + 1e-3 * Pk || a - shift < lo - 1e-3 * Pk) return false;
      uv.forEach((q, i) => {
        q[k] -= shift;
        // (an end on the seam lands on its side exactly; points between stay where the surface put them)
        if (i === 0 || i === uv.length - 1) {
          if (Math.abs(q[k] - lo) < 1e-3 * Pk) q[k] = lo;
          if (Math.abs(q[k] - hi) < 1e-3 * Pk) q[k] = hi;
        }
        q[k] = Math.min(hi, Math.max(lo, q[k]));
      });
      return true;
    };
    if (periodicU) {
      const [u0, u1] = f.window ?? S.dom;
      if (!win(0, u0, u1)) return { error: 'an edge crosses the seam of a face that closes round' };
    }
    if (S.periodicV) {
      const lo = f.vWindow ? f.vWindow[0] : S.vRef - Math.PI, hi = lo + Pv;
      if (!win(1, lo, hi)) return { error: 'an edge crosses the tube seam of a torus face' };
    }
    const pc = fitCurve(uv, { ts, knots });
    let tol = 0;
    for (const t of ts) tol = Math.max(tol, norm(sub(S.eval(...curveAt(pc, t)[0]).S, ptAt(t))));
    // the surface's own distance from the edge is no pcurve error: what is left past it is
    let own = 0;
    for (const t of ts) own = Math.max(own, ownOf(t));
    if (!best || tol < best.tol) best = { pc: { p: 3, knots: pc.knots, poles: pc.poles }, tol };
    if (best.tol <= own + 1e-9 * scaleLen) break;
  }
  return best;
}

/**
 * The point of S nearest x, from guess when given (S.closest). A guess only starts the search: where a fit folds,
 * Newton can end held against a side of the domain, which is no closest point; a B-spline's point found there is
 * sought again from the nearest grid sample and the nearer taken (one found inside stays, so a pcurve keeps to its
 * sheet).
 */
function nearestOn(S, x, guess = null) {
  const r = S.closest(x, guess);
  if (!(S instanceof Surface) || !onSide(S, r)) return r;
  const g = S.closest(x, gridStart(S, x));
  return norm(sub(g.S, x)) < norm(sub(r.S, x)) ? g : r;
}

/** Whether a closest point r lies on a side of the B-spline's domain that does not close round. */
function onSide(S, r) {
  const [u0, u1, v0, v1] = S.dom, [cu, cv] = S.closed(), eu = 1e-9 * (u1 - u0), ev = 1e-9 * (v1 - v0);
  return (!cu && (r.u <= u0 + eu || r.u >= u1 - eu)) || (!cv && (r.v <= v0 + ev || r.v >= v1 - ev));
}

/** The B-spline's grid sample nearest x (nurbs.js Surface.grid), as a start for closest. */
function gridStart(S, x) {
  const { U, V, G } = S.grid();
  let best = Infinity, k0 = 0;
  for (let k = 0; k < U.length; k++) {
    const d = (G[k * 3] - x[0]) ** 2 + (G[k * 3 + 1] - x[1]) ** 2 + (G[k * 3 + 2] - x[2]) ** 2;
    if (d < best) { best = d; k0 = k; }
  }
  return [U[k0], V[k0]];
}

function refine(knots, f) {
  if (f === 1) return knots;
  const u = [...new Set(knots)], lo = knots.filter((k) => k === knots[0]).length, out = [];
  for (let i = 0; i + 1 < u.length; i++) for (let j = 0; j < f; j++) out.push(u[i] + ((u[i + 1] - u[i]) * j) / f);
  return [...Array(lo - 1).fill(u[0]), ...out, ...Array(lo).fill(u[u.length - 1])];
}

// ── seams ───────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * A face on a surface periodic in u (and a torus in v): loops traced round the surface, the seam placed where each loop
 * that goes round crosses it once and none other does (the crossings furthest from the loops' corners), the rims split
 * there, and the loops joined into one by the seam edge (two rims), or closed over the pole or apex (one rim).
 */
function seamFace(f, ctx) {
  const { points, edges, info, scaleLen } = ctx;
  const S = f.S;
  // a torus's v window first: the u seam's pieces are laid in it
  const dirs = [];
  if (S.periodicV) dirs.push(1);
  if (f.periodic) dirs.push(0);
  for (const k of dirs) {
    const traces = f.loops.map((l) => trace(f, l, edges, scaleLen, k));
    const turns = traces.map((tr) => tr.turn);
    if (turns.some((x) => Math.abs(x) > 1)) throw new Error(`a loop goes round ${Math.max(...turns.map(Math.abs))} times`);
    // where the seam goes: on an analytic surface any angle (720 tried); a B-spline net's knots
    const wrap = f.analytic ? 720 : f.params.poles.length - (f.params.pu ?? 3);
    const lo = k === 0 ? (f.analytic ? 0 : S.dom[0]) : S.vRef - Math.PI;
    const h = f.period[k] / wrap;
    // a hole the seam crosses twice can be cut (the seam then runs rim, hole, hole, ..., rim: closeOver), where the seam
    // joins rims round u; the fewest cut, none where one can be
    const canCut = k === 0 && turns.some((x) => x !== 0);
    // and with the most room: the least angle from the seam to any hole it does not cut and to any corner of a rim (a
    // seam grazing a hole leaves a reader's own pcurves a wrap away from it: 00003357_004's 24 slots)
    const P0 = f.period[k];
    const circ = (c, s0) => { const d = (((c - s0) % P0) + P0) % P0; return Math.min(d, P0 - d); };
    let best = null;
    for (let j = 0; j < wrap; j++) {
      const s0 = lo + j * h;
      let bad = 0, room = Infinity, cuts = 0;
      for (const tr of traces) {
        const hits = crossings(tr, s0);
        if (!tr.turn && hits.length === 2 && canCut) { cuts++; continue; }
        bad += Math.abs(hits.length - Math.abs(tr.turn));
        if (tr.turn) for (const e of tr.ends) room = Math.min(room, circ(tr.seq[e].c, s0));
        else for (const q of tr.seq) room = Math.min(room, circ(q.c, s0));
      }
      if (!best || bad < best.bad || (bad === best.bad && (cuts < best.cuts || (cuts === best.cuts && room > best.room)))) best = { j, bad, room, cuts };
    }
    if (best.bad) throw new Error(`no seam crosses each rim once (${best.bad} crossings wrong)`);
    const shift = best.j * h;
    if (k === 0) {
      if (f.analytic) S.rotate(shift);
      else {
        const pu = f.params.pu ?? 3, n = f.params.poles.length - pu, P2 = f.params.poles.slice(0, n);
        const rot = P2.slice(best.j).concat(P2.slice(0, best.j));
        f.params = { ...f.params, poles: rot.concat(rot.slice(0, pu)) };
        f.S = Surface.fromParams(f.params);
      }
      f.window = f.analytic ? [0, TAU] : [f.S.dom[0], f.S.dom[1]];
    } else {
      f.vWindow = [lo + shift, lo + shift + f.period[1]];
      S.vRef = lo + shift + Math.PI;
    }
    const rims = traces.map((tr, li) => (tr.turn ? li : -1)).filter((li) => li >= 0);
    if (!rims.length) continue;
    if (k === 1 && dirs.length === 2) throw new Error('a torus face goes round both ways');
    // the rims split where they cross the seam (traced again in the turned frame)
    const at0 = new Map();
    for (const li of rims) {
      const tr = trace(f, f.loops[li], edges, scaleLen, k);
      const q = splitAtSeam(f, li, tr, k, ctx);
      at0.set(li, q);
    }
    // the holes it cuts, split at both crossings: which of the two arcs between them lies at the window's high side
    const cuts = [];
    if (best.cuts) {
      const lo0 = f.window[0];
      for (let li = 0; li < f.loops.length; li++) {
        if (rims.includes(li)) continue;
        const tr = trace(f, f.loops[li], edges, scaleLen, k);
        const hits = crossings(tr, lo0);
        if (hits.length === 0) continue;
        if (hits.length !== 2) throw new Error(`a hole crosses the seam ${hits.length} times`);
        const c0 = crossingParam(f, li, tr, k, hits[0], ctx), c1 = crossingParam(f, li, tr, k, hits[1], ctx);
        // arc X: the samples after the first crossing up to the second; below the seam's value = the window's high side
        let sum = 0, n = 0;
        for (let i = hits[0] + 1; i <= hits[1]; i++) { sum += tr.seq[i].c - c0.target; n++; }
        const xHigh = n ? sum / n < 0 : false;
        const [q0, q1] = splitTwice(c0, c1, ctx);
        cuts.push({ li, q0, q1, xHigh });
      }
      bump(info, 'seam_holes_cut', cuts.length);
    }
    closeOver(f, rims, at0, k, ctx, cuts);
    bump(info, rims.length === 2 ? 'seams' : 'seams_over_pole');
  }
}

/** A loop's samples in its direction with the coordinate k unwrapped, where each use starts, and its turns. */
function trace(f, loop, edges, scaleLen, k) {
  const S = f.S, seq = [], ends = [], P = f.period[k];
  loop.forEach((u, ui) => {
    const e = edges[u.e], smp = samplesOf(e, scaleLen), n = smp.length;
    ends.push(seq.length);
    for (let j = 0; j + 1 < n; j++) {
      const i = u.rev ? n - 1 - j : j;
      seq.push({ x: smp[i].x, t: smp[i].t, tn: smp[u.rev ? i - 1 : i + 1].t, ui });
    }
  });
  let prev = null, last = null;
  for (const s of seq) {
    const r = S.closest(s.x, prev);
    prev = [r.u, r.v];
    let c = k === 0 ? r.u : r.v;
    if (last !== null) { while (c - last > P / 2) c -= P; while (last - c > P / 2) c += P; }
    s.c = last = c;
  }
  let back = seq.length ? seq[0].c - last : 0;
  while (back > P / 2) back -= P;
  while (back < -P / 2) back += P;
  return { seq, ends, P, turn: seq.length ? Math.round((last + back - seq[0].c) / P) : 0 };
}

/** The sample segments of a trace that cross c = s0 (or its copies a turn apart). */
function crossings({ seq, turn, P }, s0) {
  const hits = [];
  for (let i = 0; i < seq.length; i++) {
    const a = seq[i].c, b = i + 1 < seq.length ? seq[i + 1].c : seq[0].c + turn * P;
    if (Math.floor((a - s0) / P) !== Math.floor((b - s0) / P)) hits.push(i);
  }
  return hits;
}

/**
 * Splits loop li of face f where it crosses the seam (coordinate k = the window's start): the edge there cut in two at
 * the crossing (by bisection on its own parameter), its other face's loop given both halves; a closed edge (a ring)
 * started there instead. Returns the vertex at the crossing.
 */
function splitAtSeam(f, li, tr, k, ctx) {
  const lo = k === 0 ? f.window[0] : f.vWindow[0];
  const hits = crossings(tr, lo);
  if (hits.length !== 1) throw new Error(`a rim crosses its seam ${hits.length} times`);
  const { ei, t } = crossingParam(f, li, tr, k, hits[0], ctx);
  return splitEdge(ei, t, ctx);
}

/**
 * Where loop li's trace crosses the seam at its sample segment i: the edge and its parameter there (bisection between
 * the two samples), and the seam's value it crosses (target).
 */
function crossingParam(f, li, tr, k, i, ctx) {
  const { edges } = ctx;
  const S = f.S;
  const lo = k === 0 ? f.window[0] : f.vWindow[0];
  const s = tr.seq[i], s2 = tr.seq[(i + 1) % tr.seq.length];
  const P = tr.P, ca = s.c, cb = i + 1 < tr.seq.length ? s2.c : tr.seq[0].c + tr.turn * P;
  const target = lo + Math.max(Math.floor((ca - lo) / P), Math.floor((cb - lo) / P)) * P;
  const u = f.loops[li][s.ui], e = edges[u.e];
  // bisection along the edge between the two samples (t rising or falling with the loop)
  let ta = s.t, tb = s.tn;
  const coord = (t, guess) => {
    const r = S.closest(at(e, t));
    let c = k === 0 ? r.u : r.v;
    while (c - guess > P / 2) c -= P;
    while (guess - c > P / 2) c += P;
    return c;
  };
  let a = 0, b = 1;
  for (let it = 0; it < 60; it++) {
    const w = (a + b) / 2, t = ta + w * (tb - ta), c = coord(t, ca + w * (cb - ca));
    if ((c - target) * (cb - ca) < 0) a = w; else b = w;
  }
  const t = ta + ((a + b) / 2) * (tb - ta);
  return { ei: u.e, t, target };
}

/** Splits edge ei at its parameter t (a closed edge is restarted there): returns the new vertex. */
function splitEdge(ei, t, ctx) {
  const { points, edges, faces } = ctx;
  const e = edges[ei], X = at(e, t), q = points.length;
  if (t <= 1e-9 || t >= 1 - 1e-9) return t <= 1e-9 ? e.v0 : e.v1;
  // (a seam tried and undone: what this changes, for rollback)
  const J = ctx.journal;
  if (J) J.push({ ei, prev: { ...e } });
  points.push(X);
  // a ring restarted at X keeps one edge, which only a loop holding it alone can take: a ring another face walks as
  // part of a longer loop (a hole's rim touching the outer boundary at its vertex) is split in two there instead
  const alone = faces.every((fc) => fc.loops.every((l) => l.length === 1 || !l.some((u) => u.e === ei)));
  if (e.closed && !alone) e.closed = false;
  if (e.closed) {
    // a ring restarted at X: the same curve from t round to t
    if (e.kind === 'circle') {
      const { c, n, r } = e.circle;
      Object.assign(e, circleEdge(c, n, unit(sub(X, c)), r, TAU));
    } else if (e.kind === 'ellipse') {
      const { c, n, x, a, b, t0, span } = e.ellipse;
      Object.assign(e, ellipseEdge(c, n, x, a, b, t0 + t * span, TAU));
    } else if (e.kind === 'spline') {
      const [l, r] = splitSpline(cubic(e.curve), t);
      e.curve = joinSplines(r, l, 1 - t);
    } else throw new Error('a closed line');
    e.v0 = e.v1 = q;
    e.closed = false;                // (a second split, at another face's seam, makes it two open edges)
    e.restarted = true;
    return q;
  }
  let first, second;
  if (e.kind === 'line') {
    first = lineEdge(points[e.v0], X); second = lineEdge(X, points[e.v1]);
  } else if (e.kind === 'circle') {
    const { c, n, x, r, span } = e.circle;
    first = circleEdge(c, n, x, r, t * span);
    second = circleEdge(c, n, unit(sub(X, c)), r, (1 - t) * span);
  } else if (e.kind === 'ellipse') {
    const { c, n, x, a, b, t0, span } = e.ellipse;
    first = ellipseEdge(c, n, x, a, b, t0, t * span);
    second = ellipseEdge(c, n, x, a, b, t0 + t * span, (1 - t) * span);
  } else {
    const [l, r] = splitSpline(cubic(e.curve), t);
    first = { kind: 'spline', curve: l }; second = { kind: 'spline', curve: r };
  }
  const ej = edges.length;
  edges.push({ ...e, ...second, v0: q, v1: e.v1, closed: false });
  Object.assign(e, first, { v1: q });
  // every loop using ei now uses ei then ej (forward), or ej then ei (reversed)
  for (const fc of faces) for (const l of fc.loops) {
    let saved = false;
    for (let i = 0; i < l.length; i++) {
      if (l[i].e !== ei) continue;
      if (J && !saved) { J.push({ loop: l, prev: l.slice() }); saved = true; }
      l.splice(i, 1, ...(l[i].rev ? [{ e: ej, rev: true }, { e: ei, rev: true }] : [{ e: ei, rev: false }, { e: ej, rev: false }]));
      i++;
    }
  }
  return q;
}

/**
 * Splits at two crossings (edge, parameter) of one loop: the later first on a shared open edge (the earlier then at its
 * share of the first piece), a ring restarted at the first and split at the second where it then lies. Returns the
 * two vertices in the crossings' order.
 */
function splitTwice(c0, c1, ctx) {
  const { edges } = ctx;
  if (c0.ei !== c1.ei) return [splitEdge(c0.ei, c0.t, ctx), splitEdge(c1.ei, c1.t, ctx)];
  const e = edges[c0.ei];
  if (e.closed) {
    const q0 = splitEdge(c0.ei, c0.t, ctx);
    const t1 = (((c1.t - c0.t) % 1) + 1) % 1;
    if (edges[c0.ei].closed || edges[c0.ei].restarted) return [q0, splitEdge(c0.ei, t1, ctx)];
    // (split open, not restarted: c0.ei now runs to q0, the new last edge on from it)
    return c1.t > c0.t ? [q0, splitEdge(edges.length - 1, (c1.t - c0.t) / (1 - c0.t), ctx)] : [q0, splitEdge(c0.ei, c1.t / c0.t, ctx)];
  }
  const [a, b] = c0.t < c1.t ? [c0, c1] : [c1, c0];
  const qb = splitEdge(b.ei, b.t, ctx), qa = splitEdge(a.ei, a.t / b.t, ctx);
  return c0.t < c1.t ? [qa, qb] : [qb, qa];
}

/**
 * Joins a face's rims (split at the seam, each starting at its seam vertex) by a seam edge on the closing line: one
 * loop A, seam, B, seam back (A the rim whose coordinate rises along it); one rim closes over the pole (a sphere's) or
 * the apex (a cone's) instead: A, seam up to it, seam back. The seam is the exact line or circle where both its ends
 * are on the closing line within 1e-9 x diagonal, else the curve along that line between them.
 */
function closeOver(f, rims, at0, k, ctx, cuts = []) {
  const { points, edges, scaleLen } = ctx;
  const S = f.S, EXACT = 1e-9 * scaleLen;
  const [lo, hi] = k === 0 ? f.window : f.vWindow;
  const fromSeam = rims.map((li) => {
    const l = f.loops[li], q = at0.get(li);
    const i = l.findIndex((u) => (u.rev ? edges[u.e].v1 : edges[u.e].v0) === q);
    if (i < 0) throw new Error('a rim does not start at its seam vertex');
    return l.slice(i).concat(l.slice(0, i));
  });
  const rise = fromSeam.map((l) => { const tr = trace(f, l, edges, scaleLen, k); return tr.turn; });
  // the other coordinate of a vertex, in the face's window where that coordinate closes round too (a torus's v: the
  // pcurves are fitted there, so the seam's must be)
  const otherWin = k === 0 ? (S.periodicV ? [f.vWindow ? f.vWindow[0] : S.vRef - Math.PI, f.period[1]] : null) : (f.periodic && f.window ? [f.window[0], f.period[0]] : null);
  const other = (q) => {
    const r = nearestOn(S, points[q]);
    let w = k === 0 ? r.v : r.u;
    if (otherWin) w = otherWin[0] + ((((w - otherWin[0]) % otherWin[1]) + otherWin[1]) % otherWin[1]);
    return w;
  };
  // seam pcurve: a line at coordinate c from w0 to w1 of the other coordinate
  const iso = (c, w0, w1) => ({ p: 1, knots: [0, 0, 1, 1], poles: k === 0 ? [[c, w0], [c, w1]] : [[w0, c], [w1, c]] });
  let A, B, qa, qb, wa, wb;
  if (rims.length === 2) {
    const [i0, i1] = rise[0] > 0 ? [0, 1] : [1, 0];
    A = fromSeam[i0]; B = fromSeam[i1]; qa = at0.get(rims[i0]); qb = at0.get(rims[i1]);
    if (rise[i0] <= 0 || rise[i1] >= 0) throw new Error('two rims that go round the same way');
    wa = other(qa); wb = other(qb);
  } else {
    // one rim: the pole or apex on the face's side of it
    A = fromSeam[0]; qa = at0.get(rims[0]); wa = other(qa);
    if (k !== 0) throw new Error('one rim round a torus tube');
    let pole;
    if (f.kind === 'sphere') {
      // the face's side: the mean v of its triangles' centroids against the rim's
      pole = Math.PI / 2 * Math.sign(meanOther(f) - wa || 1);
    } else if (f.kind === 'cone') {
      pole = -S.R / S.tanA;
      if (Math.sign(meanOther(f) - wa) !== Math.sign(pole - wa)) throw new Error('a cone rim with no apex on the face\'s side');
    } else throw new Error(`one rim on a ${f.kind}`);
    const P = S.eval(0, pole).S;
    qb = points.length; points.push(P); wb = pole; B = [];
  }
  // A rises from lo to hi (a falling single rim from hi to lo): the seam's forward use where A ends
  const forwardC = rise[rims.length === 2 ? (rise[0] > 0 ? 0 : 1) : 0] > 0 ? hi : lo;
  const backC = forwardC === hi ? lo : hi;
  // a seam piece's curve, from q0 (at w0) to q1 (at w1) along coordinate lo: the exact line or circle where both its
  // ends are on the closing line within EXACT, else the curve along that line
  const evalIso = (w) => (k === 0 ? S.eval(lo, w).S : S.eval(w, lo).S);
  const piece = (q0, w0, q1, w1) => {
    const va = points[q0], vb = points[q1];
    let rec = null;
    if (f.analytic && k === 0) {
      const onIso = (x, w) => norm(sub(evalIso(w), x)) <= EXACT;
      if (onIso(va, w0) && onIso(vb, w1)) {
        if (f.kind === 'cylinder' || f.kind === 'cone') rec = lineEdge(va, vb);
        else if (f.kind === 'sphere' || f.kind === 'torus') {
          const e = add(scale(S.x, Math.cos(lo)), scale(S.y, Math.sin(lo)));
          const c = f.kind === 'torus' ? add(S.C, scale(e, S.R)) : S.C, r = f.kind === 'torus' ? S.r : S.R;
          const n = scale(cross(e, S.z), w1 > w0 ? 1 : -1), x = unit(sub(va, c)), y = cross(n, x), xb = sub(vb, c);
          let span = Math.atan2(dot(xb, y), dot(xb, x));
          if (span <= 0) span += TAU;
          rec = circleEdge(c, n, x, r, span);
        }
        if (rec) for (let j = 0; j <= 16; j++) if (norm(sub(at(rec, j / 16), evalIso(w0 + (j / 16) * (w1 - w0)))) > EXACT) { rec = null; break; }
      }
    }
    if (!rec && S instanceof Surface) {
      const cv = isoSpline(S, k, lo, w0, w1);
      if (cv) rec = { kind: 'spline', curve: cv };
    }
    if (!rec) {
      const m = 24, ts = Array.from({ length: m + 1 }, (_, j) => j / m);
      const pts = ts.map((t, j) => (j === 0 ? va : j === m ? vb : evalIso(w0 + t * (w1 - w0))));
      rec = { kind: 'spline', curve: cubic(fitCurve(pts, { ts, tol: EXACT })) };
    }
    const se = edges.length;
    edges.push({ ...rec, v0: q0, v1: q1, closed: false, seamOf: f, seam: { pcurves: [iso(forwardC, w0, w1), iso(backC, w0, w1)] }, a: f.label, b: f.label, bound: false });
    return se;
  };
  // the holes the seam cuts: each loop from its first crossing vertex to its second (X) and back (Y); the arc on the
  // forward side runs along the seam's forward use, from its vertex nearer A (a) to the one nearer B (b)
  const start = (u) => (u.rev ? edges[u.e].v1 : edges[u.e].v0);
  const fwdHigh = forwardC === hi;
  const holes = cuts.map(({ li, q0, q1, xHigh }) => {
    const l = f.loops[li], i0 = l.findIndex((u) => start(u) === q0), i1 = l.findIndex((u) => start(u) === q1);
    if (i0 < 0 || i1 < 0) throw new Error('a cut hole does not pass its seam vertices');
    const r0 = l.slice(i0).concat(l.slice(0, i0)), n01 = (i1 - i0 + l.length) % l.length;
    const X = r0.slice(0, n01), Y = r0.slice(n01), fx = xHigh === fwdHigh;
    const a = fx ? q0 : q1, b = fx ? q1 : q0;
    return { li, fwd: fx ? X : Y, back: fx ? Y : X, a, b, wa: other(a), wb: other(b) };
  });
  const dir = Math.sign(wb - wa) || 1;
  holes.sort((p, q) => dir * (p.wa - q.wa));
  let w = wa;
  for (const hh of holes) {
    if (!(dir * (hh.wa - w) >= 0 && dir * (hh.wb - hh.wa) > 0)) throw new Error('the holes the seam cuts do not lie in turn along it');
    w = hh.wb;
  }
  if (!(dir * (wb - w) >= 0)) throw new Error('a hole the seam cuts lies past its rim');
  // the pieces: A's end to the first hole, hole to hole, the last to B
  const stops = [[qa, wa], ...holes.flatMap((hh) => [[hh.a, hh.wa], [hh.b, hh.wb]]), [qb, wb]];
  const pieces = [];
  for (let i = 0; i < stops.length; i += 2) pieces.push(piece(stops[i][0], stops[i][1], stops[i + 1][0], stops[i + 1][1]));
  const up = [], down = [];
  pieces.forEach((se, i) => {
    up.push({ e: se, rev: false });
    if (i < holes.length) up.push(...holes[i].fwd);
  });
  for (let i = pieces.length - 1; i >= 0; i--) {
    down.push({ e: pieces[i], rev: true });
    if (i > 0) down.push(...holes[i - 1].back);
  }
  const loop = [...A, ...up, ...B, ...down];
  const rest = f.loops.filter((_, li) => !rims.includes(li) && !holes.some((hh) => hh.li === li));
  f.loops = [loop, ...rest];
  f._outer = 0;
}

// ── the general seam ────────────────────────────────────────────────────────────────────────────────────────────


/** What a seam try may change on face f and the shared edges: undone by rollback (splitEdge journals its changes). */
function checkpoint(f, ctx) {
  ctx.journal = [];
  const S = f.S;
  return { nE: ctx.edges.length, nP: ctx.points.length, loops: f.loops, window: f.window, vWindow: f.vWindow, outer: f._outer,
    S, params: f.params, frame: f.analytic ? { x: S.x, y: S.y, z: S.z, vRef: S.vRef } : null };
}

function rollback(m, f, ctx) {
  const J = ctx.journal ?? [];
  for (let i = J.length - 1; i >= 0; i--) {
    const j = J[i];
    if (j.loop) j.loop.splice(0, j.loop.length, ...j.prev);
    else ctx.edges[j.ei] = j.prev;
  }
  ctx.edges.length = m.nE;
  ctx.points.length = m.nP;
  f.loops = m.loops; f.window = m.window; f.vWindow = m.vWindow; f._outer = m.outer;
  f.S = m.S; f.params = m.params;
  if (m.frame) Object.assign(f.S, m.frame);
  ctx.journal = null;
}

/**
 * The general seam, for a face whose loops seamFace cannot join (a loop round twice, a torus face round both ways,
 * a hole or a face longer than a turn): the window placed where the loops cross the surface's closing lines fewest
 * times (then with the most room from their corners), each loop cut where it crosses them (its edges split there),
 * each piece laid in the window's cell of the parameters, and the cell's region composed: from each piece's end along
 * the cell's side, the region on the left, to the next piece's start. The sides walked are seam edges (the closing
 * line's 3D curve, a pcurve on each side of the cell, used once from each side); a sphere's pole or a cone's apex
 * side is walked over at its point; a side that runs on (a cylinder's ends) bounds nothing, so a walk onto it fails.
 * The composed loop going round the region (positive area in the face's sense) is the outer one, the rest its holes;
 * none going round (the cell less holes): the cell's whole boundary is the outer loop, where every side closes.
 */
function composeSeams(f, ctx) {
  const { points, edges, scaleLen } = ctx;
  const per = [!!f.periodic, !!f.S.periodicV];
  if (!per[0]) throw new Error('a face closing round in v only');
  for (const k of [0, 1]) if (per[k]) placeSeam(f, k, ctx);
  const S = f.S, EXACT = 1e-9 * scaleLen, sigma = f.sense ? 1 : -1;
  const lo = [f.window[0], per[1] ? f.vWindow[0] : 0], P = [f.period[0], per[1] ? f.period[1] : 0];
  // every loop cut where it crosses a closing line: the crossings found on each coordinate's trace, the edges split
  const events = [];
  f.loops.forEach((l, li) => {
    for (const k of [0, 1]) {
      if (!per[k]) continue;
      const tr = trace(f, l, edges, scaleLen, k);
      for (const i of crossings(tr, lo[k])) events.push(crossingParam(f, li, tr, k, i, ctx));
    }
  });
  const cuts = splitAll(events, ctx);
  // the pieces, each in the cell: [u, v] samples shifted by whole periods, ends on the cell's sides
  const start = (u) => (u.rev ? edges[u.e].v1 : edges[u.e].v0), end = (u) => (u.rev ? edges[u.e].v0 : edges[u.e].v1);
  const pieces = [], closedLoops = [];
  let vMin = Infinity, vMax = -Infinity;
  for (const loop0 of f.loops) {
    const at0 = loop0.findIndex((u) => cuts.has(start(u)));
    const loop = at0 > 0 ? loop0.slice(at0).concat(loop0.slice(0, at0)) : loop0.slice();
    const tr = trace2(f, loop, edges, scaleLen, per);
    for (const q of tr.seq) { vMin = Math.min(vMin, q.c[1]); vMax = Math.max(vMax, q.c[1]); }
    const shift = (c, mid) => c.map((x, k) => (per[k] ? x - Math.floor((mid[k] - lo[k]) / P[k]) * P[k] : x));
    if (at0 < 0) {
      // no crossing: the loop as it is, moved into the cell
      const mid = tr.seq[0].c;
      closedLoops.push({ uses: loop, uv: tr.seq.map((q) => shift(q.c, mid)) });
      continue;
    }
    const cutAt = [];
    loop.forEach((u, i) => { if (cuts.has(start(u))) cutAt.push(i); });
    for (let m = 0; m < cutAt.length; m++) {
      const i0 = cutAt[m], i1 = m + 1 < cutAt.length ? cutAt[m + 1] : loop.length;
      const s0 = tr.ends[i0], s1 = i1 < loop.length ? tr.ends[i1] : tr.seq.length;
      const smp = tr.seq.slice(s0, s1).map((q) => q.c);
      // the end: the next piece's first point, or the loop's first one a turn on
      const last = smp[smp.length - 1], qe = end(loop[i1 - 1]);
      const re = S.closest(points[qe], last);
      const ce = [re.u, re.v];
      for (const k of [0, 1]) if (per[k]) { while (ce[k] - last[k] > P[k] / 2) ce[k] -= P[k]; while (last[k] - ce[k] > P[k] / 2) ce[k] += P[k]; }
      const mid = smp.length > 1 ? smp[Math.floor(smp.length / 2)] : [(smp[0][0] + ce[0]) / 2, (smp[0][1] + ce[1]) / 2];
      const uv = [...smp, ce].map((c) => shift(c, mid));
      pieces.push({ uses: loop.slice(i0, i1), uv, q0: start(loop[i0]), q1: qe });
    }
  }
  // the cell's sides: u periodic (left, right: the u seam); v a torus's seam, a sphere's poles, a cone's apex, else
  // running on
  let vb, vt, bottom, top;
  if (per[1]) { vb = lo[1]; vt = lo[1] + P[1]; bottom = top = 'seam'; }
  else if (f.kind === 'sphere') { vb = -Math.PI / 2; vt = Math.PI / 2; bottom = top = 'pole'; }
  else if (f.kind === 'cone' && Math.abs(S.tanA) > 0) {
    const va = -S.R / S.tanA;
    if (va <= vMin) { vb = va; vt = vMax + 1; bottom = 'pole'; top = 'open'; } else { vb = vMin - 1; vt = va; bottom = 'open'; top = 'pole'; }
  } else { vb = vMin - 1; vt = vMax + 1; bottom = top = 'open'; }
  const W = P[0], H = vt - vb, L = 2 * W + 2 * H, uLo = lo[0], uHi = lo[0] + W;
  const sideOf = (c) => {
    const eu = 1e-6 * W, ev = 1e-6 * (per[1] ? P[1] : 1);
    const at = [];
    if (Math.abs(c[0] - uLo) <= eu) at.push(3);
    if (Math.abs(c[0] - uHi) <= eu) at.push(1);
    if (per[1] && Math.abs(c[1] - vb) <= ev) at.push(0);
    if (per[1] && Math.abs(c[1] - vt) <= ev) at.push(2);
    if (at.length !== 1) throw new Error(at.length ? 'a loop crosses at a corner of the cell' : `a piece ends inside the cell (${c.map((x) => x.toFixed(6))} in u ${uLo.toFixed(6)}..${uHi.toFixed(6)})`);
    return at[0];
  };
  // the perimeter coordinate, anticlockwise from the bottom-left corner
  const sOf = (c, side) => (side === 0 ? c[0] - uLo : side === 1 ? W + (c[1] - vb) : side === 2 ? W + H + (uHi - c[0]) : 2 * W + H + (vt - c[1]));
  const cornerS = [0, W, W + H, 2 * W + H];
  const cornerUV = [[uLo, vb], [uHi, vb], [uHi, vt], [uLo, vt]];
  const sideType = [bottom, 'seam', top, 'seam'];
  for (const pc of pieces) {
    pc.side0 = sideOf(pc.uv[0]); pc.side1 = sideOf(pc.uv[pc.uv.length - 1]);
    pc.s0 = sOf(pc.uv[0], pc.side0); pc.s1 = sOf(pc.uv[pc.uv.length - 1], pc.side1);
  }
  // corner vertices: a torus's four corners are one point; a sphere's are its poles; a cone's, its apex
  const cornerV = new Map();
  const cornerVertex = (ci) => {
    const key = per[1] ? 'all' : ci < 2 ? 'bottom' : 'top';
    if (!cornerV.has(key)) { cornerV.set(key, points.length); points.push(S.eval(cornerUV[ci][0], cornerUV[ci][1]).S); }
    return cornerV.get(key);
  };
  // seam edges by side and interval: each walked once from each side
  const seams = new Map();
  const iso = (k, c, w0, w1) => ({ p: 1, knots: [0, 0, 1, 1], poles: k === 0 ? [[c, w0], [c, w1]] : [[w0, c], [w1, c]] });
  const seamUse = (side, qa, wa, qb, wb) => {
    const k = side === 1 || side === 3 ? 0 : 1;
    const cX = side === 1 ? uHi : side === 3 ? uLo : side === 2 ? vt : vb, cO = side === 1 ? uLo : side === 3 ? uHi : side === 2 ? vb : vt;
    const key = `${k}:${Math.min(wa, wb).toFixed(9)}:${Math.max(wa, wb).toFixed(9)}`;
    const had = seams.get(key);
    if (had) {
      if (had.side === side || had.uses >= 2) throw new Error('a seam walked twice from one side');
      had.uses++;
      return { e: had.e, rev: true };
    }
    const rec = isoCurve(f, k, k === 0 ? uLo : vb, wa, wb, points[qa], points[qb], EXACT);
    const se = edges.length;
    edges.push({ ...rec, v0: qa, v1: qb, closed: false, seamOf: f, seam: { pcurves: [iso(k, cX, wa, wb), iso(k, cO, wa, wb)] }, a: f.label, b: f.label, bound: false });
    seams.set(key, { e: se, side, uses: 1 });
    return { e: se, rev: false };
  };
  // the run along the cell's sides from (s0, q0) to (s1, q1), the way the region keeps on the left
  const run = (s0, q0, c0, s1, q1, c1) => {
    const uses = [], poly = [];
    let d = sigma > 0 ? s1 - s0 : s0 - s1;
    d = ((d % L) + L) % L;
    if (d < 1e-12 * L) return { uses, poly };
    // the corners passed, in order
    const stops = [{ q: q0, c: c0, s: s0 }];
    for (let j = 0; j < 4; j++) {
      const sc = cornerS[sigma > 0 ? j : (4 - j) % 4];
      const dj = ((((sigma > 0 ? sc - s0 : s0 - sc) % L) + L) % L);
      if (dj > 1e-12 * L && dj < d - 1e-12 * L) stops.push({ corner: sigma > 0 ? j : (4 - j) % 4, dj });
    }
    stops.sort((a, b) => (a.dj ?? -1) - (b.dj ?? -1));
    stops.push({ q: q1, c: c1, s: s1, dj: d });
    for (const st of stops) if (st.corner !== undefined) { st.q = cornerVertex(st.corner); st.c = cornerUV[st.corner]; }
    for (let i = 0; i + 1 < stops.length; i++) {
      const A = stops[i], B = stops[i + 1];
      poly.push(A.c);
      // the side both lie on
      const sides = [0, 1, 2, 3].filter((sd) => onSide(A.c, sd) && onSide(B.c, sd));
      if (sides.length !== 1) throw new Error('a run off the cell\'s sides');
      const sd = sides[0], type = sideType[sd];
      if (type === 'open') throw new Error(`the region runs off the ${f.kind} (no side to close it)`);
      if (type === 'pole') continue;
      const k = sd === 1 || sd === 3 ? 0 : 1;
      const wa = k === 0 ? A.c[1] : A.c[0], wb = k === 0 ? B.c[1] : B.c[0];
      if (Math.abs(wb - wa) <= 1e-12 * (k === 0 ? Math.max(H, 1) : W) && A.q === B.q) continue;
      uses.push(seamUse(sd, A.q, wa, B.q, wb));
    }
    return { uses, poly };
  };
  const onSide = (c, sd) => {
    const eu = 1e-6 * W, ev = 1e-6 * Math.max(H, 1e-9);
    return sd === 0 ? Math.abs(c[1] - vb) <= ev : sd === 1 ? Math.abs(c[0] - uHi) <= eu : sd === 2 ? Math.abs(c[1] - vt) <= ev : Math.abs(c[0] - uLo) <= eu;
  };
  // the walk
  const used = new Set(), composed = [];
  const nextStart = (s) => {
    let best = -1, bd = Infinity;
    pieces.forEach((pc, i) => {
      let d = sigma > 0 ? pc.s0 - s : s - pc.s0;
      d = ((d % L) + L) % L;
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  };
  for (let i0 = 0; i0 < pieces.length; i0++) {
    if (used.has(i0)) continue;
    const uses = [], poly = [];
    let i = i0;
    for (let guard = 0; guard <= pieces.length; guard++) {
      used.add(i);
      const pc = pieces[i];
      uses.push(...pc.uses);
      poly.push(...pc.uv.slice(0, -1));
      const j = nextStart(pc.s1);
      if (j < 0) throw new Error('no piece to go on to');
      const r = run(pc.s1, pc.q1, pc.uv[pc.uv.length - 1], pieces[j].s0, pieces[j].q0, pieces[j].uv[0]);
      uses.push(...r.uses); poly.push(...r.poly);
      if (j === i0) break;
      if (used.has(j)) throw new Error('the loops cross in the parameter cell');
      i = j;
    }
    composed.push({ uses, uv: poly });
  }
  for (const cl of closedLoops) composed.push({ uses: cl.uses, uv: cl.uv });
  for (const [, sm] of seams) if (sm.uses !== 2) throw new Error('a seam walked from one side only');
  const area = (uv) => { let a = 0; for (let i = 0; i < uv.length; i++) { const p = uv[i], q = uv[(i + 1) % uv.length]; a += p[0] * q[1] - p[1] * q[0]; } return a / 2; };
  const outers = composed.filter((c) => sigma * area(c.uv) > 0), holes = composed.filter((c) => !(sigma * area(c.uv) > 0));
  if (outers.length > 1) throw new Error(`the face falls apart in its parameter cell (${outers.length} regions)`);
  let outer = outers[0];
  if (!outer) {
    // the cell less holes: its whole boundary, where every side closes
    if (sideType.includes('open')) throw new Error(`holes only, on a ${f.kind} that runs on`);
    const c0 = cornerVertex(0);
    const r = sigma > 0 ? run(0, c0, cornerUV[0], L - 1e-9 * L, c0, cornerUV[0]) : run(0, c0, cornerUV[0], 1e-9 * L, c0, cornerUV[0]);
    outer = { uses: r.uses, uv: r.poly };
    for (const [, sm] of seams) if (sm.uses !== 2) throw new Error('a seam of the whole cell walked from one side only');
  }
  f.loops = [outer.uses, ...holes.map((h) => h.uses)];
  f._outer = 0;
}

/** Splits every edge at the crossings found on it (edge, parameter): the vertices there. */
function splitAll(events, ctx) {
  const { edges } = ctx, byEdge = new Map(), out = new Set();
  for (const ev of events) (byEdge.get(ev.ei) ?? byEdge.set(ev.ei, []).get(ev.ei)).push(ev.t);
  for (const [ei, ts0] of byEdge) {
    const ts = ts0.sort((a, b) => a - b).filter((t, i, a) => i === 0 || t - a[i - 1] > 1e-12);
    let target = ei, rest = ts;
    const e = edges[ei];
    if (e.closed) {
      if (ts[0] <= 1e-9 || ts[0] >= 1 - 1e-9) {
        // a ring crossed at its own vertex: open there
        if (ctx.journal) ctx.journal.push({ ei, prev: { ...e } });
        e.closed = false;
        out.add(e.v0);
        rest = ts.filter((t) => t > 1e-9 && t < 1 - 1e-9);
      } else {
        const n0 = edges.length, q0 = splitEdge(ei, ts[0], ctx);
        out.add(q0);
        if (edges.length > n0) { target = edges.length - 1; rest = ts.slice(1).map((t) => (t - ts[0]) / (1 - ts[0])); }
        else rest = ts.slice(1).map((t) => t - ts[0]);
      }
    }
    let endT = 1;
    for (let i = rest.length - 1; i >= 0; i--) { out.add(splitEdge(target, rest[i] / endT, ctx)); endT = rest[i]; }
  }
  return out;
}

/** A loop's samples with both coordinates unwrapped along it (the periodic ones): {seq: [{x, ui, c: [u, v]}], ends}. */
function trace2(f, loop, edges, scaleLen, per) {
  const S = f.S, seq = [], ends = [];
  loop.forEach((u, ui) => {
    const e = edges[u.e], smp = samplesOf(e, scaleLen), n = smp.length;
    ends.push(seq.length);
    for (let j = 0; j + 1 < n; j++) { const i = u.rev ? n - 1 - j : j; seq.push({ x: smp[i].x, ui }); }
  });
  let prev = null;
  for (const s of seq) {
    const r = S.closest(s.x, prev);
    const c = [r.u, r.v];
    if (prev) for (const k of [0, 1]) if (per[k]) { const Pk = f.period[k]; while (c[k] - prev[k] > Pk / 2) c[k] -= Pk; while (prev[k] - c[k] > Pk / 2) c[k] += Pk; }
    s.c = c; prev = c;
  }
  return { seq, ends };
}

/**
 * The window's start on coordinate k where the face's loops cross the closing line fewest times, then with the most
 * room from their corners (from all their points where they are not crossed): an analytic surface turned there, a
 * B-spline's poles rotated to a knot there, a torus's v window moved.
 */
function placeSeam(f, k, ctx) {
  const { edges, scaleLen } = ctx, S = f.S;
  const traces = f.loops.map((l) => trace(f, l, edges, scaleLen, k));
  const wrap = f.analytic ? 720 : f.params.poles.length - (f.params.pu ?? 3);
  const lo = k === 0 ? (f.analytic ? 0 : S.dom[0]) : S.vRef - Math.PI;
  const P0 = f.period[k], h = P0 / wrap;
  const circ = (c, s0) => { const d = (((c - s0) % P0) + P0) % P0; return Math.min(d, P0 - d); };
  let best = null;
  for (let j = 0; j < wrap; j++) {
    const s0 = lo + j * h;
    let cuts = 0, room = Infinity;
    for (const tr of traces) {
      const hits = crossings(tr, s0).length;
      cuts += hits;
      if (hits) for (const e of tr.ends) room = Math.min(room, circ(tr.seq[e].c, s0));
      else for (const q of tr.seq) room = Math.min(room, circ(q.c, s0));
    }
    if (!best || cuts < best.cuts || (cuts === best.cuts && room > best.room)) best = { j, cuts, room };
  }
  const shift = best.j * h;
  if (k === 0) {
    if (f.analytic) S.rotate(shift);
    else {
      const pu = f.params.pu ?? 3, n = f.params.poles.length - pu, P2 = f.params.poles.slice(0, n);
      const rot = P2.slice(best.j).concat(P2.slice(0, best.j));
      f.params = { ...f.params, poles: rot.concat(rot.slice(0, pu)) };
      f.S = Surface.fromParams(f.params);
    }
    f.window = f.analytic ? [0, TAU] : [f.S.dom[0], f.S.dom[1]];
  } else {
    f.vWindow = [lo + shift, lo + shift + P0];
    S.vRef = lo + shift + Math.PI;
  }
}

/**
 * The 3D curve of the closing line at coordinate k = c from w0 (at pa) to w1 (at pb): the exact line (a cylinder's
 * or cone's generator) or circle (a sphere's meridian, a torus's tube circle or its circle round the axis) where both
 * ends are on it within exact, else a B-spline surface's own iso curve, else a curve fitted along it.
 */
function isoCurve(f, k, c, w0, w1, pa, pb, exact) {
  const S = f.S, p = (w) => (k === 0 ? S.eval(c, w).S : S.eval(w, c).S);
  let rec = null;
  if (f.analytic && norm(sub(p(w0), pa)) <= exact && norm(sub(p(w1), pb)) <= exact) {
    if (k === 0 && (f.kind === 'cylinder' || f.kind === 'cone')) rec = lineEdge(pa, pb);
    else if (f.kind === 'sphere' || f.kind === 'torus') {
      let centre, n;
      if (k === 0) {
        const e = add(scale(S.x, Math.cos(c)), scale(S.y, Math.sin(c)));
        centre = f.kind === 'torus' ? add(S.C, scale(e, S.R)) : S.C;
        n = scale(cross(e, S.z), w1 > w0 ? 1 : -1);
      } else {
        centre = add(S.C, scale(S.z, S.r * Math.sin(c)));
        n = scale(S.z, w1 > w0 ? 1 : -1);
      }
      const x0 = sub(pa, centre), r = norm(x0);
      if (r > exact) rec = circleEdge(centre, unit(n), unit(x0), r, Math.abs(w1 - w0));
    }
    if (rec) for (let j = 0; j <= 16; j++) if (norm(sub(at(rec, j / 16), p(w0 + (j / 16) * (w1 - w0)))) > exact) { rec = null; break; }
  }
  if (!rec && S instanceof Surface) {
    const cv = isoSpline(S, k, c, w0, w1);
    if (cv) rec = { kind: 'spline', curve: cv };
  }
  if (!rec) {
    const m = 24, ts = Array.from({ length: m + 1 }, (_, j) => j / m);
    const pts = ts.map((t, j) => (j === 0 ? pa : j === m ? pb : p(w0 + t * (w1 - w0))));
    rec = { kind: 'spline', curve: cubic(fitCurve(pts, { ts, tol: exact })) };
  }
  return rec;
}

/**
 * A whole sphere or torus (a patch with no boundary): its natural bounds as seams, as OCCT's BRepBuilderAPI_MakeFace
 * gives them and our writer turns back into the originals' VERTEX_LOOP. A torus: the tube circle at u = 0 and the
 * circle round the axis at v = 0, both closed at one vertex, the loop round the parameter square; a sphere: the
 * meridian at u = 0 from pole to pole, there and back. Exact circles where they lie on the surface within 1e-9 x
 * diagonal (else the curve along the line); the loop runs the face's way.
 */
function naturalBounds(f, points, edges, scaleLen) {
  const S = f.S, EXACT = 1e-9 * scaleLen;
  const ev = (u, v) => S.eval(u, v).S;
  // the iso line at coordinate c (of axis k) from w0 to w1, as a pcurve
  const iso = (k, c, w0, w1) => ({ p: 1, knots: [0, 0, 1, 1], poles: k === 0 ? [[c, w0], [c, w1]] : [[w0, c], [w1, c]] });
  // the 3D curve of an iso line: an exact circle (centre c, from its start, round n) where it fits, else fitted
  const isoEdge = (k, c0, w0, w1, centre, closed) => {
    const p = (w) => (k === 0 ? ev(c0, w) : ev(w, c0));
    const x0 = sub(p(w0), centre), r = norm(x0);
    let rec = null;
    if (r > EXACT) {
      const n = unit(cross(x0, sub(p(w0 + (w1 - w0) / 4), centre)));
      rec = circleEdge(centre, n, unit(x0), r, Math.abs(w1 - w0));
      for (let j = 0; j <= 16; j++) if (norm(sub(at(rec, j / 16), p(w0 + (j / 16) * (w1 - w0)))) > EXACT) { rec = null; break; }
    }
    if (!rec) {
      const m = 32, ts = Array.from({ length: m + 1 }, (_, j) => j / m);
      rec = { kind: 'spline', curve: cubic(fitCurve(ts.map((t) => p(w0 + t * (w1 - w0))), { ts, tol: EXACT })) };
    }
    return { ...rec, closed };
  };
  const seam = (rec, v0, v1, pcurves) => {
    edges.push({ ...rec, v0, v1, closed: false, seamOf: f, seam: { pcurves }, a: f.label, b: f.label, bound: false });
    return edges.length - 1;
  };
  let loop, swap = [];
  if (f.kind === 'torus') {
    const q = points.length;
    points.push(ev(0, 0));
    // eu: u = 0, v rising (forward at u = 2 pi, back at u = 0); ev: v = 0, u rising (forward at v = 0, back at 2 pi)
    const eu = seam(isoEdge(0, 0, 0, TAU, add(S.C, scale(S.x, S.R)), true), q, q, [iso(0, TAU, 0, TAU), iso(0, 0, 0, TAU)]);
    const P = ev(0, 0), centre = add(S.C, scale(S.z, dot(sub(P, S.C), S.z)));
    const evE = seam(isoEdge(1, 0, 0, TAU, centre, true), q, q, [iso(1, 0, 0, TAU), iso(1, TAU, 0, TAU)]);
    loop = [{ e: evE, rev: false }, { e: eu, rev: false }, { e: evE, rev: true }, { e: eu, rev: true }];
    swap = [eu, evE];
  } else {
    const qs = points.length, qn = qs + 1;
    points.push(ev(0, -Math.PI / 2), ev(0, Math.PI / 2));
    const em = seam(isoEdge(0, 0, -Math.PI / 2, Math.PI / 2, S.C, false), qs, qn, [iso(0, TAU, -Math.PI / 2, Math.PI / 2), iso(0, 0, -Math.PI / 2, Math.PI / 2)]);
    loop = [{ e: em, rev: false }, { e: em, rev: true }];
    swap = [em];
  }
  if (!f.sense) {
    // the other way round: the forward use runs where the back one did
    loop = loop.reverse().map((u) => ({ e: u.e, rev: !u.rev }));
    for (const e of swap) edges[e].seam.pcurves.reverse();
  }
  f.loops = [loop];
  f.natural = true;
  f._outer = 0;
}

/** The mean of a face's triangles' other coordinate (v for a u seam), for the pole on the face's side. */
function meanOther(f) {
  return f.meanV;
}

// ── B-spline faces past their edges ─────────────────────────────────────────────────────────────────────────────

/**
 * A freeform fit covers its group's triangles, and its neighbours can meet it past them: an edge's points then project
 * onto a side of the surface's domain (one that does not close round), off the surface, and its pcurve hugs the side.
 * CAD extends the surface: each such side's last span continued as the same polynomial (the surface unchanged inside
 * its old domain), by the parameter step that carries the boundary to the edge's points (their offset along the
 * side's derivative over its length squared, Newton's step), again while any still projects onto a side; at most four
 * rounds and the domain's own width per side.
 */
function extendToEdges(f, edges, scaleLen, info) {
  const EXACT = 1e-9 * scaleLen;
  const used = new Set();
  for (const l of f.loops) for (const u of l) used.add(u.e);
  const width0 = [f.S.dom[1] - f.S.dom[0], f.S.dom[3] - f.S.dom[2]];
  const grown = [0, 0, 0, 0];
  for (let round = 0; round < 4; round++) {
    const S = f.S, [u0, u1, v0, v1] = S.dom, [cu, cv] = S.closed();
    const need = [0, 0, 0, 0];   // u low, u high, v low, v high: parameter step
    for (const ei of used) for (const { x } of samplesOf(edges[ei], scaleLen)) {
      const r = nearestOn(S, x);
      const off = sub(x, r.S);
      if (norm(off) <= EXACT) continue;
      const d = S.eval(r.u, r.v, 1);
      const su = dot(off, d.Su) / Math.max(dot(d.Su, d.Su), 1e-300), sv = dot(off, d.Sv) / Math.max(dot(d.Sv, d.Sv), 1e-300);
      const eu = 1e-9 * (u1 - u0), evv = 1e-9 * (v1 - v0);
      if (!cu && r.u <= u0 + eu && su < 0) need[0] = Math.max(need[0], -su);
      if (!cu && r.u >= u1 - eu && su > 0) need[1] = Math.max(need[1], su);
      if (!cv && r.v <= v0 + evv && sv < 0) need[2] = Math.max(need[2], -sv);
      if (!cv && r.v >= v1 - evv && sv > 0) need[3] = Math.max(need[3], sv);
    }
    let params = f.params, any = false;
    for (let side = 0; side < 4; side++) {
      const k = side >> 1, w = width0[k];
      const step = Math.min(need[side], w - grown[side]);
      if (!(step > 1e-9 * w)) continue;
      params = extendSide(params, k, side & 1, step);
      grown[side] += step;
      any = true;
    }
    if (!any) break;
    f.params = params;
    f.S = Surface.fromParams(params);
    bump(info, 'bspline_extended');
  }
  if (grown.some((g) => g > 0)) f.period = [f.S.closed()[0] ? f.S.dom[1] - f.S.dom[0] : f.period[0], f.period[1]];
}

/** params' surface with one side of its domain (k: 0 u, 1 v; hi: the high end) continued by step (extendEnd). */
function extendSide(params, k, hi, step) {
  const { poles, tu, tv } = params, pu = params.pu ?? 3, pv = params.pv ?? 3;
  const nu = poles.length, nv = poles[0].length;
  // rows along k as flat points: u rows are the poles' first index
  const rows = k === 0 ? poles.map((row) => row.flat()) : Array.from({ length: nv }, (_, j) => poles.flatMap((row) => row[j]));
  const knots = k === 0 ? tu : tv, p = k === 0 ? pu : pv;
  let out;
  if (hi) out = extendEnd([...knots], rows, p, step);
  else {
    // the low end: the reflected curve's high end
    const r = extendEnd(knots.map((x) => -x).reverse(), rows.slice().reverse(), p, step);
    out = { knots: r.knots.map((x) => -x).reverse(), poles: r.poles.reverse() };
  }
  const unflat = (q) => Array.from({ length: q.length / 3 }, (_, i) => [q[3 * i], q[3 * i + 1], q[3 * i + 2]]);
  let newPoles;
  if (k === 0) newPoles = out.poles.map(unflat);
  else {
    const cols = out.poles.map(unflat);          // nv' columns of nu points
    newPoles = Array.from({ length: nu }, (_, i) => cols.map((c) => c[i]));
  }
  return { ...params, poles: newPoles, tu: k === 0 ? out.knots : [...tu], tv: k === 1 ? out.knots : [...tv] };
}

/**
 * A clamped B-spline (knots, poles of any dimension, degree p) continued past its high end by step: its last knot
 * span made a Bezier piece (the knot before it inserted to multiplicity p), that piece's polynomial taken on to the
 * new end (de Casteljau at s > 1: the left polygon), the end knots moved there. Unchanged on the old domain.
 */
export function extendEnd(knots, poles, p, step) {
  const b = knots[knots.length - 1];
  let a = b;
  for (let i = knots.length - 1; i >= 0; i--) if (knots[i] < b) { a = knots[i]; break; }
  if (!(a < b)) return { knots, poles };
  poles = poles.map((q) => [...q]);
  let mult = knots.filter((x) => x === a).length;
  while (mult < p) {
    let k = 0;
    while (k + 1 < knots.length && knots[k + 1] <= a) k++;
    const Q = [];
    for (let i = 0; i <= poles.length; i++) {
      if (i <= k - p) Q.push(poles[i]);
      else if (i > k) Q.push(poles[i - 1]);
      else {
        const den = knots[i + p] - knots[i], al = den > 0 ? (a - knots[i]) / den : 0;
        Q.push(poles[i - 1].map((v, j) => (1 - al) * v + al * poles[i][j]));
      }
    }
    knots.splice(k + 1, 0, a);
    poles = Q;
    mult++;
  }
  const n = poles.length, B = poles.slice(n - p - 1), sc = (b + step - a) / (b - a);
  // de Casteljau at sc: the first point of each level is the extended piece's polygon
  const lvl = B.map((q) => [...q]), ext = [lvl[0].slice()];
  for (let r = 1; r <= p; r++) {
    for (let i = 0; i + r <= p; i++) lvl[i] = lvl[i].map((v, j) => (1 - sc) * v + sc * lvl[i + 1][j]);
    ext.push(lvl[0].slice());
  }
  const outPoles = [...poles.slice(0, n - p - 1), ...ext];
  const outKnots = [...knots.slice(0, knots.length - (p + 1)), ...Array(p + 1).fill(b + step)];
  return { knots: outKnots, poles: outPoles };
}

// ── tidy: one face per surface ──────────────────────────────────────────────────────────────────────────────────

/**
 * Whether two faces lie on one surface, as OCCT's ShapeUpgrade_UnifySameDomain asks it with the knitter's tidy
 * tolerances: parallel within ang (radians), places and radii within lin, the same side out. B-splines never.
 */
function sameDomain(fa, fb, lin, ang) {
  if (fa.kind !== fb.kind || fa.kind === 'bspline' || !fa.S || !fb.S) return false;
  const A = fa.S, B = fb.S;
  const par = norm(cross(A.z, B.z)) <= ang;
  if (!par) return false;
  const along = dot(A.z, B.z) > 0;
  const offAxis = (p) => { const w = sub(p, A.C); return norm(sub(w, scale(A.z, dot(w, A.z)))); };
  switch (fa.kind) {
    case 'plane': {
      if (Math.abs(dot(sub(B.C, A.C), A.z)) > lin) return false;
      return (along === (fa.sense === fb.sense));
    }
    case 'cylinder':
      return offAxis(B.C) <= lin && Math.abs(A.R - B.R) <= lin && fa.sense === fb.sense;
    case 'sphere':
      return norm(sub(A.C, B.C)) <= lin && Math.abs(A.R - B.R) <= lin && fa.sense === fb.sense;
    case 'torus':
      return norm(sub(A.C, B.C)) <= lin && Math.abs(A.R - B.R) <= lin && Math.abs(A.r - B.r) <= lin && fa.sense === fb.sense;
    case 'cone': {
      if (!(Math.abs(A.tanA) > 0 && Math.abs(B.tanA) > 0)) return false;
      const apex = (S) => sub(S.C, scale(S.z, S.R / S.tanA)), open = (S) => scale(S.z, Math.sign(S.tanA));
      return norm(sub(apex(A), apex(B))) <= lin && dot(open(A), open(B)) > 0 && Math.abs(Math.abs(Math.atan(A.tanA)) - Math.abs(Math.atan(B.tanA))) <= ang
        && fa.sense === fb.sense;
    }
    default: return false;
  }
}

/**
 * The record with adjacent faces on one surface merged into one face (its loops the faces' loops less the edges
 * between them) and then each vertex left between two edges on one line or circle and the same faces removed, the
 * edges joined; assembled again from the build's own inputs (shape._pre). Null when nothing merges or joins.
 * lin, ang: build.js tidy's ShapeUpgrade_UnifySameDomain tolerances.
 */
export function unify(shape, mesh, { lin, ang }) {
  const pre = shape._pre;
  if (!pre) return null;
  const points = pre.points.slice();
  const edges = pre.edges.map((e) => ({ ...e }));
  const faces0 = pre.faces;
  const usesOf = edges.map(() => []);
  faces0.forEach((f, fi) => { for (const l of f.loops) for (const u of l) usesOf[u.e].push(fi); });
  // faces in one surface: union over the edges between them
  const root = faces0.map((_, i) => i);
  const find = (i) => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; };
  let merged = 0;
  edges.forEach((e, ei) => {
    const fs = [...new Set(usesOf[ei])];
    if (fs.length !== 2) return;
    const [a, b] = fs;
    if (find(a) === find(b) || !sameDomain(faces0[a], faces0[b], lin, ang)) return;
    root[find(b)] = find(a);
    merged++;
  });
  const groups = new Map();
  faces0.forEach((_, i) => { const r = find(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(i); });
  let faces = [];
  for (const [, idx] of groups) {
    if (idx.length === 1) { const f = faces0[idx[0]]; faces.push({ ...f, loops: f.loops.map((l) => l.map((u) => ({ ...u }))) }); continue; }
    const set = new Set(idx);
    const uses = [];
    for (const fi of idx) for (const l of faces0[fi].loops) for (const u of l) {
      const inner = usesOf[u.e].filter((g) => set.has(g));
      if (new Set(inner).size >= 2) continue;          // between two of the merged faces: gone
      uses.push({ ...u });
    }
    const loops = chainLoops(uses, edges);
    if (!loops) {                                       // not loops: the faces stay apart
      for (const fi of idx) { const f = faces0[fi]; faces.push({ ...f, loops: f.loops.map((l) => l.map((u) => ({ ...u }))) }); }
      merged -= idx.length - 1;
      continue;
    }
    const keep = faces0[idx.reduce((m, i) => (faces0[i].tris.length > faces0[m].tris.length ? i : m), idx[0])];
    let wV = 0, w = 0;
    for (const fi of idx) { wV += faces0[fi].meanV * faces0[fi].tris.length; w += faces0[fi].tris.length; }
    faces.push({ ...keep, loops, tris: idx.flatMap((fi) => faces0[fi].tris), meanV: w ? wV / w : keep.meanV, labels: idx.flatMap((fi) => faces0[fi].labels ?? [faces0[fi].label]) });
  }
  const joined = joinEdges(points, edges, faces, lin, ang);
  if (!merged && !joined) return null;
  const info = {};
  const rec = assemble(mesh, { points, edges, faces, info, scaleLen: pre.scaleLen });
  rec._unified = { faces: merged, edges: joined };
  return rec;
}

/**
 * Adjacent faces on one surface (sameDomain within lin, ang) merged in place, as unify merges them: the faces' loops
 * less the edges between them, chained again; the merged face keeps the largest one's surface and stands for every
 * group (labels). Facet faces and whole closed surfaces stay as they are. Returns how many merges were made.
 */
function mergeSameDomain(points, edges, faces, lin, ang, scaleLen) {
  const usesOf = edges.map(() => []);
  faces.forEach((f, fi) => { for (const l of f.loops) for (const u of l) usesOf[u.e].push(fi); });
  const root = faces.map((_, i) => i);
  const find = (i) => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; };
  let merged = 0;
  edges.forEach((e, ei) => {
    const fs = [...new Set(usesOf[ei])];
    if (fs.length !== 2) return;
    const [a, b] = fs;
    if (faces[a].facet || faces[b].facet || faces[a].natural || faces[b].natural) return;
    if (find(a) === find(b) || !sameDomain(faces[a], faces[b], lin, ang)) return;
    root[find(b)] = find(a);
    merged++;
  });
  if (!merged) return 0;
  const groups = new Map();
  faces.forEach((_, i) => { const r = find(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(i); });
  const keepOf = (idx) => faces[idx.reduce((m, i) => (faces[i].tris.length > faces[m].tris.length ? i : m), idx[0])];
  const out = [];
  for (const [, idx] of groups) {
    if (idx.length === 1) { out.push(faces[idx[0]]); continue; }
    const set = new Set(idx), uses = [];
    for (const fi of idx) for (const l of faces[fi].loops) for (const u of l) {
      if (new Set(usesOf[u.e].filter((g) => set.has(g))).size >= 2) continue;    // between two of them: gone
      uses.push({ ...u });
    }
    const loops = chainLoops(uses, edges);
    // no edge left: the groups close up into a whole sphere or torus (its natural bounds); any other surface can't
    const whole = loops && !loops.length;
    if (!loops || (whole && !(keepOf(idx).kind === 'sphere' || keepOf(idx).kind === 'torus'))) { for (const fi of idx) out.push(faces[fi]); merged -= idx.length - 1; continue; }
    const keep = keepOf(idx);
    let wV = 0, w = 0;
    for (const fi of idx) { wV += faces[fi].meanV * faces[fi].tris.length; w += faces[fi].tris.length; }
    const g = { ...keep, loops, tris: idx.flatMap((fi) => faces[fi].tris), meanV: w ? wV / w : keep.meanV, labels: idx.map((fi) => faces[fi].label) };
    if (whole) naturalBounds(g, points, edges, scaleLen);
    out.push(g);
  }
  faces.splice(0, faces.length, ...out);
  return merged;
}

/** Uses chained into loops (each use's end the next one's start); null when they don't close. */
function chainLoops(uses, edges) {
  const start = (u) => (u.rev ? edges[u.e].v1 : edges[u.e].v0), end = (u) => (u.rev ? edges[u.e].v0 : edges[u.e].v1);
  const todo = uses.slice(), loops = [];
  while (todo.length) {
    const first = todo.shift(), loop = [first];
    let cur = end(first);
    while (cur !== start(first)) {
      const k = todo.findIndex((u) => start(u) === cur);
      if (k < 0) return null;
      const u = todo.splice(k, 1)[0];
      loop.push(u);
      cur = end(u);
    }
    loops.push(loop);
  }
  return loops;
}

/**
 * Joins the two edges at each vertex that only they meet, where both are on one line or one circle and on the same
 * faces (no seam, no slit): the loops take the joined edge in their place. Returns how many vertices went.
 */
function joinEdges(points, edges, faces, lin, ang) {
  let joined = 0;
  for (let pass = 0; pass < 2; pass++) {
    const at = points.map(() => []);
    const live = new Set();
    faces.forEach((f) => { for (const l of f.loops) for (const u of l) live.add(u.e); });
    for (const ei of live) { const e = edges[ei]; at[e.v0].push(ei); if (e.v1 !== e.v0) at[e.v1].push(ei); }
    const facesOf = new Map();
    faces.forEach((f, fi) => { for (const l of f.loops) for (const u of l) { if (!facesOf.has(u.e)) facesOf.set(u.e, []); facesOf.get(u.e).push(fi); } });
    const gone = new Set();
    let any = false;
    for (let v = 0; v < points.length; v++) {
      if (at[v].length !== 2) continue;
      const [i, j] = at[v];
      if (gone.has(i) || gone.has(j) || i === j) continue;
      const ei = edges[i], ej = edges[j];
      if (ei.closed || ej.closed || ei.kind !== ej.kind || ei.kind === 'spline') continue;
      const fi = facesOf.get(i), fj = facesOf.get(j);
      if (fi.length !== 2 || fj.length !== 2 || new Set(fi).size !== 2 || [...fi].sort().join() !== [...fj].sort().join()) continue;
      const a = ei.v0 === v ? ei.v1 : ei.v0, b = ej.v0 === v ? ej.v1 : ej.v0;
      let rec;
      if (ei.kind === 'line') {
        if (a === b) continue;
        const da = unit(sub(points[v], points[a])), db = unit(sub(points[b], points[v]));
        if (norm(cross(da, db)) > ang || dot(da, db) <= 0) continue;
        rec = lineEdge(points[a], points[b]);
      } else if (ei.kind === 'ellipse') {
        // each piece run a -> v -> b (one run backwards: n turned over, its angles negated)
        const fwd = (E, along) => (along ? E : { ...E, n: scale(E.n, -1), y: scale(E.y, -1), t0: -(E.t0 + E.span) });
        const Ei = fwd(ei.ellipse, ei.v1 === v), Ej = fwd(ej.ellipse, ej.v0 === v);
        if (norm(sub(Ei.c, Ej.c)) > lin || Math.abs(Ei.a - Ej.a) > lin || Math.abs(Ei.b - Ej.b) > lin) continue;
        if (dot(Ei.n, Ej.n) <= 0 || norm(cross(Ei.n, Ej.n)) > ang || dot(Ei.x, Ej.x) <= 0 || norm(cross(Ei.x, Ej.x)) > ang) continue;
        const gapW = (((Ej.t0 - (Ei.t0 + Ei.span)) % TAU) + TAU) % TAU;
        if (Math.min(gapW, TAU - gapW) > ang) continue;
        const span = Ei.span + Ej.span;
        if (span > TAU + 1e-9) continue;
        rec = ellipseEdge(Ei.c, Ei.n, Ei.x, Ei.a, Ei.b, Ei.t0, a === b ? TAU : span);
      } else {
        const ci = ei.circle, cj = ej.circle;
        if (norm(sub(ci.c, cj.c)) > lin || Math.abs(ci.r - cj.r) > lin || norm(cross(ci.n, cj.n)) > ang) continue;
        // a -> v -> b turning round n
        const ni = ei.v1 === v ? ci.n : scale(ci.n, -1), nj = ej.v0 === v ? cj.n : scale(cj.n, -1);
        if (dot(ni, nj) <= 0) continue;
        const span = ci.span + cj.span;
        if (span > TAU + 1e-9) continue;
        rec = circleEdge(ci.c, ni, unit(sub(points[a], ci.c)), ci.r, a === b ? TAU : span);
      }
      const k = edges.length;
      edges.push({ ...ei, ...rec, v0: a, v1: b, closed: a === b });
      // every loop: the pair (in either order) becomes the joined edge, forward when it runs a -> b
      for (const f of faces) for (const l of f.loops) {
        const pos = l.findIndex((u) => u.e === i || u.e === j);
        if (pos < 0) continue;
        const n = l.length;
        let s = pos;
        if (pos === 0 && (l[n - 1].e === i || l[n - 1].e === j)) s = n - 1;
        const u0 = l[s], u1 = l[(s + 1) % n];
        if (!((u1.e === i || u1.e === j) && u1.e !== u0.e)) continue;
        const from = u0.rev ? edges[u0.e].v1 : edges[u0.e].v0;
        const use = { e: k, rev: from !== a };
        if (s === n - 1) { l.splice(n - 1, 1); l.splice(0, 1, use); } else l.splice(s, 2, use);
      }
      gone.add(i); gone.add(j);
      joined++; any = true;
    }
    if (!any) break;
  }
  return joined;
}
