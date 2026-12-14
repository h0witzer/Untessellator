/**
 * knit/geometry.js — the knitter's surface math, no OCCT: distances to the fitted surfaces, the
 * nearest point on several surfaces at once, chain unfolding, and the cubic B-spline through a chain.
 *
 * A port of ml/solid_rebuild.py (dist_normal, project_onto, seam_away, unfold_chain), which is where
 * every rule here was measured. Surfaces are gaussMap's param format: plane {origin, normal},
 * cylinder {axisPoint, axis, radius}, cone {apex, axis, halfAngle}, sphere {center, radius},
 * torus {center, axis, majorRadius, minorRadius}.
 */

import { surfaceOf } from '../nurbs.js';

export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export function unit(a) {
  const n = norm(a);
  return n > 0 ? [a[0] / n, a[1] / n, a[2] / n] : [a[0], a[1], a[2]];
}

/**
 * Signed distance and unit gradient of point x to a surface. A cone is the half its face is on (params.side), else
 * a double cone. A bspline's
 * (js/freeformFit.js params) is the distance along its natural normal at the closest point.
 */
export function distNormal(kind, p, x) {
  if (kind === 'bspline') return surfaceOf(p).signedDistance(x);
  if (kind === 'plane') {
    const n = unit(p.normal);
    return [dot(sub(x, p.origin), n), n];
  }
  if (kind === 'sphere') {
    const v = sub(x, p.center);
    const r = norm(v);
    return [r - p.radius, scale(v, 1 / Math.max(r, 1e-300))];
  }
  const a = unit(p.axis);
  const o = kind === 'cylinder' ? p.axisPoint : kind === 'cone' ? p.apex : p.center;
  const v = sub(x, o);
  const z = dot(v, a);
  const rad = sub(v, scale(a, z));
  const rho = norm(rad);
  const u = scale(rad, 1 / Math.max(rho, 1e-300));
  if (kind === 'cylinder') return [rho - p.radius, u];
  if (kind === 'cone') {
    // the half the face is on (params.side, own/build.js coneSides), else the nearer: behind the apex on its own
    // half, a point's nearest is the apex
    const ca = Math.cos(p.halfAngle), sa = Math.sin(p.halfAngle);
    const s = p.side ?? (z >= 0 ? 1 : -1);
    if (rho * sa + s * z * ca < 0) { const l = norm(v); return [l, scale(v, 1 / Math.max(l, 1e-300))]; }
    return [rho * ca - s * z * sa, sub(scale(u, ca), scale(a, s * sa))];
  }
  const w = sub(v, scale(u, p.majorRadius));
  const wl = norm(w);
  return [wl - p.minorRadius, scale(w, 1 / Math.max(wl, 1e-300))];
}

/** Solve the small dense system A x = b (Gaussian elimination, partial pivoting). */
function solveSmall(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c];
    if (d === 0) continue;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => (row[i] ? row[n] / row[i] : 0));
}

/**
 * Nearest point to x lying on every surface in `surfs` ([kind, params] pairs): Gauss-Newton with
 * min-norm steps. Tangent surfaces make the normals nearly parallel; the damped step then moves x onto
 * the shared tangency instead of blowing up.
 */
const PROJECT_OFF = 1e-4;

export function projectOnto(surfs, x0, scaleLen, iters = 30) {
  let x = [x0[0], x0[1], x0[2]];
  const m = surfs.length;
  const off = (q) => Math.max(...surfs.map(([k, p]) => Math.abs(distNormal(k, p, q)[0])));
  let best = x, bestOff = Infinity;
  for (let it = 0; it < iters; it++) {
    const dn = surfs.map(([k, p]) => distNormal(k, p, x));
    const r = Math.max(...dn.map(([d]) => Math.abs(d)));
    if (r < bestOff) { best = x; bestOff = r; }
    if (r < 1e-12 * scaleLen) break;
    const J = dn.map(([, n]) => n);
    const JJt = J.map((ri, i) => J.map((rj, j) => dot(ri, rj) + (i === j ? 1e-10 : 0)));
    const y = solveSmall(JJt, dn.map(([d]) => d));
    const step = [0, 0, 0];
    for (let i = 0; i < m; i++) for (let k = 0; k < 3; k++) step[k] += J[i][k] * y[i];
    x = sub(x, step);
    if (norm(step) < 1e-13 * scaleLen) break;
  }
  // Run off: where the fits share no point near x0 (two tori and a cone that miss each other by a little) Gauss-Newton
  // follows the near-singular direction out of the part (00046240_0's corners went 2.5e5 mm out of a 79 mm part, their
  // edges hundreds of km long, and OCCT's repair ran for hours on them). Where the last iterate is off its surfaces by
  // more than PROJECT_OFF x diagonal, the one that was nearest them is the answer. Not below that: taking the nearest
  // iterate wherever it was not the last made 5 Onshape parts hybrid that had been analytic (00003485_000, 00003838_001).
  if (off(x) > PROJECT_OFF * scaleLen && bestOff < off(x)) return best;
  return x;
}

/**
 * An X direction perpendicular to `axis` pointing AWAY from the patch, so the periodic seam (u = 0)
 * sits on the far side of the surface from the face.
 */
export function seamAway(axis, meanDir) {
  const a = unit(axis);
  let m = sub(meanDir, scale(a, dot(meanDir, a)));
  if (norm(m) < 1e-9) {
    const ref = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    m = sub(ref, scale(a, dot(ref, a)));
  }
  return scale(unit(m), -1);
}

/**
 * Chain points that double back are dropped before an edge is interpolated through them: when an
 * automatic segment's boundary runs off the true edge, its vertices project onto the two surfaces'
 * intersection out of order and the spline folds (BRepCheck's SelfIntersectingWire). Interior points
 * where the polyline turns by more than `maxTurn` degrees go, worst first; an open chain's ends are
 * corners and stay, and so does a closed chain's first point (the corner its edge starts and ends at).
 */
export const UNFOLD_MAX_TURN = 135;

export function unfoldChain(pts, closed, info, maxTurn = UNFOLD_MAX_TURN) {
  pts = pts.slice();
  let removed = 0;
  while (pts.length > (closed ? 3 : 2)) {
    const n = pts.length;
    let worst = maxTurn, wi = -1;
    for (let i = 1; i < (closed ? n : n - 1); i++) {
      const u = sub(pts[i], pts[i - 1]), v = sub(pts[(i + 1) % n], pts[i]);
      const nu = norm(u), nv = norm(v);
      if (nu === 0 || nv === 0) continue;
      const t = (Math.acos(Math.max(-1, Math.min(1, dot(u, v) / (nu * nv)))) * 180) / Math.PI;
      if (t > worst) { worst = t; wi = i; }
    }
    if (wi < 0) break;
    pts.splice(wi, 1);
    removed++;
  }
  if (removed) {
    info.unfold_points_removed = (info.unfold_points_removed ?? 0) + removed;
    info.unfolded_chains = (info.unfolded_chains ?? 0) + 1;
  }
  return pts;
}

/**
 * Derivative at `at` of the Lagrange polynomial through (ts[i], Q[i]): OCCT's BuildTangents /
 * BuildPeriodicTangent end tangents (PLib::EvalLagrange).
 */
function lagrangeDerivative(ts, Q, at) {
  const out = [0, 0, 0];
  const n = ts.length;
  for (let j = 0; j < n; j++) {
    let denom = 1;
    for (let m = 0; m < n; m++) if (m !== j) denom *= ts[j] - ts[m];
    let s = 0;
    for (let k = 0; k < n; k++) {
      if (k === j) continue;
      let prod = 1;
      for (let m = 0; m < n; m++) if (m !== j && m !== k) prod *= at - ts[m];
      s += prod;
    }
    for (let c = 0; c < 3; c++) out[c] += (Q[j][c] * s) / denom;
  }
  return out;
}

/**
 * The B-spline through `pts` in order, exactly as GeomAPI_Interpolate builds it (whose point-array
 * argument has no binding in opencascade.js). The scheme matters: averaged knots instead turned a valid
 * torus face of 00032949_19 invalid in the Python knitter too. Measured against OCCT 7.9's own curves to
 * 1e-15 on random chains:
 *   open, 4+ points   cubic, knots at the chord-length parameters (end multiplicity 4), through every
 *                     point, end tangents = derivative of the cubic Lagrange polynomial through the first
 *                     / last 4 points
 *   open, 3 / 2       the quadratic / line through them
 *   closed, 3+        periodic in OCCT (C1 at the seam, tangent from the first 4 points, 3 when only 3);
 *                     here the same curve as a clamped one over the closing parameter range: through the
 *                     points, back to the first, with that tangent at both ends
 * Returns {poles, knots, mults, degree, t}; the parameter runs from 0 to the chain's length, t[i] at point i (and
 * the closing point last). Options, for a pcurve through the same parameters as its 3D curve (build.js addPcurves):
 * t the parameters to take instead of chord lengths, closeWith the closing point instead of the first (a periodic
 * parameter one period on).
 */
export function interpolateChain(pts, closed, { t: given = null, closeWith = null } = {}) {
  const n = pts.length;
  const chord = (Q) => {
    if (given) return given;
    const t = [0];
    for (let i = 1; i < Q.length; i++) t.push(t[i - 1] + norm(sub(Q[i], Q[i - 1])));
    return t;
  };
  if (!closed && n === 2) return { poles: [pts[0], pts[1]], knots: given ? [given[0], given[1]] : [0, norm(sub(pts[1], pts[0]))], mults: [2, 2], degree: 1 };
  if (!closed && n === 3) {
    const t = chord(pts);
    const U = [t[0], t[0], t[0], t[2], t[2], t[2]];
    const A = t.map((u) => basisFuns(findSpan(2, 2, u, U), u, 2, U));    // a quadratic Bezier: 3 x 3
    const sol = [0, 1, 2].map((c) => solveSmall(A.map((r) => [...r]), pts.map((q) => q[c])));
    return { poles: [0, 1, 2].map((i) => [sol[0][i], sol[1][i], sol[2][i]]), knots: [t[0], t[2]], mults: [3, 3], degree: 2, t };
  }
  const Q = closed ? [...pts, closeWith ?? pts[0]] : pts;
  const t = chord(Q);
  const m = Q.length;
  const k0 = Math.min(4, n);
  const T0 = lagrangeDerivative(t.slice(0, k0), pts.slice(0, k0), t[0]);
  const T1 = closed ? T0 : lagrangeDerivative(t.slice(m - 4), Q.slice(m - 4), t[m - 1]);
  // clamped cubic, knots at the parameters: m + 2 poles
  const U = [t[0], t[0], t[0], t[0], ...t.slice(1, m - 1), t[m - 1], t[m - 1], t[m - 1], t[m - 1]];
  const np = m + 2;
  const rows = [], rhs = [];
  const row = (u, order) => {
    const span = findSpan(np - 1, 3, u, U);
    const ders = dersBasisFuns(span, u, 3, order, U)[order];
    const r = new Float64Array(np);
    for (let j = 0; j <= 3; j++) r[span - 3 + j] = ders[j];
    return r;
  };
  rows.push(row(t[0], 0)); rhs.push(Q[0]);
  rows.push(row(t[0], 1)); rhs.push(T0);
  for (let k = 1; k < m - 1; k++) { rows.push(row(t[k], 0)); rhs.push(Q[k]); }
  rows.push(row(t[m - 1], 1)); rhs.push(T1);
  rows.push(row(t[m - 1], 0)); rhs.push(Q[m - 1]);
  const P = solveBanded(rows, rhs, 3);
  P[0] = [...Q[0]];
  P[np - 1] = [...Q[m - 1]];
  const knots = [t[0], ...t.slice(1, m - 1), t[m - 1]];
  const mults = [4, ...t.slice(1, m - 1).map(() => 1), 4];
  return { poles: P, knots, mults, degree: 3, t };
}

/** Banded A x = b (rows of length n, nonzeros within `bw` of the diagonal); partial pivoting in the band. */
function solveBanded(rows, rhs, bw) {
  const n = rows.length;
  const A = rows.map((r) => Float64Array.from(r));
  const B = rhs.map((v) => [v[0], v[1], v[2]]);
  for (let c = 0; c < n; c++) {
    const hi = Math.min(n, c + 2 * bw + 2);
    let piv = c;
    for (let r = c + 1; r < hi; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
    if (piv !== c) { [A[c], A[piv]] = [A[piv], A[c]]; [B[c], B[piv]] = [B[piv], B[c]]; }
    const d = A[c][c];
    if (!d) continue;
    for (let r = c + 1; r < hi; r++) {
      const f = A[r][c] / d;
      if (!f) continue;
      for (let k = c; k < Math.min(n, c + 3 * bw + 3); k++) A[r][k] -= f * A[c][k];
      for (let k = 0; k < 3; k++) B[r][k] -= f * B[c][k];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    for (let k = r + 1; k < Math.min(n, r + 3 * bw + 3); k++) {
      if (A[r][k]) for (let m = 0; m < 3; m++) B[r][m] -= A[r][k] * B[k][m];
    }
    for (let m = 0; m < 3; m++) B[r][m] /= A[r][r];
  }
  return B;
}

/** Basis functions and their derivatives up to `nd` at u (Piegl & Tiller A2.3). */
function dersBasisFuns(i, u, p, nd, U) {
  const ndu = Array.from({ length: p + 1 }, () => new Float64Array(p + 1));
  const left = new Float64Array(p + 1), right = new Float64Array(p + 1);
  ndu[0][0] = 1;
  for (let j = 1; j <= p; j++) {
    left[j] = u - U[i + 1 - j];
    right[j] = U[i + j] - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      ndu[j][r] = right[r + 1] + left[j - r];
      const tmp = ndu[r][j - 1] / ndu[j][r];
      ndu[r][j] = saved + right[r + 1] * tmp;
      saved = left[j - r] * tmp;
    }
    ndu[j][j] = saved;
  }
  const ders = Array.from({ length: nd + 1 }, () => new Float64Array(p + 1));
  for (let j = 0; j <= p; j++) ders[0][j] = ndu[j][p];
  const a = [new Float64Array(p + 1), new Float64Array(p + 1)];
  for (let r = 0; r <= p; r++) {
    let s1 = 0, s2 = 1;
    a[0][0] = 1;
    for (let k = 1; k <= nd; k++) {
      let d = 0;
      const rk = r - k, pk = p - k;
      if (r >= k) { a[s2][0] = a[s1][0] / ndu[pk + 1][rk]; d = a[s2][0] * ndu[rk][pk]; }
      const j1 = rk >= -1 ? 1 : -rk;
      const j2 = r - 1 <= pk ? k - 1 : p - r;
      for (let j = j1; j <= j2; j++) { a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j]; d += a[s2][j] * ndu[rk + j][pk]; }
      if (r <= pk) { a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r]; d += a[s2][k] * ndu[r][pk]; }
      ders[k][r] = d;
      [s1, s2] = [s2, s1];
    }
  }
  let f = p;
  for (let k = 1; k <= nd; k++) { for (let j = 0; j <= p; j++) ders[k][j] *= f; f *= p - k; }
  return ders;
}

/** A B-spline's point at u (de Boor), for tests. */
export function evalBSpline({ poles, knots, mults, degree }, u) {
  const U = [];
  knots.forEach((k, i) => { for (let j = 0; j < mults[i]; j++) U.push(k); });
  const span = findSpan(poles.length - 1, degree, u, U);
  const N = basisFuns(span, u, degree, U);
  const out = [0, 0, 0];
  for (let j = 0; j <= degree; j++) for (let c = 0; c < 3; c++) out[c] += N[j] * poles[span - degree + j][c];
  return out;
}

function findSpan(nn, p, u, U) {
  if (u >= U[nn + 1]) return nn;
  if (u <= U[p]) return p;
  let low = p, high = nn + 1, mid = (low + high) >> 1;
  while (u < U[mid] || u >= U[mid + 1]) {
    if (u < U[mid]) high = mid; else low = mid;
    mid = (low + high) >> 1;
  }
  return mid;
}

function basisFuns(i, u, p, U) {
  const N = [1], left = [0], right = [0];
  for (let j = 1; j <= p; j++) {
    left[j] = u - U[i + 1 - j];
    right[j] = U[i + j] - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      const tmp = N[r] / (right[r + 1] + left[j - r]);
      N[r] = saved + right[r + 1] * tmp;
      saved = left[j - r] * tmp;
    }
    N[j] = saved;
  }
  return N;
}


// ── exact edge curves ────────────────────────────────────────────────────────────────────────────────
//
// Where two surfaces are exactly tangent (knit/axes.js makes them so), the edge between their faces is
// their contact line or circle - but projecting points onto both surfaces there is degenerate (parallel
// normals), and the projected edge drifted 0.01-0.3 degrees round a cylinder off the line where it
// touches its plane. So a tangent pair's edge points go onto the analytic contact locus:
//   coaxial surfaces of revolution   tangent in their (rho, z) profile: cylinder, cone and a plane square
//                                     to the axis are lines there, torus and sphere circles; the contact
//                                     point turned about the axis is the contact circle
//   plane along a cylinder's axis     the line where the plane touches it
//   plane tangent to a cone           the ruling through the apex
//   parallel cylinders                the line where they touch
//   tubes of one radius               a cylinder (a tube about its axis) or a torus (about its spine circle) whose
//                                     centre line touches the other's tangentially: a pipe's straight run into its
//                                     bend, two bends in one plane; the tube's circle about the touching point
//
// Off such a locus an edge between near-tangent surfaces is ill-conditioned: a surface moved by g puts the
// crossing sqrt(2 g r) away along the contact, so 2 nm on a 0.5 mm elbow moved its edge 1.4 um (the corpus's
// perfect-input builds, 2026-12-10). On it, the edge moves with the surfaces' parameters, by about g.

const TANGENT_TOL = 1e-7;                 // x scale: tangency the shared-axes step makes exact

const lineDist = (o, d, x) => { const v = sub(x, o); return norm(sub(v, scale(d, dot(v, d)))); };

/** A surface of revolution about (o, d) as its profile curve in (rho, z): {line: [p, q] point, direction} or {circle}. */
function profileOf(kind, p, o, d) {
  const zOf = (x) => dot(sub(x, o), d);
  if (kind === 'cylinder') return { line: [[p.radius, 0], [0, 1]] };
  if (kind === 'plane') return { line: [[0, zOf(p.origin)], [1, 0]] };
  if (kind === 'cone') {
    const za = zOf(p.apex);
    return { lines: [[[0, za], [Math.sin(p.halfAngle), Math.cos(p.halfAngle)]], [[0, za], [Math.sin(p.halfAngle), -Math.cos(p.halfAngle)]]] };
  }
  if (kind === 'torus') return { circle: [[p.majorRadius, zOf(p.center)], p.minorRadius] };
  if (kind === 'sphere') return { circle: [[0, zOf(p.center)], p.radius] };
  return null;
}

/** Is (kind, p) a surface of revolution about the line (o, d)? */
function revolvedAbout(kind, p, o, d, tol) {
  if (kind === 'plane') return Math.abs(Math.abs(dot(unit(p.normal), d)) - 1) <= 1e-9;
  if (kind === 'sphere') return lineDist(o, d, p.center) <= tol;
  if (kind === 'cylinder' || kind === 'cone' || kind === 'torus') {
    const q = kind === 'cylinder' ? p.axisPoint : kind === 'cone' ? p.apex : p.center;
    return Math.abs(Math.abs(dot(unit(p.axis), d)) - 1) <= 1e-9 && lineDist(o, d, q) <= tol;
  }
  return false;
}

/** The contact point of two tangent profile curves, or null. */
function profileContact(A, B, tol) {
  const foot = ([p, u], c) => { const t = (c[0] - p[0]) * u[0] + (c[1] - p[1]) * u[1]; return [p[0] + t * u[0], p[1] + t * u[1]]; };
  if (A.line && B.circle || A.circle && B.line) {
    const L = A.line ?? B.line, [c, r] = A.circle ?? B.circle;
    const f = foot(L, c);
    return Math.abs(Math.hypot(f[0] - c[0], f[1] - c[1]) - r) <= tol ? f : null;
  }
  if (A.circle && B.circle) {
    const [c1, r1] = A.circle, [c2, r2] = B.circle, dd = Math.hypot(c2[0] - c1[0], c2[1] - c1[1]);
    if (!(dd > 0)) return null;
    const u = [(c2[0] - c1[0]) / dd, (c2[1] - c1[1]) / dd];
    if (Math.abs(dd - (r1 + r2)) <= tol) return [c1[0] + r1 * u[0], c1[1] + r1 * u[1]];
    if (Math.abs(dd - Math.abs(r1 - r2)) <= tol) { const s = r1 > r2 ? 1 : -1; return [c1[0] + s * r1 * u[0], c1[1] + s * r1 * u[1]]; }
  }
  return null;                                 // two lines are tangent only if they coincide
}

/**
 * The contact locus of two exactly tangent surfaces: {line: {o, d}} or {circle: {c, n, r}}, or null when
 * they are not tangent (or not a case above).
 */
const ANALYTIC = new Set(['plane', 'cylinder', 'cone', 'sphere', 'torus']);

export function tangentLocus([k1, p1], [k2, p2], scaleLen) {
  if (!ANALYTIC.has(k1) || !ANALYTIC.has(k2) || !p1 || !p2) return null;   // a B-spline has no contact locus here
  const tol = TANGENT_TOL * scaleLen;
  // coaxial surfaces of revolution
  for (const [ka, pa] of [[k1, p1], [k2, p2]]) {
    if (ka === 'plane' || ka === 'sphere') continue;
    const d = unit(pa.axis), o = ka === 'cylinder' ? pa.axisPoint : ka === 'cone' ? pa.apex : pa.center;
    if (!revolvedAbout(k1, p1, o, d, tol) || !revolvedAbout(k2, p2, o, d, tol)) continue;
    const A = profileOf(k1, p1, o, d), B = profileOf(k2, p2, o, d);
    // a cone's two nappes are both candidates: the contact must lie on one of them
    const alts = (X) => (X?.lines ? X.lines.map((l) => ({ line: l })) : X ? [X] : []);
    let f = null;
    for (const a of alts(A)) for (const b of alts(B)) if (!f) { const c = profileContact(a, b, tol); if (c && c[0] > tol) f = c; }
    if (!f || !(f[0] > tol)) return null;
    return { circle: { c: add(o, scale(d, f[1])), n: d, r: f[0] } };
  }
  const [pl, other] = k1 === 'plane' ? [p1, [k2, p2]] : k2 === 'plane' ? [p2, [k1, p1]] : [null, null];
  if (pl && other[0] === 'cylinder') {
    const n = unit(pl.normal), q = other[1], a = unit(q.axis);
    const off = dot(sub(q.axisPoint, pl.origin), n);
    if (Math.abs(dot(n, a)) > 1e-9 || Math.abs(Math.abs(off) - q.radius) > tol) return null;
    return { line: { o: sub(q.axisPoint, scale(n, off)), d: a } };
  }
  if (pl && other[0] === 'cone') {
    const n = unit(pl.normal), q = other[1], a = unit(q.axis);
    if (Math.abs(dot(sub(q.apex, pl.origin), n)) > tol || Math.abs(Math.abs(dot(n, a)) - Math.sin(q.halfAngle)) > 1e-9) return null;
    const r = sub(a, scale(n, dot(a, n)));
    return norm(r) > 1e-9 ? { line: { o: q.apex, d: unit(r) } } : null;
  }
  if (k1 === 'cylinder' && k2 === 'cylinder') {
    const a = unit(p1.axis);
    if (Math.abs(Math.abs(dot(a, unit(p2.axis))) - 1) > 1e-9) return null;
    const v = sub(p2.axisPoint, p1.axisPoint), w = sub(v, scale(a, dot(v, a))), dd = norm(w);
    if (!(dd > 0)) return null;
    const u = scale(w, 1 / dd);
    let s = 0;
    if (Math.abs(dd - (p1.radius + p2.radius)) <= tol) s = 1;
    else if (Math.abs(dd - Math.abs(p1.radius - p2.radius)) <= tol) s = p1.radius > p2.radius ? 1 : -1;
    else return null;
    return { line: { o: add(p1.axisPoint, scale(u, s * p1.radius)), d: a } };
  }
  return tubeContact([k1, p1], [k2, p2], tol);
}

/**
 * Two tubes of one radius whose centre lines touch tangentially at a point P: they share the tube's circle about P,
 * square to the centre line there. A cylinder's centre line is its axis, a torus's its spine circle. Cases: a
 * cylinder whose axis touches a torus's spine (square to the torus's axis, in its spine plane, the major radius
 * from its centre), and two tori whose spines lie in one plane and touch (centres R1 + R2 or |R1 - R2| apart).
 * Tori whose spines touch out of one plane are left out (none in the corpus of 300); coaxial tubes are the
 * coaxial case. {circle: {c, n, r}} or null.
 */
function tubeContact([k1, p1], [k2, p2], tol) {
  if (k1 === 'torus' && k2 === 'cylinder') [k1, p1, k2, p2] = [k2, p2, k1, p1];
  if (k1 === 'cylinder' && k2 === 'torus') {
    const d = unit(p1.axis), a = unit(p2.axis);
    if (Math.abs(p1.radius - p2.minorRadius) > tol || Math.abs(dot(d, a)) > 1e-9) return null;
    const foot = add(p1.axisPoint, scale(d, dot(sub(p2.center, p1.axisPoint), d))), w = sub(foot, p2.center);
    if (Math.abs(dot(w, a)) > tol || Math.abs(norm(w) - p2.majorRadius) > tol) return null;
    return { circle: { c: foot, n: d, r: p1.radius } };
  }
  if (k1 === 'torus' && k2 === 'torus') {
    const a = unit(p1.axis), w = sub(p2.center, p1.center);
    if (Math.abs(p1.minorRadius - p2.minorRadius) > tol || Math.abs(Math.abs(dot(a, unit(p2.axis))) - 1) > 1e-9) return null;
    const v = sub(w, scale(a, dot(w, a))), dd = norm(v);
    if (Math.abs(dot(w, a)) > tol || !(dd > tol)) return null;
    let s;
    if (Math.abs(dd - (p1.majorRadius + p2.majorRadius)) <= tol) s = 1;
    else if (Math.abs(dd - Math.abs(p1.majorRadius - p2.majorRadius)) <= tol) s = p1.majorRadius > p2.majorRadius ? 1 : -1;
    else return null;
    const u = scale(v, 1 / dd);
    return { circle: { c: add(p1.center, scale(u, s * p1.majorRadius)), n: cross(a, u), r: p1.minorRadius } };
  }
  return null;
}

/**
 * The circle about their common axis where two coaxial surfaces of revolution meet, near x: cylinders, cones and
 * tori about one line, with planes square to it and spheres centred on it (a plane and a sphere, or two spheres, are
 * coaxial about the line through the centre(s)). Two such surfaces meet only in circles about the axis, whatever
 * their profiles, so an edge between them is one: the circle where their profiles cross nearest x, {circle: {c, n, r,
 * x}} (x the direction of x from the axis), or null.
 */
export function revolvedCircle([k1, p1], [k2, p2], x, scaleLen) {
  if (!ANALYTIC.has(k1) || !ANALYTIC.has(k2) || !p1 || !p2) return null;
  const tol = TANGENT_TOL * scaleLen;
  let o = null, d = null;
  for (const [k, p] of [[k1, p1], [k2, p2]]) {
    if (k === 'cylinder' || k === 'cone' || k === 'torus') { o = k === 'cylinder' ? p.axisPoint : k === 'cone' ? p.apex : p.center; d = unit(p.axis); break; }
  }
  if (!d) {
    const sph = [[k1, p1], [k2, p2]].filter(([k]) => k === 'sphere').map(([, p]) => p);
    const pl = [[k1, p1], [k2, p2]].find(([k]) => k === 'plane');
    if (sph.length === 2) { const w = sub(sph[1].center, sph[0].center); if (!(norm(w) > tol)) return null; o = sph[0].center; d = unit(w); }
    else if (sph.length === 1 && pl) { o = sph[0].center; d = unit(pl[1].normal); }
    else return null;
  }
  if (!revolvedAbout(k1, p1, o, d, tol) || !revolvedAbout(k2, p2, o, d, tol)) return null;
  // where the two profiles cross in (rho, z), nearest x: from the surfaces alone, so a vertex x placed a little
  // off them (fitted surfaces) doesn't carry its error into the edge
  const alts = (X) => (X?.lines ? X.lines.map((l) => ({ line: l })) : X ? [X] : []);
  const z = dot(sub(x, o), d), w = sub(sub(x, o), scale(d, z)), rho = norm(w);
  let best = null, gap = Infinity;
  for (const a of alts(profileOf(k1, p1, o, d))) {
    for (const b of alts(profileOf(k2, p2, o, d))) {
      for (const f of profileCrossings(a, b)) {
        const g = Math.hypot(f[0] - rho, f[1] - z);
        if (f[0] > tol && g < gap) { best = f; gap = g; }
      }
    }
  }
  if (!best || !(rho > 0)) return null;
  return { circle: { c: add(o, scale(d, best[1])), n: d, r: best[0], x: scale(w, 1 / rho) } };
}

/** The points where two profile curves ({line: [p, u]} or {circle: [c, r]}) cross in (rho, z); none where they
 * only touch or miss (a tangent pair's edge is its contact locus, tangentLocus). */
function profileCrossings(A, B) {
  if (A.circle && B.line) [A, B] = [B, A];
  if (A.line && B.line) {
    const [p, u] = A.line, [q, v] = B.line, den = u[0] * v[1] - u[1] * v[0];
    if (Math.abs(den) < 1e-12) return [];
    const t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den;
    return [[p[0] + t * u[0], p[1] + t * u[1]]];
  }
  if (A.line && B.circle) {
    const [p, u] = A.line, [c, r] = B.circle, l = Math.hypot(u[0], u[1]), e = [u[0] / l, u[1] / l];
    const t = (c[0] - p[0]) * e[0] + (c[1] - p[1]) * e[1], f = [p[0] + t * e[0], p[1] + t * e[1]];
    const h2 = r * r - ((f[0] - c[0]) ** 2 + (f[1] - c[1]) ** 2);
    if (!(h2 > 0)) return [];
    const s = Math.sqrt(h2);
    return [[f[0] - s * e[0], f[1] - s * e[1]], [f[0] + s * e[0], f[1] + s * e[1]]];
  }
  const [c1, r1] = A.circle, [c2, r2] = B.circle, dd = Math.hypot(c2[0] - c1[0], c2[1] - c1[1]);
  if (!(dd > 0) || dd >= r1 + r2 || dd <= Math.abs(r1 - r2)) return [];
  const u = [(c2[0] - c1[0]) / dd, (c2[1] - c1[1]) / dd], a = (r1 * r1 - r2 * r2 + dd * dd) / (2 * dd), h = Math.sqrt(r1 * r1 - a * a);
  const m = [c1[0] + a * u[0], c1[1] + a * u[1]];
  return [[m[0] - h * u[1], m[1] + h * u[0]], [m[0] + h * u[1], m[1] - h * u[0]]];
}

/**
 * Where a plane cuts a cylinder or a cone in an ellipse, from the two surfaces alone: {ellipse: {c, n, x, a, b}},
 * c + a cos t x + b sin t (n x x) with n the plane's normal and x its major axis (a >= b), or null where the cut is
 * no ellipse (a plane square to the axis: a circle, revolvedCircle's; along a cylinder's axis: lines; at or below a
 * cone's half-angle: a parabola or a hyperbola), or one too long for doubles to place within tol.
 *
 * With O where the axis d meets the plane, e1 the in-plane direction of d (k = e1 . d = sqrt(1 - (n . d)^2)) and e2
 * across it, a point O + s e1 + t e2 is on
 *   a cylinder of radius r   when (1 - k^2) s^2 + t^2 = r^2;
 *   a cone of half-angle al  when (cos^2 al - k^2) s^2 + cos^2 al t^2 - 2 h k sin^2 al s - h^2 sin^2 al = 0, h the
 *                            distance from the apex to O along d: an ellipse about s0 = h k sin^2 al / (cos^2 al - k^2).
 */
export function planeSection([k1, p1], [k2, p2], tol = 0) {
  if (k2 === 'plane') [k1, p1, k2, p2] = [k2, p2, k1, p1];
  if (k1 !== 'plane' || (k2 !== 'cylinder' && k2 !== 'cone') || !p1 || !p2) return null;
  const n = unit(p1.normal), d = unit(p2.axis), nd = dot(n, d);
  const A = k2 === 'cylinder' ? p2.axisPoint : p2.apex;
  if (!(Math.abs(nd) > 0)) return null;
  const O = add(A, scale(d, dot(sub(p1.origin, A), n) / nd));
  const e1r = sub(d, scale(n, nd)), k = norm(e1r);
  if (!(k > 0)) return null;
  const e1 = scale(e1r, 1 / k);
  if (k2 === 'cylinder') {
    const r = p2.radius;
    if (!(r > 0)) return null;
    const a = r / Math.abs(nd);
    // (a plane all but along the axis: an ellipse too long for doubles to place within tol is its two lines)
    if (a * Number.EPSILON > tol) return null;
    return { ellipse: { c: O, n, x: e1, a, b: r } };
  }
  const al = p2.halfAngle, c2 = Math.cos(al) ** 2, s2 = Math.sin(al) ** 2, q = c2 - k * k;
  if (!(q > 0) || !(al > 0)) return null;
  const h = dot(sub(O, A), d), s0 = (h * k * s2) / q;
  const R = h * h * s2 + q * s0 * s0;
  if (!(R > 0)) return null;
  const a = Math.sqrt(R / q);
  if (a * Number.EPSILON > tol) return null;
  return { ellipse: { c: add(O, scale(e1, s0)), n, x: e1, a, b: Math.sqrt(R / c2) } };
}

/** The eccentric angle (in (-pi, pi]) of the point of ellipse E nearest q: Newton in its plane from q's own angle. */
export function ellipseAngle(E, q) {
  const { c, n, x, a, b } = E, y = cross(n, x), w = sub(q, c), u = dot(w, x), v = dot(w, y);
  let t = Math.atan2(v / b, u / a);
  for (let it = 0; it < 30; it++) {
    const s = Math.sin(t), k = Math.cos(t);
    const g = (a * a - b * b) * s * k - u * a * s + v * b * k, h = (a * a - b * b) * (k * k - s * s) - u * a * k - v * b * s;
    if (h === 0) break;
    const step = g / h;
    t -= step;
    if (Math.abs(step) < 1e-15) break;
  }
  return Math.atan2(Math.sin(t), Math.cos(t));
}

/** The point of ellipse E at eccentric angle t. */
export function ellipseAt(E, t) {
  const { c, n, x, a, b } = E, y = cross(n, x);
  return add(c, add(scale(x, a * Math.cos(t)), scale(y, b * Math.sin(t))));
}

/**
 * Whether the arc of E from eccentric angle t0 round n by span follows pts (its points in order, the first at t0 and
 * the last at t0 + span): no segment between neighbouring points stands for more than a half-turn of the arc, the
 * arc between them no longer than pi/2 times the segment (a semicircle's to its chord) plus tol at each end. Points
 * on a curve are not enough: a near-degenerate ellipse (a plane all but along a cylinder's axis, 5e8 by 1.5) passes
 * through any two points of its two near-lines, its arc between them out to its far end and back (00002313_013).
 */
export function ellipseFollows(E, t0, span, pts, tol = 0) {
  const TAU = 2 * Math.PI, last = pts.length - 1;
  const rel = (q) => { const r = (((ellipseAngle(E, q) - t0) % TAU) + TAU) % TAU; return r <= span ? r : r - span < TAU - r ? span : 0; };
  const arc = (ta, tb) => {
    const m = Math.max(2, Math.ceil(Math.abs(tb - ta) / (Math.PI / 64)));
    let L = 0, p = ellipseAt(E, ta);
    for (let k = 1; k <= m; k++) { const q = ellipseAt(E, ta + ((tb - ta) * k) / m); L += norm(sub(q, p)); p = q; }
    return L;
  };
  let ta = 0;
  for (let i = 1; i <= last; i++) {
    const tb = i === last ? span : rel(pts[i]);
    if (arc(ta, tb) > (Math.PI / 2) * norm(sub(pts[i], pts[i - 1])) + 2 * tol) return false;
    ta = tb;
  }
  return true;
}

/** Every point of pts on the curve {line}, {circle} or {ellipse} within tol. */
export function onCurve(ex, pts, tol) {
  if (ex.line) return pts.every((q) => lineDist(ex.line.o, ex.line.d, q) <= tol);
  if (ex.ellipse) return pts.every((q) => norm(sub(q, ellipseAt(ex.ellipse, ellipseAngle(ex.ellipse, q)))) <= tol);
  const { c, n, r } = ex.circle;
  return pts.every((q) => { const w = sub(q, c); return Math.abs(dot(w, n)) <= tol && Math.abs(norm(sub(w, scale(n, dot(w, n)))) - r) <= tol; });
}

/** x projected onto a locus. */
export function ontoLocus(L, x) {
  if (L.line) { const { o, d } = L.line; return add(o, scale(d, dot(sub(x, o), d))); }
  const { c, n, r } = L.circle, v = sub(x, c), w = sub(v, scale(n, dot(v, n))), l = norm(w);
  if (!(l > 0)) return null;
  return add(c, scale(w, r / l));
}

/**
 * The point of a locus nearest x that best lies on the other surfaces `rest` (1D Newton along the locus), or, given
 * other loci `crossing`, where it crosses them: a corner on two tangent pairs. There the other pair's surfaces touch
 * the locus, and their distance grows with the square of the step along it (a corner of an elbow and a coaxial
 * fillet sat 1e-4 along the elbow's circle, off the fillet's); the crossing of two loci is transversal.
 */
export function cornerOnLocus(L, rest, x0, scaleLen, crossing = []) {
  let x = ontoLocus(L, x0);
  if (!x || !(rest.length || crossing.length)) return x;
  const at = (t) => {
    if (L.line) return add(L.line.o, scale(L.line.d, t));
    const { c, n, r } = L.circle, e1 = unit(sub(x0, add(c, scale(n, dot(sub(x0, c), n))))), e2 = cross(n, e1);
    return add(c, add(scale(e1, r * Math.cos(t)), scale(e2, r * Math.sin(t))));
  };
  const f = crossing.length
    ? (t) => { const y = at(t); return crossing.reduce((s, M) => { const q = ontoLocus(M, y); return s + (q ? dot(sub(y, q), sub(y, q)) : 0); }, 0); }
    : (t) => rest.reduce((s, [k, p]) => s + distNormal(k, p, at(t))[0] ** 2, 0);
  let t = L.line ? dot(sub(x, L.line.o), L.line.d) : 0;
  const h0 = L.line ? 1e-6 * scaleLen : 1e-6;
  for (let it = 0; it < 50; it++) {
    const fm = f(t - h0), f0 = f(t), fp = f(t + h0);
    const g = (fp - fm) / (2 * h0), H = (fp - 2 * f0 + fm) / (h0 * h0);
    const step = H > 0 ? -g / H : -Math.sign(g) * h0;
    t += step;
    if (Math.abs(step) < 1e-13 * (L.line ? scaleLen : 1)) break;
  }
  return at(t);
}

/**
 * Points on one line or circle (within tol): {line} or {circle: {c, n, r, x}} with x the direction of
 * the first point from the centre; null otherwise.
 */
export function exactCurve(pts, tol) {
  if (pts.length < 2) return null;
  const a = pts[0], b = pts[pts.length - 1];
  const ab = sub(b, a), L = norm(ab);
  if (L > 0) {
    const d = scale(ab, 1 / L);
    if (pts.every((q) => lineDist(a, d, q) <= tol)) return { line: { o: a, d } };
  }
  if (pts.length < 3) return null;
  // circle through the first, a middle and the last point (for a closed chain: first, a third, two thirds)
  const m = pts[Math.floor(pts.length / 3)], m2 = pts[Math.floor((2 * pts.length) / 3)];
  const [p, q, r] = norm(sub(b, a)) > tol ? [a, pts[pts.length >> 1], b] : [a, m, m2];
  const u = sub(q, p), v = sub(r, p), n0 = cross(u, v), nn = dot(n0, n0);
  if (!(nn > 0)) return null;
  const c = add(p, scale(add(scale(cross(v, n0), dot(u, u)), scale(cross(n0, u), dot(v, v))), 1 / (2 * nn)));
  const n = unit(n0), rad = norm(sub(p, c));
  for (const x of pts) {
    const w = sub(x, c);
    if (Math.abs(dot(w, n)) > tol || Math.abs(norm(w) - rad) > tol) return null;
  }
  return { circle: { c, n, r: rad, x: unit(sub(a, c)) } };
}
