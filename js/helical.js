/**
 * helical.js — thread walls: faces swept by a screw motion (helicoids), found, joined into one group a
 * face, and given an exact surface.
 *
 * The walls of a cut thread are none of the primitives. A trapezoidal or V thread is a profile swept along
 * a helix, so its flanks are helicoids: invariant under one screw motion (turn by phi about an axis while
 * moving p * phi along it). Auto-paint carves each flank into dozens of small groups and calls them planes,
 * cones and cylinders, none of which is exact, and the export falls back to facets. On a Multiboard tile
 * (four 2.5 mm-pitch large threads, one small one) all 33,536 triangles came out as facets.
 *
 * Recognition is the kinematic-surface test (Pottmann & Randrup, "Rotational and helical surface
 * approximation for reverse engineering", 1998): a surface is invariant under the motion with velocity
 * field v(x) = cbar + c x x exactly where every normal is orthogonal to v, n . cbar + (x x n) . c = 0,
 * which is linear in (c, cbar). The smallest eigenvector of the 6x6 normal matrix (|c| = 1) gives the axis
 * c, the pitch p = c . cbar and the axis point c x cbar. A surface of revolution has pitch 0 (the existing
 * primitives cover it); a plane or cylinder admits a whole family of motions (a second small eigenvalue).
 *
 * A face that passes is fitted exactly: the vertices unscrewed into the axial half-plane, (r, z - p phi),
 * fall on the profile. Straight profiles (every cut thread's flank) are fitted as a line and refined with
 * Levenberg-Marquardt over the axis, pitch and line, against the vertices; the face is kept only when every
 * vertex is within the exact bar. Its surface is written as a B-spline that is exact in the profile
 * direction (degree 1: a ruled helicoid is linear across) and interpolates cos and sin to ~1e-7 of the
 * radius along the helix, so a CAD program sees one smooth face per flank.
 *
 *   helicalMerge(owner, facets, adjacency)   after auto-paint: flank pieces joined, one group a flank
 *   fitHelical(V, T, { scale })              the exact fit and its B-spline (knit/index.js addFreeform)
 */

import { fitPlane } from './surfaceFitter.js';

export const HELIX = {
  MIN_TRIS: 12,          // a group or face smaller than this is not judged
  VOTE_BAND: 0.1,        // the triangles that vote on a thread's screw: within this share of the seed's radius
  MAX_THREADS: 32,       // per direction
  MISSES: 8,             // a direction is given up after this many RANSAC winners in a row that are no thread
  BAND_SPREAD: 0.08,     // a thread's flank triangles: rms distance from their mean radius under this share of it
  DIRECTIONS: 8,         // the largest flat groups' normals and cylinder-like groups' axes tried, of each
  SEED_FLAT: 0.02,       // a cylinder-like group: its normals' scatter along the axis under this share (about 8 degrees)
  FLANK_ANGLE: 0.01,     // faces on one flank: their profile lines within this angle (radians) ...
  FLANK_TOL: 20,         // ... and offsets within this x the fit tolerance, a whole number of turns apart
  BAND_TURN: 1,          // a thread's root or crest band: its normals turn by more than this (degrees)
  PIECE_ANGLE: 10,       // a group split into flat pieces: their planes this far apart at least (degrees)
  FACING: 25,            // a triangle a flank takes faces as its helicoid does, within this (degrees): a coarse small
                         // thread is 15 off; a wall is 45 off a flank, a root or crest 28
  SAME: 2e-4,            // a root or crest band's corners at one radius, a wall strip's corners on one plane, within
                         // this share of the diagonal. Above the Multiboard tile's own wall scatter (4.3e-5: its
                         // exporter's), a decade over the truth parts' (true planes 3.9e-7, true bands 4.2e-7); other
                         // radial triangles come within 1.8e-5 there, so a band needs its normals to turn (BAND_TURN)
  RANSAC: 500,           // samples per seed
  RADIAL: 0.35,          // a thread's triangles lie within this share of its axis's radius of it
  MIN_PITCH: 0.01,       // |pitch per radian| / mean radius under this: a surface of revolution, not a helix
  MAX_PITCH: 0.6,        // ... over this, no thread (a helix angle over 31 degrees): a chamfer's facets, a ramp
  VOTE_TOL: 0.003,       // RANSAC: a triangle's own pitch within this x its distance from the axis
  PITCH_TOL: 0.25,       // a triangle is on the screw when its own pitch is within this share of the face's
  MIN_AXIAL: 0.08,       // ... and its normal has at least this component along the axis
  TRIM: 2 / 3,           // a face off its helicoid keeps its triangles on it when they are this share of it at least
  COARSE: 4,             // a coarse mesh's flank triangle, by its corners (flankMarks): its own pitch within this factor
                         // of the screw's. Measured on printed-thread meshes of 26 segments a turn: flank triangles
                         // 0.45 to 1.65 of it, a thread's end cap 0 (two corners on one helix, the third anywhere, line
                         // up trivially); 1/4 is the middle of that gap
  RMS_ANGLE: 0.08,       // a group's screw fit: rms of n . v / |v| (about 4.6 degrees: facets are chords)
  UNIQUE: 8,             // second eigenvalue over the first: a single motion, not a family (plane, cylinder)
  AXIS_DEG: 2,           // screws that are one: axes within this angle,
  AXIS_DIST: 0.01,       //   axis lines within this share of the part's diagonal,
  PITCH_REL: 0.05,       //   pitches within this share
  CREASE: 35,            // a face does not cross a dihedral angle above this (degrees)
  BAR: 5e-5,             // every vertex within BAR x the part's diagonal of its face's helicoid (3.5 um on a 71 mm
                         // part). Measured (test/makeThreads.mjs parts, OCCT coarse and fine and gmsh): all 228 true
                         // flanks fit within 4.6e-6, and the nearest triangle of any other face, off the flank's edge,
                         // sits 2.1e-4 off its helicoid. The Multiboard tile's flanks fit within 0.6 um, its small
                         // thread 3 um (4.4e-5)
  GROW: 1.3e-4,          // a triangle a flank takes from another group (as it grows, or as a scrap) lies on its helicoid
                         // within this share of the diagonal. Measured on the triangles beside a flank: the Multiboard
                         // tile's flank triangles sit up to 8.5e-5 off (its exporter's), the nearest of any other face
                         // 2.1e-4 (truth parts) and 4.5e-4 (the tile); this is the middle of that gap, a factor 1.6
                         // from either side. BAR, at 5e-5, cuts into the tile's flank triangles
  SPANS_PER_TURN: 96,    // B-spline spans per turn along the helix
  MAX_SPANS: 2000,
};

// ---------------------------------------------------------------------------------------------- small vectors
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const l = len(a); return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1]; };
const TAU = 2 * Math.PI;
// debug switches, node only: the studio runs this in a browser worker, where `process` does not exist
const ENV = (typeof process !== 'undefined' && process.env) || {};
const wrapPi = (x) => x - TAU * Math.round(x / TAU);

/** Two unit vectors completing a to a right-handed frame. */
function frame(a) {
  const ref = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const e1 = unit(cross(ref, a));
  return [e1, cross(a, e1)];
}

/** Symmetric eigen-decomposition by Jacobi rotations, ascending. M: n x n array of rows. */
export function eigSym(M) {
  const n = M.length;
  const a = M.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i][j] * a[i][j];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(1 + th * th));
      const c = 1 / Math.sqrt(1 + t * t), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const order = [...Array(n).keys()].sort((i, j) => a[i][i] - a[j][j]);
  return { values: order.map((i) => a[i][i]), vectors: order.map((i) => V.map((row) => row[i])) };
}

function inv3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  let det = a * A + b * B + c * C;
  if (!(Math.abs(det) > 1e-300)) det = 1e-300;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
          [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
          [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}

/**
 * The screw motion that best leaves surface elements (x_k, n_k, weight w_k) invariant.
 * Returns {axis (unit), point (on the axis, nearest the origin of the elements' frame), pitch (length per
 * radian, signed: right-handed about axis when > 0), rms (of n . v / |v|), unique (2nd / 1st eigenvalue),
 * radius (weighted mean distance from the axis)} or null.
 */
export function screwFit(X, N, W = null) {
  const m = X.length;
  if (m < 6) return null;
  // centred for conditioning; the axis point is moved back at the end
  const c0 = [0, 0, 0];
  let wsum = 0;
  for (let k = 0; k < m; k++) { const w = W ? W[k] : 1; wsum += w; for (let i = 0; i < 3; i++) c0[i] += w * X[k][i]; }
  if (!(wsum > 0)) return null;
  for (let i = 0; i < 3; i++) c0[i] /= wsum;
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], B = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < m; k++) {
    const w = (W ? W[k] : 1) / wsum, n = N[k], xn = cross(sub(X[k], c0), n);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      A[i][j] += w * xn[i] * xn[j]; B[i][j] += w * xn[i] * n[j]; C[i][j] += w * n[i] * n[j];
    }
  }
  const tr = C[0][0] + C[1][1] + C[2][2];
  for (let i = 0; i < 3; i++) C[i][i] += 1e-9 * tr;
  const Ci = inv3(C);
  // reduced: minimise c' (A - B C^-1 B') c over |c| = 1, cbar = -C^-1 B' c
  const BCi = B.map((row) => [0, 1, 2].map((j) => row[0] * Ci[0][j] + row[1] * Ci[1][j] + row[2] * Ci[2][j]));
  const Q = A.map((row, i) => row.map((v, j) => v - (BCi[i][0] * B[j][0] + BCi[i][1] * B[j][1] + BCi[i][2] * B[j][2])));
  const { values, vectors } = eigSym(Q);
  const c = unit(vectors[0]);
  const Btc = [0, 1, 2].map((j) => B[0][j] * c[0] + B[1][j] * c[1] + B[2][j] * c[2]);
  const cbar = [0, 1, 2].map((i) => -(Ci[i][0] * Btc[0] + Ci[i][1] * Btc[1] + Ci[i][2] * Btc[2]));
  const pitch = dot(c, cbar);
  const point = add(cross(c, cbar), c0);
  return withStats(X, N, W, { axis: c, point, pitch }, values[1] / Math.max(values[0], 1e-300));
}

/**
 * screwFit on triangles, each as its three corners with its normal: a CAD mesh's corners lie on the surface, while
 * centroids sit inside a curved one by the chord's sag, all on one side, which tilts a fit to a narrow band.
 */
function screwFitTris(tris, verts, nrm, Ar) {
  const X = [], N = [], W = [];
  for (const t of tris) { const n = nrm(t); for (const v of verts(t)) { X.push(v); N.push(n); W.push(Ar[t] / 3); } }
  return screwFit(X, N, W);
}

/** rms of the invariance residual and mean radius for a given screw; the screw's sign made canonical. */
function withStats(X, N, W, s, unique = Infinity) {
  let { axis, point, pitch } = s;
  // (a, p) and (-a, -p) are one motion: the axis points along its largest component
  const big = [0, 1, 2].reduce((i, j) => (Math.abs(axis[j]) > Math.abs(axis[i]) ? j : i), 0);
  if (axis[big] < 0) { axis = mul(axis, -1); pitch = -pitch; }
  let e2 = 0, rs = 0, ws = 0;
  for (let k = 0; k < X.length; k++) {
    const w = W ? W[k] : 1, r = sub(X[k], point);
    const v = add(cross(axis, r), mul(axis, pitch));
    const vl = len(v);
    if (vl > 0) e2 += w * (dot(N[k], v) / vl) ** 2;
    rs += w * len(cross(axis, r));
    ws += w;
  }
  return { axis, point, pitch, rms: Math.sqrt(e2 / ws), radius: rs / ws, unique };
}

/** A triangle's own pitch about a screw's axis (the pitch that would make its normal orthogonal to v). */
function ownPitch(s, x, n) {
  const na = dot(n, s.axis);
  if (Math.abs(na) < HELIX.MIN_AXIAL) return NaN;
  return -dot(n, cross(s.axis, sub(x, s.point))) / na;
}

/** Whether a screw fit is a helix: one motion, a real pitch, the elements on it. */
const sameAxis = (s, t, diag) => Math.abs(dot(s.axis, t.axis)) >= Math.cos(HELIX.AXIS_DEG * Math.PI / 180)
  && len(cross(sub(t.point, s.point), s.axis)) <= HELIX.AXIS_DIST * diag;

const median = (xs) => { const a = [...xs].sort((x, y) => x - y); return a[a.length >> 1]; };

/** The triangles ([t, own pitch]) under the area-weighted peak of own pitch (log-binned, 5% bins and their neighbours, sign apart). */
function pitchPeak(near, Ar, within = 0.08) {
  const bins = new Map();
  const bin = (h) => `${Math.sign(h)}:${Math.round(Math.log(Math.abs(h)) / Math.log(1.05))}`;
  for (const [t, h] of near) bins.set(bin(h), (bins.get(bin(h)) ?? 0) + Ar[t]);
  let best = null, w = 0;
  for (const [k, a] of bins) {
    const [sg, i] = k.split(':').map(Number);
    const sum = a + (bins.get(`${sg}:${i - 1}`) ?? 0) + (bins.get(`${sg}:${i + 1}`) ?? 0);
    if (sum > w) { w = sum; best = [sg, i]; }
  }
  if (!best) return [];
  const centre = best[0] * 1.05 ** best[1];
  return near.filter(([, h]) => Math.abs(h - centre) <= within * Math.abs(centre));
}

const isHelix = (s) => s && s.unique >= HELIX.UNIQUE && s.rms <= HELIX.RMS_ANGLE && Math.abs(s.pitch) >= HELIX.MIN_PITCH * s.radius;

const sameScrew = (s, t, diag) => {
  if (Math.abs(dot(s.axis, t.axis)) < Math.cos(HELIX.AXIS_DEG * Math.PI / 180)) return false;
  const d = sub(t.point, s.point);
  if (len(cross(d, s.axis)) > HELIX.AXIS_DIST * diag) return false;
  return Math.abs(s.pitch - t.pitch) <= HELIX.PITCH_REL * Math.max(Math.abs(s.pitch), Math.abs(t.pitch));
};

// ---------------------------------------------------------------------------------------------- the exact fit

/**
 * Each vertex's angle about the axis, continuous over the face (a face can go round several turns): walked
 * across the triangles from vertex to vertex, each step the short way round.
 */
export function unwrapAngles(V, T, s) {
  const [e1, e2] = frame(s.axis);
  const raw = V.map((x) => { const r = sub(x, s.point); return Math.atan2(dot(r, e2), dot(r, e1)); });
  const phi = new Float64Array(V.length).fill(NaN);
  const trisOf = Array.from({ length: V.length }, () => []);
  T.forEach((t, i) => { for (const v of t) trisOf[v].push(i); });
  const seen = new Uint8Array(T.length);
  for (let start = 0; start < T.length; start++) {
    if (seen[start]) continue;
    const queue = [start];
    seen[start] = 1;
    if (Number.isNaN(phi[T[start][0]])) phi[T[start][0]] = raw[T[start][0]];
    for (let qi = 0; qi < queue.length; qi++) {
      const t = T[queue[qi]];
      const known = t.find((v) => !Number.isNaN(phi[v]));
      for (const v of t) if (Number.isNaN(phi[v])) phi[v] = phi[known] + wrapPi(raw[v] - raw[known]);
      for (const v of t) for (const u of trisOf[v]) if (!seen[u]) { seen[u] = 1; queue.push(u); }
    }
  }
  return { phi, e1, e2 };
}

/** (r, zeta) of every vertex: its distance from the axis and its height unscrewed to angle 0. */
function unscrew(V, s, phi) {
  const R = new Float64Array(V.length), Z = new Float64Array(V.length);
  for (let i = 0; i < V.length; i++) {
    const r = sub(V[i], s.point), z = dot(r, s.axis);
    R[i] = len(sub(r, mul(s.axis, z)));
    Z[i] = z - s.pitch * phi[i];
  }
  return { R, Z };
}

/** Total-least-squares line through (R, Z): unit normal m and offset d (m . (r, z) = d). */
function tlsLine(R, Z) {
  const n = R.length;
  let mr = 0, mz = 0;
  for (let i = 0; i < n; i++) { mr += R[i]; mz += Z[i]; }
  mr /= n; mz /= n;
  let srr = 0, srz = 0, szz = 0;
  for (let i = 0; i < n; i++) { const a = R[i] - mr, b = Z[i] - mz; srr += a * a; srz += a * b; szz += b * b; }
  // the normal is the eigenvector of the smaller eigenvalue of [[srr, srz], [srz, szz]]
  const th = 0.5 * Math.atan2(2 * srz, srr - szz);           // direction of the line
  const m = [-Math.sin(th), Math.cos(th)];
  return { m, d: m[0] * mr + m[1] * mz };
}

/** The 7 parameters around a base screw: axis tilt (2), axis shift (2), pitch, profile line angle and offset. */
function screwAt(base, q) {
  const [e1, e2] = frame(base.axis);
  const axis = unit(add(base.axis, add(mul(e1, q[0]), mul(e2, q[1]))));
  const point = add(base.point, add(mul(e1, q[2]), mul(e2, q[3])));
  return { axis, point, pitch: q[4] };
}

function profileResiduals(V, s, phi0, q, out) {
  // angles move with the axis; each stays on the branch nearest the face's own unwrapping
  const [e1, e2] = frame(s.axis);
  const m = [Math.cos(q[5]), Math.sin(q[5])];
  for (let i = 0; i < V.length; i++) {
    const r = sub(V[i], s.point), z = dot(r, s.axis);
    const rr = sub(r, mul(s.axis, z));
    const a = Math.atan2(dot(rr, e2), dot(rr, e1));
    const ph = a + TAU * Math.round((phi0[i] - a) / TAU);
    out[i] = m[0] * len(rr) + m[1] * (z - s.pitch * ph) - q[6];
  }
  return out;
}

/** Small dense solve (Gaussian elimination with partial pivoting). */
function solve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-300) return null;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let v = M[r][n];
    for (let k = r + 1; k < n; k++) v -= M[r][k] * x[k];
    x[r] = v / M[r][r];
  }
  return x;
}

/**
 * Levenberg-Marquardt on the vertices' distances (in the axial half-plane) to a straight profile, over
 * axis, pitch and line. The frame of the tilt and shift is re-based on the current screw each round so they
 * stay small. Returns {screw, line: {m, d}, dev (max |residual|), phi} or null.
 */
function refineLine(V, s0, phi0, iters = 40) {
  let base = { ...s0 };
  let { phi } = { phi: phi0 };
  const { R, Z } = unscrew(V, base, phi);
  const l0 = tlsLine(R, Z);
  let q = [0, 0, 0, 0, base.pitch, Math.atan2(l0.m[1], l0.m[0]), l0.d];
  const n = V.length, res = new Float64Array(n), tmp = new Float64Array(n);
  const cost = (qq) => { profileResiduals(V, screwAt(base, qq), phi, qq, tmp); let c = 0; for (let i = 0; i < n; i++) c += tmp[i] * tmp[i]; return c; };
  let cur = cost(q), lambda = 1e-3;
  const scale = Math.max(base.radius ?? 1, 1e-9);
  const steps = [1e-7, 1e-7, 1e-7 * scale, 1e-7 * scale, 1e-7 * scale, 1e-7, 1e-7 * scale];
  for (let it = 0; it < iters; it++) {
    const s = screwAt(base, q);
    profileResiduals(V, s, phi, q, res);
    const J = [];
    for (let k = 0; k < 7; k++) {
      const qq = q.slice(); qq[k] += steps[k];
      profileResiduals(V, screwAt(base, qq), phi, qq, tmp);
      J.push(Float64Array.from(tmp, (v, i) => (v - res[i]) / steps[k]));
    }
    const H = Array.from({ length: 7 }, (_, a) => Array.from({ length: 7 }, (_, b) => { let v = 0; for (let i = 0; i < n; i++) v += J[a][i] * J[b][i]; return v; }));
    const g = Array.from({ length: 7 }, (_, a) => { let v = 0; for (let i = 0; i < n; i++) v += J[a][i] * res[i]; return -v; });
    let improved = false;
    for (let tries = 0; tries < 10; tries++) {
      const Hl = H.map((row, a) => row.map((v, b) => (a === b ? v * (1 + lambda) + 1e-300 : v)));
      const dq = solve(Hl, g);
      if (!dq) { lambda *= 10; continue; }
      const qq = q.map((v, k) => v + dq[k]);
      const c = cost(qq);
      if (c < cur) {
        const rel = (cur - c) / Math.max(cur, 1e-300);
        q = qq; cur = c; lambda = Math.max(lambda / 3, 1e-12); improved = true;
        if (rel < 1e-10) it = iters;
        break;
      }
      lambda *= 10;
    }
    if (!improved) break;
    // re-base: the tilt and shift folded into the screw, angles re-unwrapped onto the new axis
    const s2 = screwAt(base, q);
    const [e1, e2] = frame(s2.axis);
    phi = Float64Array.from(V, (x, i) => {
      const r = sub(x, s2.point), a = Math.atan2(dot(r, e2), dot(r, e1));
      return a + TAU * Math.round((phi[i] - a) / TAU);
    });
    base = { ...s2, radius: base.radius };
    q = [0, 0, 0, 0, s2.pitch, q[5], q[6]];
    cur = cost(q);
  }
  const s = screwAt(base, q);
  profileResiduals(V, s, phi, q, res);
  let dev = 0;
  for (let i = 0; i < n; i++) dev = Math.max(dev, Math.abs(res[i]));
  return { screw: { axis: s.axis, point: s.point, pitch: s.pitch }, line: { m: [Math.cos(q[5]), Math.sin(q[5])], d: q[6] }, dev, phi, res: Float64Array.from(res) };
}

/**
 * Levenberg-Marquardt over one thread: a shared screw (axis tilt 2, shift 2, pitch) and a straight profile per
 * face (angle, offset), against every face's vertices. faces: [{V, phi}] (phi unwrapped about s0's axis).
 * Returns {screw, lines: [{m, d}], devs: [max |residual| per face], res: [Float64Array per face], phis} or null.
 */
export function jointRefine(faces, s0, iters = 30, cls = null) {
  // cls[i]: the line face i uses (faces on one flank share it, their angles already on its turn); default one each
  cls ??= faces.map((_, i) => i);
  const C = Math.max(...cls) + 1, np = 5 + 2 * C;
  let base = { ...s0 };
  let phis = faces.map((f) => Float64Array.from(f.phi));
  const lines = Array.from({ length: C }, (_, c) => {
    const Rs = [], Zs = [];
    faces.forEach((f, i) => { if (cls[i] !== c) return; const { R, Z } = unscrew(f.V, base, phis[i]); Rs.push(...R); Zs.push(...Z); });
    const l = tlsLine(Float64Array.from(Rs), Float64Array.from(Zs));
    return [Math.atan2(l.m[1], l.m[0]), l.d];
  });
  let q = [0, 0, 0, 0, base.pitch, ...lines.flat()];
  const qf = (qq, i) => [qq[0], qq[1], qq[2], qq[3], qq[4], qq[5 + 2 * cls[i]], qq[6 + 2 * cls[i]]];
  const resid = (qq, out = faces.map((f) => new Float64Array(f.V.length))) => {
    const s = screwAt(base, qq);
    faces.forEach((f, i) => profileResiduals(f.V, s, phis[i], qf(qq, i), out[i]));
    return out;
  };
  const cost = (r) => r.reduce((a, x) => a + x.reduce((b, v) => b + v * v, 0), 0);
  let res = resid(q), cur = cost(res), lambda = 1e-3;
  const scale = Math.max(base.radius ?? 1, 1e-9);
  const gsteps = [1e-7, 1e-7, 1e-7 * scale, 1e-7 * scale, 1e-7 * scale];
  for (let it = 0; it < iters; it++) {
    // global columns by finite differences; each face's two columns analytically
    const Jg = gsteps.map((h, k) => { const qq = q.slice(); qq[k] += h; return resid(qq).map((r, i) => Float64Array.from(r, (v, j) => (v - res[i][j]) / h)); });
    const H = Array.from({ length: np }, () => new Float64Array(np)), g = new Float64Array(np);
    const s = screwAt(base, q);
    faces.forEach((f, i) => {
      const th = q[5 + 2 * cls[i]];
      const { R, Z } = unscrewNear(f.V, s, phis[i]);
      for (let j = 0; j < f.V.length; j++) {
        const cols = [0, 1, 2, 3, 4].map((k) => Jg[k][i][j]);
        const dth = -Math.sin(th) * R[j] + Math.cos(th) * Z[j];
        const idx = [0, 1, 2, 3, 4, 5 + 2 * cls[i], 6 + 2 * cls[i]];
        const val = [...cols, dth, -1];
        const r = res[i][j];
        for (let a = 0; a < 7; a++) {
          g[idx[a]] -= val[a] * r;
          for (let b = 0; b < 7; b++) H[idx[a]][idx[b]] += val[a] * val[b];
        }
      }
    });
    let improved = false;
    for (let tries = 0; tries < 10; tries++) {
      const Hl = Array.from(H, (row, a) => Array.from(row, (v, b) => (a === b ? v * (1 + lambda) + 1e-300 : v)));
      const dq = solve(Hl, Array.from(g));
      if (!dq) { lambda *= 10; continue; }
      const qq = q.map((v, k) => v + dq[k]);
      const r2 = resid(qq), c = cost(r2);
      if (c < cur) {
        const rel = (cur - c) / Math.max(cur, 1e-300);
        q = qq; cur = c; res = r2; lambda = Math.max(lambda / 3, 1e-12); improved = true;
        if (rel < 1e-10) it = iters;
        break;
      }
      lambda *= 10;
    }
    if (!improved) break;
    const s2 = screwAt(base, q);
    phis = faces.map((f, i) => rebranch(f.V, s2, phis[i]));
    base = { ...s2, radius: base.radius };
    q = [0, 0, 0, 0, s2.pitch, ...q.slice(5)];
    res = resid(q); cur = cost(res);
  }
  const s = screwAt(base, q);
  return {
    screw: { axis: s.axis, point: s.point, pitch: s.pitch, radius: base.radius },
    lines: faces.map((_, i) => ({ m: [Math.cos(q[5 + 2 * cls[i]]), Math.sin(q[5 + 2 * cls[i]])], d: q[6 + 2 * cls[i]] })),
    devs: res.map((r) => r.reduce((a, v) => Math.max(a, Math.abs(v)), 0)),
    res, phis,
  };
}

/** Angles about a (moved) axis, each on the branch nearest its old value. */
function rebranch(V, s, phi) {
  const [e1, e2] = frame(s.axis);
  return Float64Array.from(V, (x, i) => {
    const r = sub(x, s.point), a = Math.atan2(dot(r, e2), dot(r, e1));
    return a + TAU * Math.round((phi[i] - a) / TAU);
  });
}

function unscrewNear(V, s, phi) { return unscrew(V, s, rebranch(V, s, phi)); }

/**
 * One thread's faces fitted together and judged: faces [{V, T}] (indexed meshes), the thread's screw s.
 * A face whose vertices are not all within bar x scale is trimmed to its triangles whose corners all are, when those
 * are most of it (TRIM: a printed thread's ends, cut off by the generator a few um off its helicoid); else dropped.
 * The rest are fitted again (three rounds at most).
 * Returns [{i (index into faces), params (B-spline), info, keep (when trimmed: the face's triangles kept, as
 * indices into its T)}] for the faces kept.
 */
export function fitThread(faces, s, { scale, bar = HELIX.BAR } = {}) {
  let live = faces.map((f, i) => ({ i, V: f.V, T: f.T, phi: unwrapAngles(f.V, f.T, s).phi, tris: null }));
  const tol = bar * scale;
  for (let round = 0; round < 3 && live.length; round++) {
    let fit = jointRefine(live, s);
    if (!fit || !sameScrew(s, fit.screw, scale)) return [];
    const bad = fit.devs.map((d) => !(d <= tol));
    if (!bad.includes(true)) {
      // one flank, one surface: faces whose lines agree, a whole number of turns apart, share one line (pieces of a
      // flank each on a line of its own met at edges two nearly equal surfaces cannot place: corners slid 0.6 mm)
      const flanks = flankClasses(fit.lines, fit.screw.pitch * TAU, live.map((f) => f.V.length), tol);
      let cls = null;
      if (flanks) {
        const shifted = live.map((f, k) => ({ ...f, phi: fit.phis[k].map((x) => x + TAU * flanks.turns[k]) }));
        const shared = jointRefine(shifted, fit.screw, 30, flanks.cls);
        if (shared && sameScrew(s, shared.screw, scale) && shared.devs.every((d) => d <= tol)) { fit = shared; cls = flanks.cls; }
      }
      return live.map((f, k) => {
        const one = { screw: fit.screw, line: fit.lines[k], phi: fit.phis[k] };
        const params = helicoidSpline(f.V, one);
        if (!params) return null;
        const { axis, point, pitch } = fit.screw;
        return { i: f.i, params, keep: f.tris, info: { kind: 'helicoid', axis, point, pitch, lead: pitch * TAU, dev: fit.devs[k], profile: fit.lines[k], flank: cls ? cls[k] : -1 - k } };
      }).filter(Boolean);
    }
    // a bad face trimmed to its triangles on the joint fit, when they are most of it
    const trimmed = live.map((f, k) => {
      if (!bad[k]) return f;
      const on = fit.res[k].map((v) => Math.abs(v) <= tol);
      const keepT = [];
      f.T.forEach((tri, j) => { if (on[tri[0]] && on[tri[1]] && on[tri[2]]) keepT.push(j); });
      if (keepT.length < HELIX.MIN_TRIS || keepT.length < HELIX.TRIM * f.T.length) return null;
      const map = new Map(), V = [], phi = [], T = [];
      for (const j of keepT) T.push(f.T[j].map((v) => { if (!map.has(v)) { map.set(v, V.length); V.push(f.V[v]); phi.push(fit.phis[k][v]); } return map.get(v); }));
      return { i: f.i, V, T, phi: Float64Array.from(phi), tris: keepT.map((j) => (f.tris ? f.tris[j] : j)) };
    });
    // of the rest, the worst offenders out first: a face far off (3 x the tolerance) is no flank of this thread
    const far = fit.devs.map((d, k) => trimmed[k] === null && !(d <= 3 * tol));
    live = trimmed.map((f, k) => f ?? (far.includes(true) && !far[k] ? live[k] : null)).filter(Boolean);
  }
  return [];
}

/**
 * Faces on one flank: lines [{m, d}] whose angles agree and whose offsets differ by a whole number of turns
 * (a turn moves the line's offset by m[1] x lead). Returns {cls (flank per face), turns (the turns to add to each
 * face's angles to bring it onto its flank's line)}, or null when no two faces share a flank.
 */
function flankClasses(lines, lead, sizes, tol) {
  const order = sizes.map((_, k) => k).sort((a, b) => sizes[b] - sizes[a]);
  const cls = new Array(lines.length).fill(-1), turns = new Array(lines.length).fill(0), heads = [];
  const ang = (l) => Math.atan2(l.m[1], l.m[0]);
  for (const k of order) {
    const l = lines[k];
    for (let c = 0; c < heads.length; c++) {
      const h = lines[heads[c]];
      const step = h.m[1] * lead;
      if (Math.abs(ang(l) - ang(h)) > HELIX.FLANK_ANGLE || !(Math.abs(step) > 1e-12)) continue;
      const j = Math.round((l.d - h.d) / step);
      if (Math.abs(l.d - h.d - j * step) <= HELIX.FLANK_TOL * tol) { cls[k] = c; turns[k] = j; break; }
    }
    if (cls[k] < 0) { cls[k] = heads.length; heads.push(k); }
  }
  return heads.length < lines.length ? { cls, turns } : null;
}

/** Facet centroids, unit normals and areas of an indexed mesh. */
function elements(V, T) {
  const X = [], N = [], W = [];
  for (const [a, b, c] of T) {
    const n = cross(sub(V[b], V[a]), sub(V[c], V[a])), l = len(n);
    if (!(l > 0)) continue;
    X.push(mul(add(add(V[a], V[b]), V[c]), 1 / 3)); N.push(mul(n, 1 / l)); W.push(l / 2);
  }
  return { X, N, W };
}

/**
 * The exact helical fit of one face (indexed vertices V, triangles T): null when it is not a helicoid with a
 * straight profile to `bar` x `scale`, else {params (a B-spline, knit's 'bspline' format), info}.
 */
export function fitHelical(V, T, { scale = null, bar = HELIX.BAR, screw = null } = {}) {
  if (T.length < HELIX.MIN_TRIS) return null;
  if (!scale) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of V) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    scale = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  }
  let s = screw;
  if (!s) {
    const { X, N, W } = elements(V, T);
    s = screwFit(X, N, W);
    if (!isHelix(s)) return null;
  }
  const { phi } = unwrapAngles(V, T, s);
  const fit = refineLine(V, { ...s, radius: s.radius ?? 1 }, phi);
  if (!fit || !(fit.dev <= bar * scale)) return null;
  // given the thread's screw, the face's own must be the same one (a small piece fits many screws)
  if (screw && !sameScrew(screw, fit.screw, scale)) return null;
  const params = helicoidSpline(V, fit);
  if (!params) return null;
  const { axis, point, pitch } = fit.screw;
  return { params, info: { kind: 'helicoid', axis, point, pitch, lead: pitch * TAU, dev: fit.dev, profile: fit.line } };
}

// ---------------------------------------------------------------------------------------------- the B-spline

/** Clamped uniform cubic knots on [a, b] with `spans` spans, and the Greville abscissae of its poles. */
function cubicKnots(a, b, spans) {
  const t = [a, a, a];
  for (let i = 0; i <= spans; i++) t.push(a + (b - a) * i / spans);
  t.push(b, b, b);
  const n = spans + 3, g = [];
  for (let i = 0; i < n; i++) g.push((t[i + 1] + t[i + 2] + t[i + 3]) / 3);
  return { t, g, n };
}

/** The cubic B-spline basis functions at u (all n of them; only 4 are nonzero). */
function basisRow(t, n, u) {
  const p = 3;
  let k = p;
  while (k < n - 1 && u >= t[k + 1]) k++;
  const N = [1], left = [], right = [];
  for (let j = 1; j <= p; j++) {
    left[j] = u - t[k + 1 - j]; right[j] = t[k + j] - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      const tmp = N[r] / (right[r + 1] + left[j - r]);
      N[r] = saved + right[r + 1] * tmp;
      saved = left[j - r] * tmp;
    }
    N[j] = saved;
  }
  const row = new Float64Array(n);
  for (let j = 0; j <= p; j++) row[k - p + j] = N[j];
  return row;
}

/**
 * Interpolation at the Greville abscissae: coefficients c with sum_i N_i(g_k) c_i = f(g_k) for each f in fs. The
 * collocation matrix is banded (a row's nonzeros within 3 of its diagonal) and totally positive, so Gaussian
 * elimination without pivoting is stable (de Boor, A Practical Guide to Splines) and keeps the band.
 */
function interpolate(t, g, n, fs) {
  const W = 3;                                       // half bandwidth
  const rows = g.map((u) => basisRow(t, n, u));
  const rhs = fs.map((f) => Float64Array.from(g, f));
  for (let c = 0; c < n; c++) {
    const piv = rows[c][c];
    if (!(Math.abs(piv) > 1e-300)) throw new Error('singular collocation');
    for (let r = c + 1; r <= Math.min(n - 1, c + W); r++) {
      const f = rows[r][c] / piv;
      if (!f) continue;
      for (let k = c; k <= Math.min(n - 1, c + W); k++) rows[r][k] -= f * rows[c][k];
      for (const b of rhs) b[r] -= f * b[c];
    }
  }
  return rhs.map((b) => {
    const x = new Float64Array(n);
    for (let r = n - 1; r >= 0; r--) {
      let v = b[r];
      for (let k = r + 1; k <= Math.min(n - 1, r + W); k++) v -= rows[r][k] * x[k];
      x[r] = v / rows[r][r];
    }
    return x;
  });
}

/**
 * The ruled helicoid S(phi, s) = q + r(s) (cos phi e1 + sin phi e2) + (zeta(s) + p phi) a as a B-spline,
 * cubic in phi (u), linear in s (v), over the face's angles and profile with a margin. With cos phi and sin phi
 * interpolated by coefficients (c_i, s_i) and phi reproduced exactly by the Greville abscissae, the poles are
 * P_ij = q + r_j (c_i e1 + s_i e2) + (zeta_j + p g_i) a: exact across, ~1e-7 of the radius along.
 */
function helicoidSpline(V, fit) {
  const { screw: { axis: a, point: q, pitch: p }, line: { m, d }, phi } = fit;
  const [e1, e2] = frame(a);
  // the face's angles, measured in this frame (unwrapAngles used the same frame for the final axis)
  let lo = Infinity, hi = -Infinity;
  const ph = Float64Array.from(V, (x, i) => {
    const r = sub(x, q), ang = Math.atan2(dot(r, e2), dot(r, e1));
    return ang + TAU * Math.round((phi[i] - ang) / TAU);
  });
  for (const x of ph) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  // the profile: s along the line's direction; its foot and the span of the vertices
  const dir = [-m[1], m[0]];
  const foot = [m[0] * d, m[1] * d];
  let s0 = Infinity, s1 = -Infinity;
  for (let i = 0; i < V.length; i++) {
    const r = sub(V[i], q), z = dot(r, a), rr = len(sub(r, mul(a, z)));
    const s = (rr - foot[0]) * dir[0] + (z - p * ph[i] - foot[1]) * dir[1];
    s0 = Math.min(s0, s); s1 = Math.max(s1, s);
  }
  if (!(hi > lo) || !(s1 > s0)) return null;
  const mu = Math.max(0.05, 0.02 * (hi - lo)), ms = 0.1 * (s1 - s0);
  lo -= mu; hi += mu; s0 -= ms; s1 += ms;
  // the profile must stay off the axis
  for (const s of [s0, s1]) if (!(foot[0] + s * dir[0] > 0)) return null;
  const spans = Math.min(HELIX.MAX_SPANS, Math.max(8, Math.ceil((hi - lo) / TAU * HELIX.SPANS_PER_TURN)));
  const { t, g, n } = cubicKnots(lo, hi, spans);
  const [C, S] = interpolate(t, g, n, [Math.cos, Math.sin]);
  const prof = [s0, s1].map((s) => [foot[0] + s * dir[0], foot[1] + s * dir[1]]);
  const poles = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (const [rj, zj] of prof) {
      row.push(add(q, add(add(mul(e1, rj * C[i]), mul(e2, rj * S[i])), mul(a, zj + p * g[i]))));
    }
    poles.push(row);
  }
  return { poles, tu: t, tv: [s0, s0, s1, s1], pu: 3, pv: 1, weights: null };
}

// ---------------------------------------------------------------------------------------------- the merge

/**
 * The threads about axes of direction a, found by RANSAC over the whole part. About an axis of direction a through
 * the point d (in the plane square to a), a triangle's own pitch is linear in d: h(d) = h(0) + n . (a x d) / (n . a).
 * So three flank triangles fix (p, d), and the thread with the most flank area is the sample that holds most rows
 * to 3% of p. Its inliers are refitted by least squares and taken out, and the next thread is looked for, until
 * none has 2 x MIN_TRIS triangles. rows: flank-like triangles (normal neither along nor square to a) of groups that
 * are not flat (a plane's triangles all give one equation, and would carry any sample through them).
 * Returns screws {axis, point, pitch, radius, support}.
 */
function threadsAlong(a, rowsOf, cen, Ar, diag, rand) {
  const [e1, e2] = frame(a);
  let rows = rowsOf(a, e1, e2);                     // [h0, c1, c2, area, t]
  const found = [];
  const fitLS = (I) => {
    const AtA = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], Atb = [0, 0, 0];
    for (const q of I) {
      const row = [1, -q[1], -q[2]];
      for (let i = 0; i < 3; i++) { Atb[i] += q[3] * row[i] * q[0]; for (let j = 0; j < 3; j++) AtA[i][j] += q[3] * row[i] * row[j]; }
    }
    return solve(AtA, Atb);
  };
  // a row's own pitch is off by about its distance from the axis x its normal's error, so the window scales with it
  // a row's own pitch is off by about its distance from the axis x its normal's error, so the window scales with it;
  // and a thread's rows lie in a band of radii (m[3], m[4]), so rows far off it are not counted, nor taken out
  const radiusOf = (q, m) => Math.hypot(q[5] - m[1], q[6] - m[2]);
  const holds = (m, tol) => (q) => {
    const r = radiusOf(q, m);
    return r >= m[3] && r <= m[4] && Math.abs(q[0] + q[1] * m[1] + q[2] * m[2] - m[0]) <= tol * r;
  };
  const band = (m, rs) => [m[0], m[1], m[2], Math.min(...rs) * (1 - HELIX.VOTE_BAND), Math.max(...rs) * (1 + HELIX.VOTE_BAND)];
  let misses = 0;
  for (let k = 0; k < HELIX.MAX_THREADS && rows.length >= 2 * HELIX.MIN_TRIS && misses < HELIX.MISSES; k++) {
    // scored on a sample of the rows: a part has tens of thousands
    const probe = rows.length > 3000 ? Array.from({ length: 3000 }, () => rows[Math.floor(rand() * rows.length)]) : rows;
    let best = null, bestW = 0;
    for (let it = 0; it < HELIX.RANSAC; it++) {
      const pick = [0, 1, 2].map(() => rows[Math.floor(rand() * rows.length)]);
      const m = solve(pick.map((q) => [1, -q[1], -q[2]]), pick.map((q) => q[0]));
      if (!m || !Number.isFinite(m[0]) || !(Math.abs(m[0]) > 1e-9 * diag) || Math.hypot(m[1], m[2]) > diag) continue;
      const rs = pick.map((q) => radiusOf(q, m));
      const r0 = Math.max(...rs);
      if (!(Math.abs(m[0]) >= HELIX.MIN_PITCH * r0 && Math.abs(m[0]) <= HELIX.MAX_PITCH * r0)) continue;
      if (!(Math.min(...rs) >= (1 - 3 * HELIX.VOTE_BAND) * r0)) continue;      // three rows of one thread are at one radius
      const mb = band(m, rs);
      const ok = holds(mb, HELIX.VOTE_TOL);
      let w = 0;
      for (const q of probe) if (ok(q)) w += q[3];
      if (w > bestW) { bestW = w; best = mb; }
    }
    if (!best) break;
    for (const tol of [2 * HELIX.VOTE_TOL, HELIX.VOTE_TOL]) {
      const I = rows.filter(holds(best, tol));
      const m = I.length >= 3 ? fitLS(I) : null;
      if (!m) break;
      best = [m[0], m[1], m[2], best[3], best[4]];
    }
    const I = rows.filter(holds(best, HELIX.VOTE_TOL));
    if (I.length < 2 * HELIX.MIN_TRIS) { misses++; continue; }
    rows = rows.filter((q) => !holds(best, HELIX.VOTE_TOL)(q));
    const point = add(mul(e1, best[1]), mul(e2, best[2]));
    let rs = 0, ws = 0;
    for (const q of I) { rs += q[3] * len(cross(a, sub(cen(q[4]), point))); ws += q[3]; }
    const radius = rs / ws;
    // a thread's flanks lie in a narrow band about its axis; a chance alignment of facets is scattered
    let vr = 0;
    for (const q of I) vr += q[3] * (len(cross(a, sub(cen(q[4]), point))) - radius) ** 2;
    // a real thread: its own pitch a real share of its radius, its flank triangles all round the axis
    const sectors = new Set(I.map((q) => { const r = sub(cen(q[4]), point); return Math.floor((Math.atan2(dot(r, e2), dot(r, e1)) + Math.PI) / TAU * 12); }));
    if (!(Math.sqrt(vr / ws) <= HELIX.BAND_SPREAD * radius) || !(Math.abs(best[0]) >= HELIX.MIN_PITCH * radius)
        || !(Math.abs(best[0]) <= HELIX.MAX_PITCH * radius) || !(radius > 1e-4 * diag) || sectors.size < 6) { misses++; continue; }
    misses = 0;
    if (ENV.HELIX_TRACE) console.error(JSON.stringify(['thread', a.map((v) => +v.toFixed(3)), I.length, point.map((v) => +v.toFixed(3)), +(best[0] * TAU).toFixed(4), +radius.toFixed(3)]));
    found.push({ axis: a, point, pitch: best[0], radius, support: I.length, rms: 0, unique: Infinity });
  }
  return found;
}

/**
 * The threads about axes of direction a, found from the mesh's edges rather than its normals. A coarse mesh (a
 * thread of twenty-odd segments a turn, as OpenSCAD and many printing libraries make them) has its corners on the
 * thread's helices but its facets' normals several degrees off the helicoid, far outside threadsAlong's window. Its
 * edges along the crest and root are chords of a helix, though: a chord's direction at its midpoint is tangent to the
 * screw's field up to a factor on the pitch, a x (m - d) + p a with p scaled by D / (2 tan(D / 2)) for a chord
 * spanning D radians. So two such edges fix (p, d) linearly, and a chord's own pitch is exact given the axis:
 * its rise over the angle it spans. The thread is the sample whose own pitches the most edge length agrees with, to
 * VOTE_TOL x radius as in threadsAlong; refitted on its inliers, with the pitch their length-weighted median.
 * edges: [mx, my, mz, ex, ey, ez, length] (midpoint and unit direction), of groups that are not flat.
 * Returns screws {axis, point, pitch, radius, support, coarse}.
 */
function threadsAlongEdges(a, edges, diag, rand) {
  const [e1, e2] = frame(a);
  // in the frame (e1, e2, a): midpoint (m1, m2), direction (x, y, z), length; z the rise
  let rows = [];
  for (const q of edges) {
    const m = [q[0], q[1], q[2]], e = [q[3], q[4], q[5]];
    const z = dot(e, a);
    if (!(Math.abs(z) > 1e-3) || Math.abs(z) > 0.95) continue;    // a helix's chords neither flat nor along the axis
    rows.push([dot(m, e1), dot(m, e2), dot(e, e1), dot(e, e2), z, q[6]]);
  }
  // a chord's own pitch about the axis through (c1, c2), and its radius: NaN when it is not square to the radius
  const own = (q, c1, c2) => {
    const w1 = q[0] - c1, w2 = q[1] - c2, rho = Math.hypot(w1, w2);
    const hx = q[2], hy = q[3], hl = Math.hypot(hx, hy);
    if (!(rho > 0) || !(hl > 0)) return [NaN, rho];
    const turn = (hx * -w2 + hy * w1) / (hl * rho);              // the chord's horizontal part along a x w
    if (Math.abs(turn) < 0.995) return [NaN, rho];                // a chord of a helix is square to its midpoint's radius
    const D = 2 * Math.atan2(q[5] * hl / 2, rho);                 // the angle it spans
    return [Math.sign(turn) * q[5] * q[4] / D, rho];
  };
  const solveTwo = (A, B) => {
    // ey h + ez c1 = ez m1 ; -ex h + ez c2 = ez m2, for both edges: least squares on four equations
    const M = [], b = [];
    for (const q of [A, B]) { M.push([q[3], q[4], 0]); b.push(q[4] * q[0]); M.push([-q[2], 0, q[4]]); b.push(q[4] * q[1]); }
    const AtA = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], Atb = [0, 0, 0];
    for (let r = 0; r < M.length; r++) for (let i = 0; i < 3; i++) { Atb[i] += M[r][i] * b[r]; for (let j = 0; j < 3; j++) AtA[i][j] += M[r][i] * M[r][j]; }
    return solve(AtA, Atb);
  };
  const found = [];
  let misses = 0;
  for (let k = 0; k < HELIX.MAX_THREADS && rows.length >= 2 * HELIX.MIN_TRIS && misses < HELIX.MISSES; k++) {
    const probe = rows.length > 3000 ? Array.from({ length: 3000 }, () => rows[Math.floor(rand() * rows.length)]) : rows;
    const holds = (h, c1, c2, lo, hi, tol) => (q) => {
      const [g, r] = own(q, c1, c2);
      return r >= lo && r <= hi && Math.abs(g - h) <= tol * r;
    };
    let best = null, bestW = 0;
    for (let it = 0; it < HELIX.RANSAC; it++) {
      const A = rows[Math.floor(rand() * rows.length)], B = rows[Math.floor(rand() * rows.length)];
      if (A === B) continue;
      const m = solveTwo(A, B);
      if (!m || !m.every(Number.isFinite) || Math.hypot(m[1], m[2]) > diag) continue;
      const [ga, ra] = own(A, m[1], m[2]), [gb, rb] = own(B, m[1], m[2]);
      if (!Number.isFinite(ga) || !Number.isFinite(gb)) continue;
      const r0 = Math.max(ra, rb), h = (ga * A[5] + gb * B[5]) / (A[5] + B[5]);
      if (!(Math.abs(h) >= HELIX.MIN_PITCH * r0 && Math.abs(h) <= HELIX.MAX_PITCH * r0)) continue;
      if (!(Math.min(ra, rb) >= (1 - 3 * HELIX.VOTE_BAND) * r0)) continue;
      const lo = Math.min(ra, rb) * (1 - HELIX.VOTE_BAND), hi = r0 * (1 + HELIX.VOTE_BAND);
      const ok = holds(h, m[1], m[2], lo, hi, HELIX.VOTE_TOL);
      let w = 0;
      for (const q of probe) if (ok(q)) w += q[5];
      if (w > bestW) { bestW = w; best = [h, m[1], m[2], lo, hi]; }
    }
    if (!best) break;
    // refit on the inliers: the axis from the linear equations, the pitch the length-weighted median of own pitches
    for (const tol of [2 * HELIX.VOTE_TOL, HELIX.VOTE_TOL]) {
      const I = rows.filter(holds(best[0], best[1], best[2], best[3], best[4], tol));
      if (I.length < 3) break;
      const AtA = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], Atb = [0, 0, 0];
      for (const q of I) for (const [row, b] of [[[q[3], q[4], 0], q[4] * q[0]], [[-q[2], 0, q[4]], q[4] * q[1]]]) {
        for (let i = 0; i < 3; i++) { Atb[i] += q[5] * row[i] * b; for (let j = 0; j < 3; j++) AtA[i][j] += q[5] * row[i] * row[j]; }
      }
      const m = solve(AtA, Atb);
      if (!m || !m.every(Number.isFinite)) break;
      const gs = I.map((q) => [own(q, m[1], m[2])[0], q[5]]).filter(([g]) => Number.isFinite(g)).sort((x, y) => x[0] - y[0]);
      if (!gs.length) break;
      let acc = 0, half = gs.reduce((s2, [, l]) => s2 + l, 0) / 2, h = gs[0][0];
      for (const [g, l] of gs) { acc += l; if (acc >= half) { h = g; break; } }
      best = [h, m[1], m[2], best[3], best[4]];
    }
    const ok = holds(best[0], best[1], best[2], best[3], best[4], HELIX.VOTE_TOL);
    const I = rows.filter(ok);
    if (I.length < 2 * HELIX.MIN_TRIS) { misses++; continue; }
    rows = rows.filter((q) => !ok(q));
    const point = add(mul(e1, best[1]), mul(e2, best[2]));
    let rs = 0, ws = 0;
    for (const q of I) { rs += q[5] * Math.hypot(q[0] - best[1], q[1] - best[2]); ws += q[5]; }
    const radius = rs / ws;
    const sectors = new Set(I.map((q) => Math.floor((Math.atan2(q[1] - best[2], q[0] - best[1]) + Math.PI) / TAU * 12)));
    if (!(Math.abs(best[0]) >= HELIX.MIN_PITCH * radius) || !(Math.abs(best[0]) <= HELIX.MAX_PITCH * radius)
        || !(radius > 1e-4 * diag) || sectors.size < 6) { misses++; continue; }
    misses = 0;
    if (ENV.HELIX_TRACE) console.error(JSON.stringify(['edge thread', a.map((v) => +v.toFixed(3)), I.length, point.map((v) => +v.toFixed(3)), +(best[0] * TAU).toFixed(4), +radius.toFixed(3)]));
    found.push({ axis: a, point, pitch: best[0], radius, support: I.length, rms: 0, unique: Infinity, coarse: true });
  }
  return found;
}

/**
 * The threads of a painted part: screws {axis, point, pitch, radius, support}, strongest first. Directions a thread may
 * run along are the part's axes, the normals of its largest flat groups and the axes of its cylinder-like groups;
 * along each, threadsAlong's RANSAC over the flank-like triangles of the groups that are not flat.
 * owner: group per triangle (-1 unpainted); may(t): whether triangle t may vote.
 */
export function findThreads(facets, owner, may = () => true) {
  const out = owner;
  const P = facets.positions, C = facets.centroids, Nr = facets.normals, Ar = facets.areas;
  const count = facets.count;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], P[i + k]); hi[k] = Math.max(hi[k], P[i + k]); }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  // about the part's centre: the searches bound an axis's point to a diagonal of the origin, and a part far from it
  // (the knit gets it where the file put it, a printed screw at x = 214 mm) had none of its threads found there
  const c0 = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
  const cen = (t) => [C[t * 3] - c0[0], C[t * 3 + 1] - c0[1], C[t * 3 + 2] - c0[2]];
  const nrm = (t) => [Nr[t * 3], Nr[t * 3 + 1], Nr[t * 3 + 2]];

  // 1. directions a thread may run along: the part's axes, the normals of its largest flat groups (a thread is
  // usually square to a face), the axes of its cylinder-like groups
  const groups = new Map();
  for (let t = 0; t < count; t++) if (out[t] >= 0 && !facets.degenerate?.[t]) (groups.get(out[t]) ?? groups.set(out[t], []).get(out[t])).push(t);
  const flat = new Set(), dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], planes = [], cyls = [];
  for (const [g, tris] of groups) {
    const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let area = 0;
    for (const t of tris) { const n = nrm(t); area += Ar[t]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += Ar[t] * n[i] * n[j]; }
    const { values, vectors } = eigSym(S);
    const tr = values[0] + values[1] + values[2];
    if (!(tr > 0)) continue;
    if (values[1] <= 1e-3 * tr) { flat.add(g); planes.push([area, unit(vectors[2])]); }        // one normal: a plane
    else if (values[0] <= HELIX.SEED_FLAT * tr && tris.length >= HELIX.MIN_TRIS) cyls.push([area, unit(vectors[0])]);   // a cylinder's axis
  }
  for (const list of [planes, cyls]) {
    list.sort((x, y) => y[0] - x[0]);
    const kept = [];
    for (const [, n] of list) {
      if (kept.length >= HELIX.DIRECTIONS) break;
      if (!kept.some((e) => Math.abs(dot(n, e)) > Math.cos(HELIX.AXIS_DEG * Math.PI / 180))) kept.push(n);
    }
    dirs.push(...kept);
  }
  const axesDirs = [];
  for (const d of dirs) if (!axesDirs.some((e) => Math.abs(dot(d, e)) > Math.cos(HELIX.AXIS_DEG * Math.PI / 180))) axesDirs.push(d);

  // 2. the threads along each direction (threadsAlong), the rows being the flank-like triangles of curved groups
  let seed = 0x9e3779b9;                           // mulberry32: a part paints the same every time
  const rand = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let z = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z;
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
  const rowsOf = (a, e1, e2) => {
    const rows = [];
    for (let t = 0; t < count; t++) {
      if (!may(t) || facets.degenerate?.[t] || flat.has(out[t])) continue;
      const nn = nrm(t), na = dot(nn, a);
      if (Math.abs(na) < HELIX.MIN_AXIAL || Math.abs(na) > 0.95) continue;
      const x = cen(t);
      rows.push([-dot(nn, cross(a, x)) / na, dot(nn, cross(a, e1)) / na, dot(nn, cross(a, e2)) / na, Ar[t], t, dot(x, e1), dot(x, e2)]);
    }
    return rows;
  };
  const screws = [];
  const tA = Date.now();
  for (const a of axesDirs) for (const s of threadsAlong(a, rowsOf, cen, Ar, diag, rand)) {
    if (!screws.some((b) => sameScrew(b, s, diag))) screws.push(s);
  }
  // and from the edges, for a mesh too coarse for its normals (threadsAlongEdges): each edge once, of curved groups
  const edges = [], seen = new Set();
  const key = (o) => `${P[o]},${P[o + 1]},${P[o + 2]}`;
  for (let t = 0; t < count; t++) {
    if (!may(t) || facets.degenerate?.[t] || out[t] < 0 || flat.has(out[t])) continue;
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3, o2 = t * 9 + ((k + 1) % 3) * 3, ka = key(o), kb = key(o2);
      const id = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
      if (seen.has(id)) continue;
      seen.add(id);
      const d = [P[o2] - P[o], P[o2 + 1] - P[o + 1], P[o2 + 2] - P[o + 2]], l = len(d);
      if (!(l > 0)) continue;
      edges.push([(P[o] + P[o2]) / 2 - c0[0], (P[o + 1] + P[o2 + 1]) / 2 - c0[1], (P[o + 2] + P[o2 + 2]) / 2 - c0[2], d[0] / l, d[1] / l, d[2] / l, l]);
    }
  }
  // kept beside a normal-found screw it matches: on a coarse mesh that one is off (its axis a tenth of a millimetre on
  // an M6), and the fit (fitThread, to BAR) takes the screw whose flanks are on it; on a fine one, the first takes all
  const byEdges = [];
  for (const a of axesDirs) for (const s of threadsAlongEdges(a, edges, diag, rand)) {
    if (!byEdges.some((b) => sameScrew(b, s, diag))) byEdges.push(s);
  }
  screws.push(...byEdges);
  if (ENV.HELIX_DEBUG) console.error('ransac secs', (Date.now() - tA) / 1000);
  if (ENV.HELIX_DEBUG) console.error('directions', axesDirs.length, '\nscrews', JSON.stringify(screws.map((a) => [a.point.map((v) => +v.toFixed(3)), +(a.pitch * TAU).toFixed(4), +a.radius.toFixed(3)])));
  for (const sc of screws) sc.point = add(sc.point, c0);
  screws.sort((x, y) => y.support - x.support);   // the strongest threads claim their triangles first
  return { screws, diag };
}


/** Facets' accessors and the part's diagonal. */
function partOf(facets) {
  const P = facets.positions, C = facets.centroids, Nr = facets.normals;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], P[i + k]); hi[k] = Math.max(hi[k], P[i + k]); }
  return {
    diag: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]),
    cen: (t) => [C[t * 3], C[t * 3 + 1], C[t * 3 + 2]],
    nrm: (t) => [Nr[t * 3], Nr[t * 3 + 1], Nr[t * 3 + 2]],
  };
}

/**
 * The triangles a screw's flanks may hold: near its axis, and either their own pitch its pitch, or their corners on
 * one profile line. The second is for a coarse mesh, whose normals are degrees off the helicoid while its corners are
 * on it: unscrewed into the profile plane (radius, rise less pitch x angle), a flank triangle's corners lie on its
 * profile line, at more than one radius (a band's lie at one, SAME); a wall's or a cone's are scattered. A triangle
 * with two corners on one helix lines up whatever its third, so its own pitch must still be the screw's within COARSE.
 * Only for a screw found from its edges (coarse): on a fine mesh the first test holds every flank triangle, and the
 * second took a cone's triangles about a spurious screw of the tile's centre hole, whose fit then broke two flanks.
 */
function flankMarks(facets, screw, ok) {
  const { cen, nrm, diag } = partOf.cache?.get(facets) ?? partOf(facets);
  const P = facets.positions;
  const cand = new Uint8Array(facets.count);
  const [e1, e2] = frame(screw.axis);
  const R = [0, 0, 0], Z = [0, 0, 0];
  const onLine = (t) => {
    let th0 = 0;
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3, w = sub([P[o], P[o + 1], P[o + 2]], screw.point), z = dot(w, screw.axis);
      const th = Math.atan2(dot(w, e2), dot(w, e1));
      if (k === 0) th0 = th;
      R[k] = Math.hypot(dot(w, e1), dot(w, e2));
      Z[k] = z - screw.pitch * (th0 + wrapPi(th - th0));
    }
    if (!(Math.max(...R) - Math.min(...R) > HELIX.SAME * diag)) return false;
    // the third corner's distance from the line through the two farthest apart
    let best = -1, ia = 0, ib = 1;
    for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) { const d = Math.hypot(R[i] - R[j], Z[i] - Z[j]); if (d > best) { best = d; ia = i; ib = j; } }
    const ic = 3 - ia - ib, dr = R[ib] - R[ia], dz = Z[ib] - Z[ia];
    return Math.abs(dr * (Z[ic] - Z[ia]) - dz * (R[ic] - R[ia])) / best <= HELIX.BAR * diag;
  };
  for (let t = 0; t < facets.count; t++) {
    if (!ok(t) || facets.degenerate?.[t]) continue;
    const x = cen(t), r = len(cross(screw.axis, sub(x, screw.point)));
    if (Math.abs(r - screw.radius) > HELIX.RADIAL * screw.radius) continue;
    const h = ownPitch(screw, x, nrm(t));
    if (Math.abs(h - screw.pitch) <= HELIX.PITCH_TOL * Math.abs(screw.pitch)) cand[t] = 1;
    else if (screw.coarse && h / screw.pitch >= 1 / HELIX.COARSE && h / screw.pitch <= HELIX.COARSE && onLine(t)) cand[t] = 1;
  }
  return cand;
}

/** A thread, not a chance fit of a few pieces: its kept faces go half round the axis, and hold 2 x MIN_TRIS triangles. */
function goesRound(kept, trisOf, cen) {
  const sectors = new Set();
  let n = 0;
  for (const k of kept) {
    const [e1, e2] = frame(k.info.axis);
    for (const t of trisOf(k)) {
      const r = sub(cen(t), k.info.point);
      sectors.add(Math.floor((Math.atan2(dot(r, e2), dot(r, e1)) + Math.PI) / TAU * 12));
      n++;
    }
  }
  return sectors.size >= 6 && n >= 2 * HELIX.MIN_TRIS;
}

/** Whether triangles go round a screw's axis: their centroids in all twelve sectors of a turn. */
function wholeTurn(tris, s, cen) {
  const [e1, e2] = frame(s.axis);
  const sectors = new Set();
  for (const t of tris) {
    const r = sub(cen(t), s.point);
    sectors.add(Math.floor((Math.atan2(dot(r, e2), dot(r, e1)) + Math.PI) / TAU * 12));
  }
  return sectors.size === 12;
}

/**
 * Thread flanks as faces of their own, for the export: each group in `eligible` (the groups with no surface) that lies
 * on a thread's flank (90% of its triangles marked by flankMarks) is fitted with the thread's other flank groups
 * (fitThread), every corner within GROW of its helicoid: helicalMerge grows a flank by triangles that near it, and a
 * flank it made is judged here whole as it made it (at BAR, a printed screw's flank with one grown triangle 1.2 um
 * off was refused, and went out as a free B-spline the kernel found invalid). Only a group that goes round the axis
 * (wholeTurn) takes that allowance: a free B-spline cannot hold one, and a piece it can hold is left to it. On the
 * Multiboard tile, four strips of a flank with one vertex 5 to 6 um off took their helicoids at GROW, and the
 * kernel refused them, where free B-splines had made the export analytic. Returns Map label -> {params
 * ('bspline'), info}.
 */
export function helicalGroups(facets, owner, eligible, { bar = HELIX.GROW } = {}) {
  const out = new Map();
  if (!eligible.size) return out;
  const { screws, diag } = findThreads(facets, owner);
  if (!screws.length) return out;
  const { cen } = partOf(facets);
  const trisOf = new Map();
  for (let t = 0; t < owner.length; t++) if (eligible.has(owner[t])) (trisOf.get(owner[t]) ?? trisOf.set(owner[t], []).get(owner[t])).push(t);
  const done = new Set();
  for (const screw of screws) {
    const cand = flankMarks(facets, screw, (t) => eligible.has(owner[t]) && !done.has(owner[t]));
    const labels = [];
    for (const [g, tris] of trisOf) {
      if (done.has(g) || tris.length < HELIX.MIN_TRIS) continue;
      let k = 0;
      for (const t of tris) k += cand[t];
      if (k >= 0.9 * tris.length) labels.push(g);
    }
    if (!labels.length) continue;
    // a group is a flank whole or not at all: one the fit trimmed is not. One off BAR (within bar) is a helicoid only
    // when it goes round the axis by itself; else it goes, and the thread is fitted again without it
    let kept = [];
    for (let round = 0; round < 3 && labels.length; round++) {
      kept = fitThread(labels.map((g) => indexed(trisOf.get(g), facets.positions)), screw, { scale: diag, bar }).filter((k) => !k.keep);
      const loose = new Set(kept.filter((k) => !(k.info.dev <= HELIX.BAR * diag) && !wholeTurn(trisOf.get(labels[k.i]), k.info, cen)).map((k) => k.i));
      if (ENV.HELIX_TRACE && loose.size) console.error(JSON.stringify(['knit flank piece off BAR', [...loose].map((i) => labels[i])]));
      if (!loose.size) break;
      for (let i = labels.length - 1; i >= 0; i--) if (loose.has(i)) labels.splice(i, 1);
      kept = [];
    }
    if (!goesRound(kept, (k) => trisOf.get(labels[k.i]), cen)) continue;
    for (const k of kept) { out.set(labels[k.i], { params: k.params, info: k.info }); done.add(labels[k.i]); }
  }
  return out;
}

/**
 * Thread flanks into one group each, after auto-paint. findThreads gives each thread's screw; the triangles on its
 * flanks (flankMarks), connected across dihedral angles under CREASE, are its faces, fitted together (fitThread: one
 * screw, a straight profile each) and kept when every vertex is within `bar` x the diagonal and they go round the
 * axis. A kept face takes a label: the id of a group wholly inside it, else a new one (`fresh`, for the caller to
 * create). What it leaves of a group, when small, joins the neighbouring group it shares most edges with.
 *
 * @param owner      Int32Array group per triangle (-1 unpainted); not changed
 * @param facets     meshCore facets (positions, normals, centroids, areas, count)
 * @param adjacency  Map triangle -> [{neighbor, angle}]
 * @param only       optional Set of the group ids that may give triangles (the studio's: this run's)
 * @returns {{owner: Int32Array, helical: Set<number>, fresh: number[], faces: object[]}}
 */
export function helicalMerge(owner, facets, adjacency, { only = null, bar = HELIX.BAR } = {}) {
  const out = Int32Array.from(owner);
  const P = facets.positions, count = facets.count;
  const may = (t) => out[t] < 0 || !only || only.has(out[t]);
  const result = { owner: out, helical: new Set(), fresh: [], faces: [], bands: [], walls: [] };
  const { screws, diag } = findThreads(facets, out, may);
  if (!screws.length) return result;
  const { cen } = partOf(facets);
  let nextId = 0;
  for (let t = 0; t < count; t++) nextId = Math.max(nextId, out[t] + 1);
  const taken = new Uint8Array(count);
  for (const screw of screws) {
    const tF = Date.now();
    // faces: connected flank triangles, fitted together (one screw, a profile each)
    const cand = flankMarks(facets, screw, (t) => !taken[t] && may(t));
    const comps = components(cand, adjacency, count).filter((c) => c.length >= HELIX.MIN_TRIS);
    const kept = fitThread(comps.map((c) => indexed(c, P)), screw, { scale: diag, bar });
    for (const k of kept) if (k.keep) comps[k.i] = k.keep.map((j) => comps[k.i][j]);
    if (!goesRound(kept, (k) => comps[k.i], cen)) kept.length = 0;
    // grown into what other groups hold of the flank: triangles next to a face with every corner on its helicoid
    // (the paint mixed flank with root into groups no surface fits: the Multiboard tile's small thread)
    for (const k of kept) for (const t of comps[k.i]) taken[t] = 1;
    for (const k of kept) {
      const c = comps[k.i], n0 = c.length;
      for (let i = 0; i < c.length; i++) for (const e of adjacency.get(c[i]) ?? []) {
        const u = e.neighbor;
        if (taken[u] || !may(u) || !(onFace(k.info, [u], P) <= HELIX.GROW * diag) || !facesAlong(k.info, u, P)) continue;
        taken[u] = 1;
        c.push(u);
      }
      if (c.length > n0) { const params = respline(k.info, c, P); if (params) k.params = params; }
    }
    for (const k of joinFlanks(kept, comps, P)) {
      for (const t of k.tris) taken[t] = 1;
      result.faces.push({ tris: k.tris, params: k.params, ...k.info });
    }
    if (ENV.HELIX_DEBUG) console.error('thread', +(screw.pitch * TAU).toFixed(3), screw.point.map((v) => +v.toFixed(2)), 'faces', comps.length, 'kept', result.faces.length, 'secs', (Date.now() - tF) / 1000);
  }
  if (!result.faces.length) return result;

  // labels: a group wholly inside a face lends it its id; else a fresh one
  const sizeOf = new Map();
  for (let t = 0; t < count; t++) if (out[t] >= 0) sizeOf.set(out[t], (sizeOf.get(out[t]) ?? 0) + 1);
  const touched = new Set();
  for (const face of result.faces) {
    const inFace = new Map();
    for (const t of face.tris) if (out[t] >= 0) inFace.set(out[t], (inFace.get(out[t]) ?? 0) + 1);
    let label = -1;
    for (const [g, k] of [...inFace].sort((x, y) => y[1] - x[1])) {
      if (k === sizeOf.get(g) && !result.helical.has(g)) { label = g; break; }
    }
    if (label < 0) { label = nextId++; result.fresh.push(label); }
    for (const g of inFace.keys()) touched.add(g);
    for (const t of face.tris) out[t] = label;
    face.label = label;
    result.helical.add(label);
  }
  // scraps: what a face left of a group, when small, joins a neighbour. A thread face it lies on first (its own
  // helicoid within tolerance): slivers of flank the components missed, at a lens tip, went to the wall beside them,
  // and that wall's corner was then off its plane (the Multiboard tile: 0.33 mm, and none of the edges there built).
  // Else the neighbour it shares most edges with, as before.
  const byLabel = new Map(result.faces.map((f) => [f.label, f]));
  const grown = new Set();
  const rest = new Map();
  for (let t = 0; t < count; t++) if (touched.has(out[t]) && !result.helical.has(out[t])) (rest.get(out[t]) ?? rest.set(out[t], []).get(out[t])).push(t);
  for (const [g, tris] of rest) {
    if (tris.length >= HELIX.MIN_TRIS || tris.length >= 0.25 * sizeOf.get(g)) continue;
    for (const piece of components(Uint8Array.from({ length: count }, (_, t) => (out[t] === g ? 1 : 0)), adjacency, count)) {
      const votes = new Map(), flanks = new Map();
      for (const t of piece) for (const e of adjacency.get(t) ?? []) {
        const h = out[e.neighbor];
        if (h < 0 || h === g) continue;
        const into = result.helical.has(h) ? flanks : votes;
        into.set(h, (into.get(h) ?? 0) + 1);
      }
      let best = -1, n = 0;
      for (const [h, k] of [...flanks].sort((x, y) => y[1] - x[1])) {
        if (onFace(byLabel.get(h), piece, P) <= HELIX.GROW * diag) { best = h; grown.add(h); break; }
      }
      if (best < 0) for (const [h, k] of votes) if (k > n) { best = h; n = k; }
      if (best >= 0) for (const t of piece) out[t] = best;
    }
  }
  // a face that took scraps: its spline again, over all its triangles (the margins were set from the first ones)
  for (const h of grown) {
    const face = byLabel.get(h);
    face.tris = [];
    for (let t = 0; t < count; t++) if (out[t] === h) face.tris.push(t);
    const params = respline(face, face.tris, P);
    if (params) face.params = params;
  }
  result.bands = threadBands(result, out, adjacency, P, diag, () => nextId++);
  threadScraps(result, out, adjacency, P, diag);
  result.walls = wallStrips(result, out, adjacency, P, diag, () => nextId++);
  return result;
}

/**
 * Groups too small to judge (under MIN_TRIS) that touch a flank or a band and lie on it join it: every corner on the
 * flank's helicoid within GROW (as a flank grows), or at the band's radius within SAME. Smallest first, and again
 * while any joins (a scrap may touch the band only through another). A printed thread's
 * crest band, 0.01 mm wide, ends at each end of the screw in a fan of slivers the paint left as
 * groups of one triangle; each would be a face of its own no surface fits, and the export fell to facets.
 */
function threadScraps(result, out, adjacency, P, diag) {
  const byLabel = new Map(result.faces.map((f) => [f.label, f]));
  const bands = new Map((result.bands ?? []).map((b) => [b.label, b.params]));
  const trisOf = new Map();
  for (let t = 0; t < out.length; t++) if (out[t] >= 0) (trisOf.get(out[t]) ?? trisOf.set(out[t], []).get(out[t])).push(t);
  const offBand = (c, tris) => {
    let worst = 0;
    for (const t of tris) for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3, r = sub([P[o], P[o + 1], P[o + 2]], c.axisPoint);
      worst = Math.max(worst, Math.abs(len(sub(r, mul(c.axis, dot(r, c.axis)))) - c.radius));
    }
    return worst;
  };
  for (let joined = true; joined;) {
    joined = false;
    for (const [g, tris] of [...trisOf].sort((x, y) => x[1].length - y[1].length)) {
      if (!trisOf.has(g) || tris.length >= HELIX.MIN_TRIS || byLabel.has(g) || bands.has(g)) continue;
      const touching = new Set();
      for (const t of tris) for (const e of adjacency.get(t) ?? []) { const h = out[e.neighbor]; if (h !== g && (byLabel.has(h) || bands.has(h))) touching.add(h); }
      let best = -1, bestDev = Infinity;
      for (const h of touching) {
        const dev = byLabel.has(h) ? onFace(byLabel.get(h), tris, P) / HELIX.GROW : offBand(bands.get(h), tris) / HELIX.SAME;
        if (dev <= diag && dev < bestDev) { best = h; bestDev = dev; }
      }
      if (best < 0) continue;
      for (const t of tris) out[t] = best;
      if (byLabel.has(best)) byLabel.get(best).tris.push(...tris);
      trisOf.get(best)?.push(...tris);
      trisOf.delete(g);
      joined = true;
    }
  }
}

/**
 * WALL STRIPS: a flat wall a thread's groove crosses is cut into strips (the tile's octagon walls: the groove's root,
 * 11.25 mm out, crosses walls 10.7 mm from the axis on every turn). The paint made each strip a group with a plane of
 * its own, a few microns apart; they are one face. Near each thread (corners within its outer radius and a margin of
 * its axis), groups that are flat (every corner within tolerance of one plane) and on one plane become one group (the
 * largest's label). The export builds the strips as faces on that one plane. Returns [{label, merged: [labels]}].
 */
function wallStrips(result, out, adjacency, P, diag, fresh) {
  const banded = new Set((result.bands ?? []).map((b) => b.label));
  const tol = HELIX.SAME * diag;
  const corner = (t, k) => { const o = t * 9 + k * 3; return [P[o], P[o + 1], P[o + 2]]; };
  const trisOf = new Map();
  for (let t = 0; t < out.length; t++) if (out[t] >= 0 && !result.helical.has(out[t]) && !banded.has(out[t])) (trisOf.get(out[t]) ?? trisOf.set(out[t], []).get(out[t])).push(t);
  // each group's plane, when it is flat: area-weighted normal, offset through the centroid, every corner on it
  const planeOf = new Map();
  const flat = (g) => {
    if (planeOf.has(g)) return planeOf.get(g);
    let n = [0, 0, 0], c = [0, 0, 0], A = 0;
    for (const t of trisOf.get(g)) {
      const [a, b, d] = [0, 1, 2].map((k) => corner(t, k)), w = cross(sub(b, a), sub(d, a)), ar = len(w) / 2;
      n = add(n, w); c = add(c, mul(add(add(a, b), d), ar / 3)); A += ar;
    }
    let pl = null;
    if (A > 0 && len(n) > 0) {
      const u = unit(n), off = dot(u, mul(c, 1 / A));
      let ok = true;
      for (const t of trisOf.get(g)) for (let k = 0; k < 3 && ok; k++) if (Math.abs(dot(u, corner(t, k)) - off) > tol) ok = false;
      if (ok) pl = { n: u, d: off };
    }
    planeOf.set(g, pl);
    return pl;
  };
  const walls = [];
  const screws = new Map();
  for (const f of result.faces) {
    const key = `${f.point.map((v) => v.toFixed(4))}|${f.axis.map((v) => v.toFixed(4))}`;
    const e = screws.get(key) ?? screws.set(key, { axis: f.axis, point: f.point, faces: [] }).get(key);
    e.faces.push(f);
  }
  const used = new Set();
  for (const { axis: a, point: q, faces } of screws.values()) {
    // the thread's reach: its faces' radii and axial span, a margin of a twentieth of the radius round them
    let rmax = 0, z0 = Infinity, z1 = -Infinity;
    for (const f of faces) for (const t of f.tris) for (let k = 0; k < 3; k++) {
      const r = sub(corner(t, k), q), z = dot(r, a);
      rmax = Math.max(rmax, len(sub(r, mul(a, z)))); z0 = Math.min(z0, z); z1 = Math.max(z1, z);
    }
    const margin = 0.05 * rmax;
    const near = (g) => trisOf.get(g).some((t) => [0, 1, 2].every((k) => {
      const r = sub(corner(t, k), q), z = dot(r, a);
      return len(sub(r, mul(a, z))) <= rmax + margin && z >= z0 - margin && z <= z1 + margin;
    }));
    // a group of two or three flat pieces far apart in angle (the paint joined faces across an edge and fitted a torus
    // to them: the tile's side slots) is split into its pieces first, each then a flat group like the rest
    const split = new Set();
    for (const g of [...trisOf.keys()].filter((h) => !used.has(h) && !flat(h) && near(h))) {
      const pieces = flatPieces(trisOf.get(g));
      if (!pieces) continue;
      pieces.sort((x, y) => y.length - x.length);
      pieces.forEach((piece, k) => {
        let label = g;
        if (k) { label = fresh(); result.fresh.push(label); for (const t of piece) out[t] = label; }
        trisOf.set(label, piece);
        planeOf.delete(label);
        split.add(label);
      });
    }
    const cands = [...trisOf.keys()].filter((g) => !used.has(g) && flat(g) && near(g));
    // one plane: normals within 1e-6 of parallel, offsets within the tolerance
    const sets = [];
    for (const g of cands.sort((x, y) => trisOf.get(y).length - trisOf.get(x).length)) {
      const p = planeOf.get(g);
      const hit = sets.find((st) => { const h = planeOf.get(st[0]); return dot(h.n, p.n) > 1 - 1e-6 && Math.abs(h.d - p.d) <= tol; });
      if (hit) hit.push(g); else sets.push([g]);
    }
    for (const st of sets) {
      for (const g of st) used.add(g);
      if (st.length < 2) {
        if (split.has(st[0])) walls.push({ label: st[0], merged: [], params: planeParams(planeOf.get(st[0])) });
        continue;
      }
      const keep = st[0], rest = new Set(st.slice(1));
      for (let t = 0; t < out.length; t++) if (rest.has(out[t])) out[t] = keep;
      // one plane over every strip: the area-weighted mean of theirs
      const all = st.flatMap((g) => trisOf.get(g));
      trisOf.set(keep, all); planeOf.delete(keep);
      for (const g of rest) trisOf.delete(g);
      walls.push({ label: keep, merged: st.slice(1), params: planeParams(flat(keep) ?? planeOf.get(st[0])) });
    }
  }
  // over the whole part: a flat piece that lies on a larger flat face it touches joins it. "On" is measured, not
  // chosen: every corner of the piece within the larger face's own scatter about its least-squares plane (the
  // worst distance of the face's own corners from it). On the Multiboard tile a wall's corner fan of slivers
  // came out 0.125 degrees off the strip beside it by area-weighted normals, yet sat within 3.04 um of the
  // strip's plane, as the strip's own corners do (3.04 um), and one plane through both is no worse (3.02 um)
  const size = (g) => trisOf.get(g)?.length ?? 0;
  const lsq = new Map();
  const leastSquares = (g) => {
    if (lsq.has(g)) return lsq.get(g);
    const vs = new Float64Array(trisOf.get(g).length * 9);
    trisOf.get(g).forEach((t, i) => { for (let k = 0; k < 9; k++) vs[i * 9 + k] = P[t * 9 + k]; });
    const { origin, normal } = fitPlane(vs);
    const pl = { n: normal, d: dot(normal, origin) };
    pl.scatter = 0;
    for (let i = 0; i < vs.length; i += 3) pl.scatter = Math.max(pl.scatter, Math.abs(dot(normal, [vs[i], vs[i + 1], vs[i + 2]]) - pl.d));
    lsq.set(g, pl);
    return pl;
  };
  const took = new Set();
  for (const g of [...trisOf.keys()].sort((x, y) => size(x) - size(y))) {
    if (!trisOf.has(g) || !flat(g)) continue;
    const touching = new Set();
    for (const t of trisOf.get(g)) for (const e of adjacency.get(t) ?? []) { const h = out[e.neighbor]; if (h !== g && trisOf.has(h)) touching.add(h); }
    let best = null;
    for (const h of touching) {
      if (size(h) <= size(g) || !flat(h)) continue;
      const q = leastSquares(h);
      if (trisOf.get(g).some((t) => [0, 1, 2].some((k) => Math.abs(dot(q.n, corner(t, k)) - q.d) > q.scatter))) continue;
      if (!best || size(h) > size(best)) best = h;
    }
    if (best === null) continue;
    for (const t of trisOf.get(g)) out[t] = best;
    trisOf.set(best, trisOf.get(best).concat(trisOf.get(g))); trisOf.delete(g);
    planeOf.delete(best); lsq.delete(best); took.add(best); took.delete(g);
    const w = walls.find((x) => x.label === best);
    if (w) w.merged.push(g, ...(walls.find((x) => x.label === g)?.merged ?? []));
    else walls.push({ label: best, merged: [g], params: null });
    const i = walls.findIndex((x) => x.label === g); if (i >= 0) walls.splice(i, 1);
  }
  // a face that took pieces: its plane the least-squares one through all of its corners
  for (const w of walls) if (took.has(w.label)) w.params = planeParams(leastSquares(w.label));
  return walls;

  function planeParams(pl) { return { origin: mul(pl.n, pl.d), normal: [...pl.n] }; }

  // triangles into planes (each triangle's own, joined where one plane holds both within tol): two or three planes
  // over HELIX.PIECE_ANGLE apart that hold every triangle, as connected pieces; else null
  function flatPieces(tris) {
    const planes = [];
    const at = new Map();
    for (const t of tris) {
      const [A, B, C] = [0, 1, 2].map((k) => corner(t, k)), w = cross(sub(B, A), sub(C, A));
      if (!(len(w) > 0)) continue;
      const n = unit(w);
      let hit = planes.findIndex((pl) => dot(pl.n, n) > Math.cos(1e-3) && [A, B, C].every((x) => Math.abs(dot(pl.n, x) - pl.d) <= tol));
      if (hit < 0) { hit = planes.length; planes.push({ n, d: dot(n, A) }); }
      at.set(t, hit);
      if (planes.length > 3) return null;
    }
    if (planes.length < 2) return null;
    for (let i = 0; i < planes.length; i++) for (let j = i + 1; j < planes.length; j++) {
      if (dot(planes[i].n, planes[j].n) > Math.cos(HELIX.PIECE_ANGLE * Math.PI / 180)) return null;
    }
    const pieces = [];
    for (let k = 0; k < planes.length; k++) {
      const mark = new Uint8Array(out.length);
      for (const t of tris) if (at.get(t) === k) mark[t] = 1;
      for (const piece of components(mark, adjacency, out.length)) pieces.push(piece);
    }
    // degenerate triangles (no plane) go with the first piece
    const placed = new Set(pieces.flat());
    for (const t of tris) if (!placed.has(t)) pieces[0].push(t);
    return pieces;
  }
}

/**
 * BANDS: beside a thread, the triangles of a group that lie at one radius from its axis (every corner, a radial
 * normal) are its root or crest, a cylinder on the thread's own axis. The paint joined root and crest into one group
 * (no surface fits both: a cone of half a degree came out) and fitted narrow bands with tilted axes. A group's bands
 * are split from it (the largest keeps its label, a fresh one for each other connected piece) and each gets that
 * cylinder, exact. Returns [{label, params: cylinder}]; fresh labels go into result.fresh.
 */
function threadBands(result, out, adjacency, P, diag, fresh) {
  const tol = HELIX.SAME * diag;
  const corner = (t, k) => { const o = t * 9 + k * 3; return [P[o], P[o + 1], P[o + 2]]; };
  const bands = [];
  const screws = new Map();
  for (const f of result.faces) {
    const key = `${f.point.map((v) => v.toFixed(4))}|${f.axis.map((v) => v.toFixed(4))}`;
    (screws.get(key) ?? screws.set(key, { axis: f.axis, point: f.point, faces: [] }).get(key)).faces.push(f);
  }
  const done = new Set();
  for (const { axis: a, point: q, faces } of screws.values()) {
    const radius = (x) => { const r = sub(x, q); return len(sub(r, mul(a, dot(r, a)))); };
    // a band goes round the axis: its normals turn. A flat wall near its nearest point to the axis has corners at
    // one radius and a radial normal too (the tile's octagon walls, 10.70 mm from a crest of 10.72: five slivers)
    const turns = (piece) => {
      const ns = piece.map((t) => { const [A, B, C] = [0, 1, 2].map((k) => corner(t, k)); return unit(cross(sub(B, A), sub(C, A))); });
      const m = unit(ns.reduce((acc, n) => add(acc, n), [0, 0, 0]));
      return ns.some((n) => dot(n, m) < Math.cos(HELIX.BAND_TURN * Math.PI / 180));
    };
    // the groups beside this thread's faces
    const beside = new Set();
    for (const f of faces) for (const t of f.tris) for (const e of adjacency.get(t) ?? []) {
      const g = out[e.neighbor];
      if (g >= 0 && !result.helical.has(g) && !done.has(g)) beside.add(g);
    }
    if (!beside.size) continue;
    const trisOf = new Map([...beside].map((g) => [g, []]));
    for (let t = 0; t < out.length; t++) trisOf.get(out[t])?.push(t);
    for (const [g, tris] of trisOf) {
      done.add(g);
      // each triangle at one radius with a radial normal: its radius, else null
      const at = tris.map((t) => {
        const rs = [0, 1, 2].map((k) => radius(corner(t, k)));
        if (Math.max(...rs) - Math.min(...rs) > tol) return null;
        const [A, B, C] = [0, 1, 2].map((k) => corner(t, k));
        const n = cross(sub(B, A), sub(C, A)), nl = len(n);
        if (!(nl > 0)) return null;
        const c = mul(add(add(A, B), C), 1 / 3), r = sub(c, q), rad = sub(r, mul(a, dot(r, a))), rl = len(rad);
        return Math.abs(dot(n, rad)) >= 0.98 * nl * rl ? (rs[0] + rs[1] + rs[2]) / 3 : null;
      });
      // radii into clusters (sorted, a gap over tol starts the next)
      const order = tris.map((_, i) => i).filter((i) => at[i] !== null).sort((x, y) => at[x] - at[y]);
      const clusters = [];
      for (const i of order) {
        const last = clusters[clusters.length - 1];
        if (last && at[i] - at[last[last.length - 1]] <= tol) last.push(i); else clusters.push([i]);
      }
      const pieces = [];
      for (const cl of clusters) {
        if (cl.length < 3) continue;
        const mark = new Uint8Array(out.length);
        for (const i of cl) mark[tris[i]] = 1;
        const rad = cl.reduce((acc, i) => acc + at[i], 0) / cl.length;
        for (const piece of components(mark, adjacency, out.length)) if (piece.length >= 3 && turns(piece)) pieces.push({ piece, rad });
      }
      if (!pieces.length) continue;
      pieces.sort((x, y) => y.piece.length - x.piece.length);
      // the group keeps its label for its largest band when its bands are all of it, else for the rest
      const covered = pieces.reduce((acc, x) => acc + x.piece.length, 0) === tris.length;
      const keep = covered ? 0 : -1;
      pieces.forEach(({ piece, rad }, k) => {
        let label = g;
        if (k !== keep) { label = fresh(); result.fresh.push(label); for (const t of piece) out[t] = label; }
        bands.push({ label, params: { axis: [...a], axisPoint: [...q], radius: rad }, screw: a });
      });
    }
  }
  // bands of one cylinder that touch are one face (two faces on one surface meet at an edge no kernel can place)
  const idx = new Map(bands.map((b, i) => [b.label, i]));
  const parent = bands.map((_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  for (let t = 0; t < out.length; t++) {
    const i = idx.get(out[t]);
    if (i === undefined) continue;
    for (const e of adjacency.get(t) ?? []) {
      const j = idx.get(out[e.neighbor]);
      if (j === undefined || j === i || bands[i].screw !== bands[j].screw) continue;
      if (Math.abs(bands[i].params.radius - bands[j].params.radius) <= tol) parent[find(i)] = find(j);
    }
  }
  const sets = new Map();
  bands.forEach((_, i) => (sets.get(find(i)) ?? sets.set(find(i), []).get(find(i))).push(i));
  const merged = [];
  const gone = new Set();
  for (const members of sets.values()) {
    // an old label first (the studio's group), else the first; the radius weighted by the members' triangles
    const head = members.find((i) => !result.fresh.includes(bands[i].label)) ?? members[0];
    const label = bands[head].label;
    for (const i of members) if (i !== head) gone.add(bands[i].label);
    merged.push({ label, params: { ...bands[head].params, radius: members.reduce((acc, i) => acc + bands[i].params.radius, 0) / members.length } });
  }
  if (gone.size) {
    const to = new Map();
    for (const members of sets.values()) {
      const head = members.find((i) => !result.fresh.includes(bands[i].label)) ?? members[0];
      for (const i of members) to.set(bands[i].label, bands[head].label);
    }
    for (let t = 0; t < out.length; t++) if (gone.has(out[t])) out[t] = to.get(out[t]);
    result.fresh = result.fresh.filter((l) => !gone.has(l));
  }
  return merged;
}

/**
 * A thread face's B-spline over the triangles `tris` (indices into the soup P): their angles unwrapped, then moved
 * onto the turn of the face's profile line (unwrapping starts on any branch). face: {axis, point, pitch, profile}.
 */
function respline(face, tris, P) {
  const m = indexed(tris, P);
  const screw = { axis: face.axis, point: face.point, pitch: face.pitch };
  const phi = unwrapAngles(m.V, m.T, screw).phi;
  const { R, Z } = unscrew(m.V, screw, phi), { m: lm, d: ld } = face.profile;
  let mean = 0;
  for (let i = 0; i < R.length; i++) mean += (lm[0] * R[i] + lm[1] * Z[i] - ld) / R.length;
  const turn = Math.round(mean / (lm[1] * face.pitch * TAU));
  if (Number.isFinite(turn)) for (let i = 0; i < phi.length; i++) phi[i] += TAU * turn;
  return helicoidSpline(m.V, { screw, line: face.profile, phi });
}

/**
 * Faces of one flank (fitThread's info.flank, one line) that touch (share a mesh edge: two corners) as one face: two
 * faces on one surface meet at an edge no kernel can place. kept: fitThread's result over comps (triangle lists).
 * Returns [{tris, params, info}].
 */
function joinFlanks(kept, comps, P) {
  const key = (t, k) => { const o = t * 9 + k * 3; return `${P[o]},${P[o + 1]},${P[o + 2]}`; };
  const parent = kept.map((_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  const byFlank = new Map();
  kept.forEach((k, i) => { if (k.info.flank >= 0) (byFlank.get(k.info.flank) ?? byFlank.set(k.info.flank, []).get(k.info.flank)).push(i); });
  for (const list of byFlank.values()) {
    if (list.length < 2) continue;
    const owners = new Map();                 // corner -> the faces of this flank that have it
    for (const i of list) for (const t of comps[kept[i].i]) for (let k = 0; k < 3; k++) {
      const c = key(t, k), o = owners.get(c) ?? owners.set(c, new Set()).get(c);
      o.add(i);
    }
    const shared = new Map();
    for (const o of owners.values()) {
      if (o.size < 2) continue;
      const l = [...o];
      for (let a = 0; a < l.length; a++) for (let b = a + 1; b < l.length; b++) {
        const pk = `${Math.min(l[a], l[b])}|${Math.max(l[a], l[b])}`;
        shared.set(pk, (shared.get(pk) ?? 0) + 1);
      }
    }
    for (const [pk, n] of shared) if (n >= 2) { const [a, b] = pk.split('|').map(Number); parent[find(a)] = find(b); }
  }
  const groups = new Map();
  kept.forEach((_, i) => (groups.get(find(i)) ?? groups.set(find(i), []).get(find(i))).push(i));
  const out = [];
  for (const members of groups.values()) {
    if (members.length === 1) { const k = kept[members[0]]; out.push({ tris: comps[k.i], params: k.params, info: k.info }); continue; }
    const tris = members.flatMap((i) => comps[kept[i].i]);
    const lead = members.reduce((a, i) => (comps[kept[i].i].length > comps[kept[a].i].length ? i : a), members[0]);
    const info = { ...kept[lead].info, dev: Math.max(...members.map((i) => kept[i].info.dev)) };
    const params = respline(info, tris, P);
    if (!params) { for (const i of members) { const k = kept[i]; out.push({ tris: comps[k.i], params: k.params, info: k.info }); } continue; }
    out.push({ tris, params, info });
  }
  return out;
}

/** Largest distance (in the axial half-plane) of the triangles' corners from a thread face's profile line. */
export function onFace(face, tris, P) {
  if (!face?.profile) return Infinity;
  const { axis: a, point: q, pitch: p, profile: { m, d } } = face;
  const [e1, e2] = frame(a);
  const lead = p * TAU;
  let worst = 0;
  for (const t of tris) for (let k = 0; k < 3; k++) {
    const o = t * 9 + k * 3, r = sub([P[o], P[o + 1], P[o + 2]], q), z = dot(r, a);
    const rr = sub(r, mul(a, z));
    const w = z - p * Math.atan2(dot(rr, e2), dot(rr, e1));
    // the turn this point is on: whichever brings it nearest the line
    const res = m[0] * len(rr) + m[1] * w - d;
    const step = m[1] * lead;
    const near = Math.abs(step) > 1e-12 ? res - step * Math.round(res / step) : res;
    worst = Math.max(worst, Math.abs(near));
  }
  return worst;
}

/**
 * Whether triangle t faces as a thread face's helicoid does at its centroid (within HELIX.FACING degrees, either
 * side). The helicoid m0 r + m1 (z - p phi) = d has the gradient m0 e_r + m1 (a - p e_phi / r). A sliver of a wall
 * along its edge with a flank has its corners on both: its normal tells which it is.
 */
export function facesAngle(face, t, P) { return facesAlong(face, t, P, true); }
function facesAlong(face, t, P, angle = false) {
  const { axis: a, point: q, pitch: p, profile: { m } } = face;
  const c = [0, 1, 2].map((k) => { const o = t * 9 + k * 3; return [P[o], P[o + 1], P[o + 2]]; });
  const w = cross(sub(c[1], c[0]), sub(c[2], c[0])), n = unit(w);
  // a needle (height under a hundredth of its longest side) has no normal worth the name: its corners decide
  const long = Math.max(len(sub(c[1], c[0])), len(sub(c[2], c[1])), len(sub(c[0], c[2])));
  if (len(w) < 0.01 * long * long) return angle ? 0 : true;
  const x = mul(add(add(c[0], c[1]), c[2]), 1 / 3), r = sub(x, q), rr = sub(r, mul(a, dot(r, a))), rl = len(rr);
  if (!(rl > 0)) return false;
  const er = mul(rr, 1 / rl), ephi = cross(a, er);
  const g = unit(add(add(mul(er, m[0]), mul(a, m[1])), mul(ephi, -m[1] * p / rl)));
  if (angle) return Math.acos(Math.min(1, Math.abs(dot(n, g)))) * 180 / Math.PI;
  return Math.abs(dot(n, g)) >= Math.cos(HELIX.FACING * Math.PI / 180);
}

/** Connected pieces of the marked triangles across dihedral angles under CREASE. */
function components(mark, adjacency, count) {
  const seen = new Uint8Array(count), comps = [];
  for (let s = 0; s < count; s++) {
    if (!mark[s] || seen[s]) continue;
    const comp = [s];
    seen[s] = 1;
    for (let i = 0; i < comp.length; i++) for (const e of adjacency.get(comp[i]) ?? []) {
      const u = e.neighbor;
      if (mark[u] && !seen[u] && e.angle < HELIX.CREASE) { seen[u] = 1; comp.push(u); }
    }
    comps.push(comp);
  }
  return comps;
}

/** Triangle soup (facets.positions) of some triangles as an indexed mesh, welded on exact position. */
function indexed(tris, P) {
  const ids = new Map(), V = [], T = [];
  for (const t of tris) {
    const tri = [];
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3, key = `${P[o]},${P[o + 1]},${P[o + 2]}`;
      let id = ids.get(key);
      if (id === undefined) { id = V.length; ids.set(key, id); V.push([P[o], P[o + 1], P[o + 2]]); }
      tri.push(id);
    }
    T.push(tri);
  }
  return { V, T, vid: ids };
}
