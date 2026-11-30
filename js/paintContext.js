/**
 * paintContext.js — what auto-paint's passes share about one mesh: its facets and adjacency, the part's scale, the
 * fits made on it so far, and the tests every pass asks ("does this surface hold these facets?").
 *
 * Auto-paint (js/autoPaint.js) fits the same facets again and again: a fill's region when it is trimmed, a group when
 * it is typed, refined and joined. A fit depends on nothing but its type and its facets, so each is made once
 * (fitAs, classify) and kept for the run. Facet lists are always sorted before they are fitted: a fit's sums run in
 * that order, and the same facets in another order can land a hair either side of a threshold.
 *
 * A surface is {type, params, distance(q), normal(q)}: gaussMap's params with regionGrow.surfaceEval's evaluators.
 * A fit is {type, params, residual, relResidual, surface}.
 */

import { fitRegionAs, classifyRegion } from './gaussMap.js';
import { surfaceEval, meshStepAngle, LOWPOLY_STEP, creaseComponent } from './regionGrow.js';
import { creaseRing } from './seedFeatures.js';

/** Simplest first: the order types are tried in. */
export const TYPES = ['plane', 'cylinder', 'cone', 'sphere', 'torus'];
export const RANK = { plane: 0, cylinder: 1, cone: 2, sphere: 3, torus: 4 };
/** Degrees of freedom of each type. */
export const DOF = { plane: 3, cylinder: 5, cone: 6, sphere: 4, torus: 7 };

/** Up to this (x the diagonal) a group is on its surface: the export's preflight bar, and the default tolerance. */
export const PREFLIGHT_DEV = 1e-5;
/** Past this a group is likely wrong (the export check's doubt bar). */
export const DOUBT_DEV = 1e-3;
/** The most a tolerance may be (x the diagonal): past it a surface holds what it should not. */
export const MAX_TOL = 1e-2;
/** The bar past which a group is likely wrong, for a part on its surface up to `onRel`. */
export const doubtRel = (onRel) => Math.max(DOUBT_DEV, 2 * onRel);

const DEG = Math.PI / 180;

/** A surface of `type` with `params`, with its distance and normal; null when it has none. */
export function surfaceOf(type, params) {
  const ev = params && surfaceEval(type, params);
  return ev ? { type, params, distance: ev.distance, normal: ev.normal } : null;
}

/** A sorted copy of a list or set of facets, as an Int32Array. */
export function sortedTris(tris) {
  const out = Int32Array.from(tris);
  out.sort();
  return out;
}

/**
 * The context for a prepared mesh (paintCore.preparePaintPositions: {facets, adjacency}). `onRel` is the tolerance,
 * x the diagonal: a group is exact, on its surface, when every vertex is within it. `tol` (model units), when given,
 * sets it instead, as untessellator-rs's --tol does: never under PREFLIGHT_DEV x the diagonal.
 */
export function paintContext({ facets, adjacency }, { onRel = PREFLIGHT_DEV, tol = null } = {}) {
  const n = facets.count;
  const P = facets.positions, C = facets.centroids, N = facets.normals, A = facets.areas;
  const degenerate = facets.degenerate;
  const adj = new Array(n);
  for (let t = 0; t < n; t++) adj[t] = adjacency.get(t) ?? [];

  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n * 9; i += 3) {
    for (let k = 0; k < 3; k++) {
      if (P[i + k] < lo[k]) lo[k] = P[i + k];
      if (P[i + k] > hi[k]) hi[k] = P[i + k];
    }
  }
  const diagonal = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  if (tol > 0) onRel = Math.max(PREFLIGHT_DEV, tol / diagonal);
  const sizes = Array.from(A, (a) => Math.sqrt(Math.max(a, 0))).sort((a, b) => a - b);
  const medianSize = sizes[n >> 1] > 0 ? sizes[n >> 1] : 1;
  const stepAngle = meshStepAngle(adjacency);

  // each corner's vertex, by exact position: a group's distinct vertices are what its deviation is measured on
  const vid = new Int32Array(n * 3);
  const ids = new Map();
  for (let t = 0; t < n; t++) {
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      const key = `${P[o]},${P[o + 1]},${P[o + 2]}`;
      let v = ids.get(key);
      if (v === undefined) { v = ids.size; ids.set(key, v); }
      vid[t * 3 + k] = v;
    }
  }
  const vertexCount = ids.size;
  const stamp = new Int32Array(vertexCount);
  let stampNow = 0;
  const nextStamp = () => {
    if (++stampNow > 0x7ffffff0) { stamp.fill(0); stampNow = 1; }
    return stampNow;
  };

  const corner = (t, k) => { const o = t * 9 + k * 3; return [P[o], P[o + 1], P[o + 2]]; };
  const centroid = (t) => [C[t * 3], C[t * 3 + 1], C[t * 3 + 2]];
  const normal = (t) => [N[t * 3], N[t * 3 + 1], N[t * 3 + 2]];

  // growth's tolerances and crease barriers (regionGrow.lowPolyDefaults, creaseTableFor)
  const lowPoly = stepAngle >= LOWPOLY_STEP;
  const tolD = (lowPoly ? 0.75 : 0.5) * medianSize;
  const cosTol = Math.cos((lowPoly ? Math.max(15, 1.5 * stepAngle) : 15) * DEG);
  const creaseFor = (type) => {
    if (type === 'plane') return 2;
    if (!lowPoly) return type === 'torus' ? 45 : 30;
    return type === 'torus' ? Math.min(80, Math.max(45, 2 * stepAngle)) : Math.min(80, Math.max(30, 2 * stepAngle));
  };

  // ── the fits made so far ──────────────────────────────────────────────────────────────────────────────────────
  const fitCache = new Map(), classCache = new Map();
  const keyOf = (prefix, tris) => {
    let h1 = 0x811c9dc5, h2 = 0x01000193;
    for (let i = 0; i < tris.length; i++) {
      h1 = Math.imul(h1 ^ tris[i], 0x01000193);
      h2 = Math.imul(h2 + tris[i], 0x5bd1e995) ^ (h2 >>> 15);
    }
    return `${prefix}:${tris.length}:${h1 >>> 0}:${h2 >>> 0}`;
  };
  const same = (a, b) => {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  };
  const cached = (cache, key, tris, make) => {
    const list = cache.get(key);
    if (list) for (const e of list) if (same(e.tris, tris)) return e.value;
    const value = make();
    const entry = { tris: Int32Array.from(tris), value };
    if (list) list.push(entry); else cache.set(key, [entry]);
    return value;
  };
  const asFit = (r) => {
    if (!r || !r.params || r.degenerate || !TYPES.includes(r.type)) return null;
    const surface = surfaceOf(r.type, r.params);
    return surface ? { type: r.type, params: r.params, residual: r.residual, relResidual: r.relResidual, surface } : null;
  };

  const ctx = {
    facets, adjacency, adj, count: n, P, C, N, A, degenerate, diagonal, medianSize, stepAngle, onRel,
    vid, vertexCount, corner, centroid, normal, tolD, cosTol, creaseFor,

    /** The tolerance in model units. */
    exact: () => ctx.onRel * diagonal,

    /** `tris` (sorted) fitted as `type`; null when it cannot be. */
    fitAs(type, tris) {
      return cached(fitCache, keyOf(type, tris), tris, () => asFit(fitRegionAs(type, tris, facets)));
    },

    /** The simplest primitive explaining `tris` (sorted), gaussMap.classifyRegion's; null when freeform. */
    classify(tris) {
      return cached(classCache, keyOf('class', tris), tris, () => {
        const r = classifyRegion(tris, facets);
        return r.type === 'nurbs' ? null : asFit(r);
      });
    },

    /** Distances of the distinct vertices of `tris` from `s`, in order of first appearance. */
    vertexDistances(tris, s) {
      const mark = nextStamp(), out = [];
      for (const t of tris) {
        for (let k = 0; k < 3; k++) {
          const v = vid[t * 3 + k];
          if (stamp[v] === mark) continue;
          stamp[v] = mark;
          out.push(Math.abs(s.distance(corner(t, k))));
        }
      }
      return out;
    },

    /** Largest distance of the vertices of `tris` from `s`, stopping early past `limit`. */
    worstDistance(tris, s, limit = Infinity) {
      let worst = 0;
      for (const t of tris) {
        for (let k = 0; k < 3; k++) {
          const d = Math.abs(s.distance(corner(t, k)));
          if (d > worst) worst = d;
          if (worst > limit) return worst;
        }
      }
      return worst;
    },

    /** Every facet of `tris` faces as `s` does there, within growth's angle tolerance (or `cos`). */
    facesAlong(tris, s, cos = cosTol) {
      for (const t of tris) {
        if (degenerate[t]) continue;
        const m = s.normal(centroid(t));
        if (Math.abs(N[t * 3] * m[0] + N[t * 3 + 1] * m[1] + N[t * 3 + 2] * m[2]) < cos) return false;
      }
      return true;
    },

    /** `s` holds `tris`: every vertex within `tol`, every facet facing along it. */
    holds(tris, s, tol) {
      return ctx.worstDistance(tris, s, tol) <= tol && ctx.facesAlong(tris, s);
    },

    /** A given surface as the fit of `tris`, with its largest deviation: {fit, maxDeviation}. */
    fitOn(tris, s) {
      const d = ctx.vertexDistances(tris, s);
      let max = 0, ss = 0;
      for (const x of d) { if (x > max) max = x; ss += x * x; }
      const residual = Math.sqrt(ss / Math.max(d.length, 1));
      return { fit: { type: s.type, params: s.params, residual, relResidual: residual / diagonal, surface: s }, maxDeviation: max };
    },

    /** Total area of `tris`. */
    area(tris) {
      let a = 0;
      for (const t of tris) a += A[t];
      return a;
    },

    /** Facets joined to `seed` through `allowed` (a Set) across edges below `crease`. */
    creaseComponent: (seed, allowed, crease) => creaseComponent(seed, allowed, adjacency, crease),

    /** Up to `want` facets round `seed`, breadth first, never across `crease` or into taken facets. */
    neighbourhood(seed, taken, want, crease) {
      const out = new Set([seed]);
      const queue = [seed];
      for (let qi = 0; qi < queue.length && out.size < want; qi++) {
        for (const e of adj[queue[qi]]) {
          if (taken[e.neighbor] || out.has(e.neighbor) || e.angle >= crease) continue;
          out.add(e.neighbor);
          queue.push(e.neighbor);
          if (out.size >= want) break;
        }
      }
      return out;
    },

    /** Layered ring round `seed`, each layer in index order, at most `want` facets (seedFeatures.creaseRing). */
    creaseRing: (seed, want, crease, taken = null) => creaseRing(seed, adjacency, want, crease, taken),

    /** The piece of `region` joined to `seed` across edges below `crease`; the largest piece without the seed. */
    connectedPiece(seed, region, crease) {
      if (region.has(seed)) return creaseComponent(seed, region, adjacency, crease);
      const seen = new Set();
      let best = new Set();
      for (const t of sortedTris(region)) {
        if (seen.has(t)) continue;
        const piece = creaseComponent(t, region, adjacency, crease);
        for (const u of piece) seen.add(u);
        if (piece.size > best.size) best = piece;
      }
      return best;
    },
  };
  return ctx;
}

/** Union-find root, with path compression. */
export function findRoot(parent, i) {
  let r = i;
  while (parent[r] !== r) r = parent[r];
  while (parent[i] !== r) { const next = parent[i]; parent[i] = r; i = next; }
  return r;
}

/** Groups with no facets dropped, the rest renumbered, `owner` following. */
export function renumber(groups, owner) {
  const out = groups.filter((g) => g.tris.length);
  out.forEach((g, id) => {
    g.id = id;
    for (const t of g.tris) owner[t] = id;
  });
  return out;
}
