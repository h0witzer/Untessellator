/**
 * paintCore.js — the fill itself, with no model runtime attached.
 *
 * Everything the studio's fill does, taking the model as a `runner(features, n)` function, so the
 * same code runs in the browser (js/paintTool.js wraps onnxruntime-web around it) and in Node
 * (test/autoSeed.mjs wraps onnxruntime-node), and what the harness measures is what ships.
 *
 * Methods for one fill:
 *   plain      paintFrom from the seed, no model (the type must be given, or the model is still
 *              asked for the type on auto)
 *   model      the model's proposed region, grown and refit by paintFrom
 *   hyp        the model's SURFACE HYPOTHESIS grows a region first, then paintFrom takes over
 *   veto       paintFrom with an adaptive angle tolerance and a membership veto
 *   hyp+veto   both
 */

import { buildFacets, buildAdjacency, dot } from './meshCore.js';
import { paintFrom, surfaceEval, creaseFor, creaseComponent, creaseTableFor, surfaceCross, surfacePredicts,
         partDiagonal, EXACT_TYPE_BAR, lowPolyDefaults } from './regionGrow.js';
import { fitRegionAs, classifyRegion } from './gaussMap.js';
import { attachCurvature } from './curvature.js';
import { buildFeatures, proposeRegion, surfaceHypothesis, fitterFor, patchNeighbours } from './seedNet.js';
import { refineFeatures } from './refineFeatures.js';
import { cutFrom } from './cutFill.js';
import { attachEdgeGraph } from './edgeGraph.js';

/** The crease barrier for a region with no analytic type (the model's own region). */
export const FREEFORM_CREASE = 30;

/** Primitive complexity, simplest first: the order classifyRegion prefers. */
export const ORDER_RANK = { plane: 0, cylinder: 1, cone: 2, sphere: 3, torus: 4 };

const DEG = Math.PI / 180;
const COS15 = Math.cos(15 * DEG);

/**
 * Facets, adjacency and curvature from flat non-indexed positions (9 per triangle). Done once per
 * mesh: adjacency is the expensive part.
 */
export function preparePaintPositions(positions) {
  const P = positions instanceof Float64Array ? positions : Float64Array.from(positions);
  const facets = buildFacets(P);
  const adjacency = buildAdjacency(P, facets);
  attachCurvature(P, facets);   // the torus fitter uses it
  const sizes = [];
  for (let t = 0; t < facets.count; t++) sizes.push(Math.sqrt(Math.max(facets.areas[t], 0)));
  sizes.sort((a, b) => a - b);
  return { facets, adjacency, tolD: 0.5 * (sizes[sizes.length >> 1] || 1) };
}

// typeFinalGroup's exactness bar and the part diagonal live in regionGrow.js (growth crosses creases
// with the same bar: surfaceCross) and are re-exported here.
export { EXACT_TYPE_BAR };

/** Largest distance of the vertices of `tris` from a surface, and how many distinct vertices there are. */
export function vertexDeviation(tris, facets, type, params) {
  const ev = surfaceEval(type, params);
  if (!ev) return { d: Infinity, n: 0 };
  const P = facets.positions;
  const seen = new Set();
  let d = 0;
  for (const t of tris) {
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      const key = P[o] + '_' + P[o + 1] + '_' + P[o + 2];
      if (seen.has(key)) continue;
      seen.add(key);
      d = Math.max(d, Math.abs(ev.distance([P[o], P[o + 1], P[o + 2]])));
    }
  }
  return { d, n: seen.size };
}

/**
 * The median distance of the distinct vertices of `tris` from a surface, and how many there are: the least-median
 * exactness test (half the vertices may be off: a neighbour's, or off by float error along face edges).
 */
export function medianDeviation(tris, facets, type, params) {
  const ev = surfaceEval(type, params);
  if (!ev) return { d: Infinity, n: 0 };
  const P = facets.positions;
  const seen = new Set(), d = [];
  for (const t of tris) for (let k = 0; k < 3; k++) {
    const o = t * 9 + k * 3, key = P[o] + '_' + P[o + 1] + '_' + P[o + 2];
    if (seen.has(key)) continue;
    seen.add(key);
    d.push(Math.abs(ev.distance([P[o], P[o + 1], P[o + 2]])));
  }
  if (!d.length) return { d: Infinity, n: 0 };
  d.sort((a, b) => a - b);
  return { d: d[(d.length - 1) >> 1], n: d.length };
}

/** The curved primitives: none can be fitted on fewer than three facets. */
const CURVED = new Set(['cylinder', 'cone', 'sphere', 'torus']);
/** The seed model's swept classes read as the analytic types they can be, simplest first. */
const MODEL_FAMILY = { extrusion: ['cylinder'], revolution: ['cylinder', 'cone', 'sphere', 'torus'] };

/** Degrees of freedom of each primitive: an exact fit is evidence only on several times as many vertices. */
const DOF = { plane: 3, cylinder: 5, cone: 6, sphere: 4, torus: 7 };

/**
 * The type a FINISHED group exports with. A fill picks its type on the model's first patch, before
 * the group has grown, and keeps it: on the Onshape set, whole pure groups that a plane fits to 1e-9 of
 * the diagonal had been painted as tori, cones or cylinders. next.BREP.io's cascade (plane, cylinder,
 * cone, sphere, torus: the first that fits) gets those right.
 *
 * classifyRegion on the final group is the better typer on PURE groups (98% right on the Onshape set,
 * 92-95% on OCCT/NURBS/gmsh meshes) but not on impure ones, where re-typing every group hurt game
 * meshes (memory: surface-scorecard). What tells them apart without the truth: a pure group of a CAD
 * tessellation has its vertices ON its surface, an impure one has no surface that fits it exactly. So
 * the classifier's type replaces the painted one only when it fits every vertex within `bar` x the part
 * diagonal, on at least `support` x its degrees of freedom distinct vertices (stl2step's peel uses 3x).
 * Without that, a low-poly group is fitted "exactly" by any type with enough parameters: on the game
 * meshes 89 right cylinders of 7-10 vertices became tori, spheres and cones. Otherwise the painted type
 * stays. An untyped group (the fill
 * found no analytic surface) takes the classifier's type, or a plane through 1-2 facets within
 * `looseTol` x the diagonal; so does a group of 1-2 facets painted a curved type it cannot be fitted as.
 *
 * @returns {{type: string|null, changed: boolean, exact: boolean}}
 */
export function typeFinalGroup(tris, facets, painted, { bar = EXACT_TYPE_BAR, looseTol = 5e-4, support = 3, cls = null } = {}) {
  const set = tris instanceof Set ? tris : new Set(tris);
  const diag = partDiagonal(facets);
  const keep = { type: painted ?? null, changed: false, exact: false };
  if (set.size < 3) {
    // a curved painted type cannot be fitted on fewer than three triangles (gaussMap.fitRegionAs): kept, it left the
    // group with no surface and its neighbors open (the Base's one-triangle slivers), so it counts as none here
    if ((painted && !CURVED.has(painted)) || !set.size) return keep;
    const plane = fitRegionAs('plane', set, facets);
    return plane.params && vertexDeviation(set, facets, 'plane', plane.params).d <= looseTol * diag
      ? { type: 'plane', changed: true, exact: false } : keep;
  }
  // `cls`: a classifyRegion result for this same group, when the caller already has one (groupType.js)
  const c = cls ?? classifyRegion(set, facets);
  if (!(c.type in ORDER_RANK)) return keep;
  if (!painted) return { type: c.type, changed: true, exact: false };
  if (c.type === painted) return keep;
  const { d, n } = vertexDeviation(set, facets, c.type, c.params);
  return d <= bar * diag && n >= support * DOF[c.type]
    ? { type: c.type, changed: true, exact: true } : keep;
}

/** The part diagonal typeFinalGroup measures exactness against (cached per facets object). */
export { partDiagonal };

/** simplestExactType's bar, x the part diagonal: the export check's "on its surface" (deviation view's 1e-5). */
export const SIMPLEST_EXACT_BAR = 1e-5;

/** The primitives, simplest first. */
const SIMPLEST_FIRST = Object.keys(ORDER_RANK).sort((a, b) => ORDER_RANK[a] - ORDER_RANK[b]);

/**
 * SIMPLEST EXACT TYPE. A finished curved group takes the simplest type whose fit holds it exactly: every vertex
 * within `bar` x the part diagonal, and every facet facing along the surface (within growth's angle tolerance,
 * widened on low-poly meshes as lowPolyDefaults does). Only simpler types than the group's own are tried, so a group
 * never gains parameters; a group no simpler type holds keeps its type. As in typeFinalGroup, an exact fit counts
 * only on `support` x the type's degrees of freedom distinct vertices: on fewer, a cylinder holds a 5-facet sliver
 * of anything (00003043_030: seven such slivers retyped cone -> cylinder took the export from analytic to hybrid).
 *
 * Why: on the Onshape gallery set most "face types differ" misses were pure groups typed one step too complex: whole
 * cylinders painted as cones (00000378_011: 40 of them), a cylinder as a cone beside its siblings, a stray torus.
 * typeFinalGroup only retypes to classifyRegion's single choice, and only within 1e-6, so a cone fit that matches a
 * cylinder's residual keeps the cone. Taken from untessellator-rs (refine::simplest_types, MIT OR Apache-2.0), where it
 * runs on every finished group.
 *
 * @returns {string|null} the simpler type, or null to keep `type`
 */
export function simplestExactType(tris, facets, type, adjacency, { bar = SIMPLEST_EXACT_BAR, support = 3 } = {}) {
  const own = ORDER_RANK[type];
  const set = tris instanceof Set ? tris : new Set(tris);
  if (!(own > 0) || set.size < 3) return null;
  const tol = bar * partDiagonal(facets);
  const cosTol = Math.cos((lowPolyDefaults(adjacency).angleTol ?? 15) * DEG);
  const vertices = distinctVertices(set, facets);
  for (const k of SIMPLEST_FIRST) {
    if (ORDER_RANK[k] >= own) break;
    if (vertices < support * DOF[k]) continue;
    const fit = fitRegionAs(k, set, facets);
    if (fit.params && holdsExactly(set, facets, k, fit.params, tol, cosTol)) return k;
  }
  return null;
}

/** How many distinct vertices `tris` has (by exact position, as vertexDeviation counts them). */
function distinctVertices(tris, facets) {
  const P = facets.positions, seen = new Set();
  for (const t of tris) for (let k = 0; k < 3; k++) { const o = t * 9 + k * 3; seen.add(P[o] + '_' + P[o + 1] + '_' + P[o + 2]); }
  return seen.size;
}

/** Every vertex of `tris` within `tol` of the surface, and every facet's normal within acos(cosTol) of it. */
function holdsExactly(tris, facets, type, params, tol, cosTol) {
  const ev = surfaceEval(type, params);
  if (!ev) return false;
  const P = facets.positions, N = facets.normals, C = facets.centroids, D = facets.degenerate;
  for (const t of tris) {
    if (!D[t]) {
      const c = [C[3 * t], C[3 * t + 1], C[3 * t + 2]];
      const n = ev.normal(c);
      if (Math.abs(N[3 * t] * n[0] + N[3 * t + 1] * n[1] + N[3 * t + 2] * n[2]) < cosTol) return false;
    }
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      if (Math.abs(ev.distance([P[o], P[o + 1], P[o + 2]])) > tol) return false;
    }
  }
  return true;
}

/**
 * The piece of `region` connected to `seed` across edges below `creaseDeg` (or creases `cross`, a
 * surfaceCross predicate, opens), through region facets only; when the seed is not in the region, its
 * largest such piece.
 */
export function connectedPiece(seed, region, adjacency, creaseDeg, cross = null) {
  if (region.has(seed)) return creaseComponent(seed, region, adjacency, creaseDeg, null, cross);
  const seen = new Set();
  let best = new Set();
  for (const t of region) {
    if (seen.has(t)) continue;
    const piece = creaseComponent(t, region, adjacency, creaseDeg, null, cross);
    for (const u of piece) seen.add(u);
    if (piece.size > best.size) best = piece;
  }
  return best;
}

const centroid = (facets, t) =>
  [facets.centroids[t * 3], facets.centroids[t * 3 + 1], facets.centroids[t * 3 + 2]];
const normal = (facets, t) =>
  [facets.normals[t * 3], facets.normals[t * 3 + 1], facets.normals[t * 3 + 2]];

/** regionGrow's growOn test against a given surface, flooding from `seedSet`. */
function growAgainst(seedSet, mesh, type, params, tolD, cosTol, taken = null) {
  const { facets, adjacency } = mesh;
  const creaseDeg = creaseFor(creaseTableFor(adjacency),type);
  const ev = surfaceEval(type, params);
  if (!ev) return new Set();
  const fits = (t) => {
    const c = centroid(facets, t);
    if (Math.abs(ev.distance(c)) > tolD) return false;
    return Math.abs(dot(ev.normal(c), normal(facets, t))) >= cosTol;
  };
  const region = new Set();
  const queue = [];
  for (const s of seedSet) if (!(taken && taken[s]) && fits(s)) { region.add(s); queue.push(s); }
  while (queue.length) {
    const t = queue.pop();
    for (const e of adjacency.get(t) || []) {
      if (region.has(e.neighbor) || (taken && taken[e.neighbor]) || e.angle >= creaseDeg || !fits(e.neighbor)) continue;
      region.add(e.neighbor);
      queue.push(e.neighbor);
    }
  }
  return region;
}

/**
 * paintFrom's grow/refit loop with two acceptance changes: the angle tolerance adapts to the
 * region's own normal deviation (3 x p90, clamped 4-15 deg), and a facet must also have
 * membership probability >= `tau` (default 0.5) from a model patch seeded at the accepted facet
 * next to it. `wall` is a regionGrow wall predicate (the learned boundary), honoured as paintFrom
 * does; `onQuery(facet, p)` sees every membership probability the veto consults.
 */
export async function paintWithVeto(seed, type, mesh, seedRegion, runner, taken = null, extended = false,
                                     { tau = 0.5, wall = null, onQuery = null } = {}) {
  const w = wall && (!wall.types || wall.types.includes(type)) ? wall : null;
  const { facets, adjacency, tolD } = mesh;
  const creaseDeg = creaseFor(creaseTableFor(adjacency),type);
  const prob = new Map();
  let calls = 0;
  const patch = async (centre) => {
    const { features, ids, n } = buildFeatures(centre, facets, adjacency, 512, null, taken, extended);
    const { sameLogit } = await runner(features, n, patchNeighbours(ids, adjacency));
    calls++;
    for (let i = 0; i < n; i++) if (!prob.has(ids[i])) prob.set(ids[i], 1 / (1 + Math.exp(-sameLogit[i])));
  };
  await patch(seed);

  const grow = async (seedSet, params) => {
    const ev = surfaceEval(type, params);
    if (!ev) return new Set();
    const dev = t => Math.acos(Math.min(1, Math.abs(dot(ev.normal(centroid(facets, t)), normal(facets, t))))) / DEG;
    const devs = [...seedSet].map(dev).sort((a, b) => a - b);
    const angle = Math.min(15, Math.max(4, 3 * (devs[Math.floor(0.9 * (devs.length - 1))] ?? 5)));
    const cosTol = Math.cos(angle * DEG);
    const fits = t => Math.abs(ev.distance(centroid(facets, t))) <= tolD
      && Math.abs(dot(ev.normal(centroid(facets, t)), normal(facets, t))) >= cosTol;
    const region = new Set();
    const queue = [];
    for (const s of seedSet) {
      if ((taken && taken[s]) || !fits(s) || (prob.has(s) && prob.get(s) < tau)) continue;
      region.add(s); queue.push(s);
    }
    while (queue.length) {
      const t = queue.pop();
      for (const e of adjacency.get(t) || []) {
        const nb = e.neighbor;
        if (region.has(nb) || (taken && taken[nb]) || e.angle >= creaseDeg || (w && w(t, e)) || !fits(nb)) continue;
        if (!prob.has(nb)) await patch(t);
        if (onQuery && prob.has(nb)) onQuery(nb, prob.get(nb));
        if ((prob.get(nb) ?? 1) < tau) continue;
        region.add(nb); queue.push(nb);
      }
    }
    return region;
  };

  let region = creaseComponent(seed, seedRegion, adjacency, creaseDeg, w);
  let fit = fitRegionAs(type, region, facets);
  if (fit.degenerate || !fit.params) return { region: new Set([seed]), calls };
  for (let i = 0; i < 4; i++) {
    const grown = await grow(region, fit.params);
    if (grown.size === 0) break;
    const refit = fitRegionAs(type, grown, facets);
    if (refit.degenerate || !refit.params) break;
    const stable = grown.size === region.size;
    region = grown;
    fit = refit;
    if (stable) break;
  }
  return { region, calls };
}

/**
 * REFINED FILLS: a second model re-labels the 512-facet patch around the seed GIVEN a first fill (its
 * region, its fitted surface, every facet's distance and angle to that surface, and the learned
 * boundary along paths from the seed: js/refineFeatures.js), then a minimum cut re-chooses the region
 * with the refiner's verdict as the per-facet term inside its patch and the learned boundary pricing
 * the cut (js/cutFill.js, memberReplacesFit). The cut is what turns the refiner's facet-by-facet verdict
 * into one outline: it closes gaps and ignores isolated misjudgements.
 *
 * Measured on 40 held-out ABC parts x 4 meshers with the second edge model (runs/edge2), clean single
 * fills (true type): wall alone 78/65/69/48%, refiner 85/72/76/52%, refiner + cut 87/81/82/54%
 * (test/growEval.mjs crf:a=2;l=4;r=1). Auto-paint area clean 75.3/75.3/76.0/65.8 -> 81.8/82.5/85.4/70.3
 * (test/autoSeed.mjs --refine --crf). Refining twice gains nothing; one pass is the fixed point.
 * The shipped refiner (runs/r3mp, 2026-10-04) adds six MeshConv layers, so `runner` must pass the patch
 * graph: refiner + cut 87/81/82/54 -> 89/83/86/55% on the same clicks.
 *
 * `cut` is the refiner's logit threshold (1, chosen on the even parts); inside the cut a facet's term
 * is alpha * clamp((logit - cut) / scale, -1, 1) and an edge costs lambda * length * (1 - p).
 */
export const REFINE_DEFAULTS = Object.freeze({ cut: 1, crf: true, alpha: 2, lambda: 4, scale: 4 });

/**
 * One refinement of `region` (a fill of type `fitter` from `seed`). `runner` is the refiner's model
 * runner ((features, n, graph) => { sameLogit }). Facets marked in `taken` are never added.
 * Returns the new region, or the old one when the fill has no fittable surface.
 */
export async function refineFill(seed, fitter, region, mesh, runner, taken = null, opts = {}) {
  const o = { ...REFINE_DEFAULTS, ...opts };
  const { facets, adjacency } = mesh;
  const fit = fitRegionAs(fitter, region, facets);
  if (!fit.params) return region;
  const r = refineFeatures(seed, facets, adjacency, { region, type: fitter, params: fit.params }, -1);
  const { sameLogit } = await runner(r.features, r.n, r.graph);
  const keep = new Set(region);
  const member = new Map();
  for (let i = 0; i < r.n; i++) {
    const t = r.ids[i];
    if (taken && taken[t]) continue;
    member.set(t, 0.5 + 0.5 * Math.max(-1, Math.min(1, (sameLogit[i] - o.cut) / o.scale)));
    if (sameLogit[i] >= o.cut) keep.add(t); else keep.delete(t);
  }
  // The refiner's per-facet membership, for callers that keep a confidence per painted facet.
  o.onMember?.(member);
  keep.add(seed);
  const refined = creaseComponent(seed, keep, adjacency, creaseFor(creaseTableFor(adjacency), fitter), null,
                                  surfaceCross(fitter, fit.params, facets, region));
  if (!o.crf) return keepOnSurface(region, refined, fitter, mesh, taken);
  // Edge ids and lengths for the cut, built once per mesh.
  mesh.graph ??= attachEdgeGraph(facets.positions, facets, adjacency);
  const cut = cutFrom(seed, fitter, facets, adjacency, mesh.graph, {
    lambda: o.lambda, member, alpha: o.alpha, memberReplacesFit: true, seedRegion: refined,
    ...(taken ? { taken } : {}),
  }).region;
  return keepOnSurface(region, cut, fitter, mesh, taken);
}

/**
 * The simplest primitive, no more complex than `upTo`, that `tris` lie on at the mesh's precision: half their
 * distinct vertices or more within EXACT_TYPE_BAR x the part diagonal, on at least 3 x its degrees of freedom.
 * Null when none does (a noisy or low-poly mesh, or a region of two faces).
 */
function exactSurface(tris, facets, upTo) {
  const lim = EXACT_TYPE_BAR * partDiagonal(facets);
  for (const type of Object.keys(ORDER_RANK)) {
    if (ORDER_RANK[type] > ORDER_RANK[upTo]) break;
    const fit = fitRegionAs(type, tris, facets);
    if (!fit.params) continue;
    const { d, n } = medianDeviation(tris, facets, type, fit.params);
    if (n >= 3 * DOF[type] && d <= lim) return { type, params: fit.params };
  }
  return null;
}

/**
 * KEPT ON ITS SURFACE: a facet the refiner took out of a fill comes back when all three of its vertices lie on the
 * surface the refined fill is exactly on (and its normal agrees within 15 degrees). The refiner trims a fill that
 * spilled into a neighbour, and at the boundary it can trim a row too far; the facets it leaves are then claimed by
 * fills seeded on them, one or two triangles each, and a one-triangle group is always a plane. A neighbour's facet
 * has at most its two edge vertices on the surface. Only CAD tessellations, whose vertices are on their faces, are
 * exact; elsewhere nothing changes. Measured 2026-12-07 against the same build without it: Onshape corpus one-shot
 * 1 um matches 178 -> 182 of 300, none lost; cylinders kept whole on the 690 labelled meshes up 0.4-0.9 points on
 * every mesher (SolidCraft +47/-14, native +52/-7, Plasticity +38/-5, Onshape +6/-0).
 */
function keepOnSurface(before, after, fitter, mesh, taken) {
  if (!(fitter in ORDER_RANK)) return after;
  const cand = new Set();
  for (const t of before) if (!after.has(t) && !(taken && taken[t])) cand.add(t);
  if (!cand.size) return after;
  const { facets, adjacency } = mesh;
  const surf = exactSurface(after, facets, fitter);
  if (!surf) return after;
  const ev = surfaceEval(surf.type, surf.params);
  const lim = EXACT_TYPE_BAR * partDiagonal(facets);
  const P = facets.positions, C = facets.centroids, N = facets.normals;
  const onIt = (t) => {
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      if (!(Math.abs(ev.distance([P[o], P[o + 1], P[o + 2]])) <= lim)) return false;
    }
    const n = ev.normal([C[t * 3], C[t * 3 + 1], C[t * 3 + 2]]);
    return Math.abs(N[t * 3] * n[0] + N[t * 3 + 1] * n[1] + N[t * 3 + 2] * n[2]) >= COS15;
  };
  const crease = creaseFor(creaseTableFor(adjacency), fitter);
  const region = new Set(after);
  const queue = [...after];
  while (queue.length) {
    const t = queue.pop();
    for (const e of adjacency.get(t) || []) {
      const u = e.neighbor;
      if (!cand.has(u) || region.has(u) || e.angle >= crease || !onIt(u)) continue;
      region.add(u);
      queue.push(u);
    }
  }
  return region;
}

/**
 * Fill from one seed triangle.
 *
 * @param {Function|null} runner  model runner (features, n) => {sameLogit, typeLogit, surface};
 *                                may be null only for method 'plain' with a given type
 * @param {number} seed
 * @param {object} mesh           from preparePaintPositions
 * @param {object} opts
 * @param {'plain'|'model'|'hyp'|'veto'|'hyp+veto'} opts.method
 * @param {string} opts.type      'auto' or a fitter type
 * @param {Uint8Array} [opts.taken]  facets painted into OTHER groups: the model's patch walks
 *        around them and no growth enters them. Simulated on 80 ABC parts with simpler faces painted
 *        first (test/fillEval.mjs --sequential): clean fills on non-plane faces 56 -> 60% OCCT,
 *        47 -> 51% NURBS, 46 -> 58% gmsh against dropping them only afterwards.
 * @param {boolean} [opts.extended] the model takes the v6 inputs (js/seedFeatures.js)
 * @param {object} [opts.refine]  { runner, ...REFINE_DEFAULTS overrides }: refine the fill (refineFill)
 */
export async function paintWith(runner, seed, mesh, { method, type, taken = null, extended = false, grow = {}, reportFit = true,
                                                      refine = null }) {
  // `reportFit`: fit the final region for the caller's message. Auto-paint refits every group
  // once at the end instead, and skips this per fill.
  // `grow`: extra paintFrom options for every growth (tangent wall, crease table, angleTol,
  // tolScale); empty means regionGrow's defaults.
  const t0 = performance.now();
  const { facets, adjacency } = mesh;
  const out = { region: new Set([seed]), modelRegion: null, predicted: null, confidence: null,
                fitter: null, fit: null, calls: 0, notes: [] };

  let p = null;
  if (method !== 'plain' || type === 'auto') {
    p = await proposeRegion(seed, facets, adjacency, runner, { excluded: taken, extended });
    out.calls++;
    out.predicted = p.type;
    out.confidence = p.confidence;
    out.modelRegion = p.region;
  }

  // On auto the MODEL proposes the region and the FITTERS choose the type, simplest first:
  // classifyRegion accepts the simplest primitive within 1% (plane < cylinder < cone < sphere <
  // torus), because a cone can always imitate a cylinder and the type head calls cylinders cones.
  // CAPPED BY THE MODEL: when that pick is more complex than the model's own type and the model's
  // type still fits within 5%, the model's type wins, or a large sphere takes cylinders and cones
  // whose own fit narrowly missed 1%.
  // Measured on 80 ABC parts (test/fillEval.mjs --ordered, s1): true cylinders named Cylinder
  // 58 -> 76% on OCCT meshes, 54 -> 69% NURBS, 10 -> 57% gmsh; cones 73-80% kept; clean fills
  // 50 -> 52% OCCT, 42 -> 46% NURBS, 36 -> 42% gmsh, 31 -> 29% game.
  let kind = type;
  if (type === 'auto') {
    const piece = creaseComponent(seed, p.region, adjacency, FREEFORM_CREASE);
    let cls = classifyRegion(piece, facets);
    // A starved curved face (each step between facets a crease) leaves a piece of one flat strip, which
    // types as a plane. When the piece is not itself exactly a curved surface, a curved surface fitted
    // exactly to the whole proposal (surfaceCross's evidence rule) that carries the piece further types it,
    // if the same type fitted to what it carries the piece to, without the piece, predicts the piece
    // (surfacePredicts): a box corner fits a cylinder exactly but one face does not predict the other.
    // On the 1 µm corpora, over the parts crease crossing changes: SolidCraft-meshed 5 -> 10 matched,
    // uniform Onshape 0 -> 3, OCCT 30 -> 30. Without surfacePredicts SolidCraft got 15 but OCCT 27
    // (box corners and prisms typed cylinders).
    if (piece.size < p.region.size && !(cls.params && surfaceCross(cls.type, cls.params, facets, piece))) {
      const whole = classifyRegion(p.region, facets);
      const cross = whole.params && surfaceCross(whole.type, whole.params, facets, p.region);
      if (cross) {
        const rest = new Set([...creaseComponent(seed, p.region, adjacency, FREEFORM_CREASE, null, cross)].filter((t) => !piece.has(t)));
        if (surfacePredicts(whole.type, rest, piece, facets)) cls = whole;
      }
    }
    const modelKind = fitterFor(p.type);
    let chosen = cls.type;
    if (modelKind) {
      const own = Math.min(Infinity, ...cls.candidates.filter((c) => c.type === modelKind).map((c) => c.relResidual));
      if ((chosen === 'nurbs' || ORDER_RANK[chosen] > ORDER_RANK[modelKind]) && own <= 0.05) chosen = modelKind;
    }
    // THE MODEL'S TYPE WHERE THE PIECE CANNOT SAY. On a coarse curved face every step between strips is a crease,
    // so the piece is the clicked strip alone: one or two triangles fit no curved surface and a longer strip is
    // flat, so it types as nothing or a plane, and the cap above never votes (it needs a fit of the model's type
    // on the piece). There the model's type wins when it fits the whole proposal exactly (surfaceCross's evidence)
    // and passes through every vertex of the piece. An Extrusion or Revolution call is read as the analytic types
    // it can be, simplest first. Measured with kd3 + edge6 + r5 (test/growEval.mjs studio:model+r), clean fills:
    // SolidCraft CAD-style 79.4 -> 81.2, game 61.3 -> 63.6, SolidCraft at OCCT's counts 60.9 -> 61.6, uniform Onshape
    // 86.2 -> 86.5, every other set the same, spill flat. 1 um corpora, parts whose paint changed: SolidCraft-meshed
    // 1 -> 4 of 47 matched (won 4, lost 1), uniform 0 -> 2, OCCT 7 -> 7 (no box corner or prism typed a cylinder).
    const tries = CURVED.has(modelKind) ? [modelKind] : MODEL_FAMILY[String(p.type).toLowerCase()] ?? [];
    if ((chosen === 'nurbs' || chosen === 'plane') && piece.size < p.region.size) {
      for (const tryKind of tries) {
        const m = fitRegionAs(tryKind, p.region, facets);
        const cross = m.params && !m.degenerate && surfaceCross(tryKind, m.params, facets, p.region);
        if (cross && [...piece].every((t) => cross(t, t))) { chosen = tryKind; break; }
      }
    }
    out.orderedType = chosen;
    kind = chosen === 'nurbs' ? null : chosen;
  }
  if (!kind) {
    out.region = connectedPiece(seed, p.region, adjacency, FREEFORM_CREASE);
    out.notes.push('No analytic surface fits the model\'s region, so this is the model\'s own region.');
    out.ms = performance.now() - t0;
    return out;
  }
  out.fitter = kind;

  let params = null;   // the fill's surface, when the method reports one
  if (method === 'plain') {
    ({ region: out.region, params } = paintFrom(seed, kind, facets, adjacency, { ...grow, taken }));
  } else if (method === 'model') {
    ({ region: out.region, params } = paintFrom(seed, kind, facets, adjacency, { ...grow, seedRegion: p.region, taken }));
  } else if (method === 'veto') {
    const r = await paintWithVeto(seed, kind, mesh, p.region, runner, taken, extended);
    out.region = r.region;
    out.calls += r.calls;
  } else {
    const hyp = surfaceHypothesis(kind, p.surface, facets, seed, p.scale);
    let start = p.region;
    if (!p.surface) {
      out.notes.push('This model has no surface output; started from its region instead.');
    } else if (!hyp) {
      out.notes.push('The predicted surface was degenerate; started from the model region instead.');
    } else {
      out.hypothesis = hyp;
      const reachable = creaseComponent(seed, p.region, adjacency, creaseFor(creaseTableFor(adjacency),hyp.type));
      const grown = growAgainst(reachable, mesh, hyp.type, hyp.params, mesh.tolD, COS15, taken);
      if (grown.size >= 3) start = grown;
      else out.notes.push('Almost nothing matched the predicted surface; started from the model region.');
      out.fitter = hyp.type;
    }
    if (method === 'hyp') {
      ({ region: out.region, params } = paintFrom(seed, out.fitter, facets, adjacency, { ...grow, seedRegion: start, taken }));
    } else {
      const r = await paintWithVeto(seed, out.fitter, mesh, start, runner, taken, extended);
      out.region = r.region;
      out.calls += r.calls;
    }
  }

  // One connected piece. Growth starts from every seed-region facet that fits the surface, so
  // facets that did not fit can leave pieces joined only through triangles the fill rejected; a
  // group in two pieces would be a face in two pieces. Keep the seed's piece (or the largest), and
  // leave the rest unpainted for another fill.
  out.region = connectedPiece(seed, out.region, adjacency, creaseFor(creaseTableFor(adjacency),out.fitter),
                              params && surfaceCross(out.fitter, params, facets, out.region));

  if (refine?.runner && !(taken && taken[seed])) {
    const { runner: refineRunner, ...refineOpts } = refine;
    out.region = await refineFill(seed, out.fitter, out.region, mesh, refineRunner, taken,
                                  { ...refineOpts, onMember: (m) => { out.member = m; } });
    out.refined = true;
  }

  if (out.region.size <= 1) out.notes.push(`The ${out.fitter} fit failed on this region, so only the clicked triangle is filled.`);
  if (reportFit) {
    const fit = fitRegionAs(out.fitter, out.region, facets);
    out.fit = fit.params ? { params: fit.params, relResidual: fit.relResidual } : { reason: fit.reason };
  }
  out.ms = performance.now() - t0;
  return out;
}
