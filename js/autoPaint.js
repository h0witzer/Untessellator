/**
 * autoPaint.js — paint whatever is still unpainted, automatically, from geometry alone.
 *
 * A port of untessellator-rs's auto-paint (src/paint.rs and the passes after it), which began as a port of this
 * file's earlier, model-driven loop. No learned model takes part: each fill is typed by fitting the facets round its
 * seed and grown on that surface, and the passes after the fills fix what growth gets wrong.
 *
 *   1. SEEDS in order of how well one simple primitive explains their crease-bounded neighbourhood (coherenceOf;
 *      the only order that never lost to random on test/autoSeed.mjs's 80 parts).
 *   2. FILLS. Each fill is typed by the simplest primitive explaining the 24 facets round its seed (12 when that is
 *      freeform), grown on that surface (paintFrom), cut to the seed's crease-bounded piece and trimmed to the facets
 *      on its surface (trimToSurface). A fill whose surface does not pass through the click is tried again as the
 *      click's own surface (the second opinion).
 *   3. ISLANDS of up to 8 unpainted facets join the new group they share most gentle edges with.
 *   4. TYPING: each group's export type (typeFinalGroup) and fit; on a mostly exact part, groups well off their
 *      surface are freeform (markFreeform).
 *   5. PASSES (js/paintRefine.js, js/supergroups.js, js/outlineSmooth.js): freeform regions regrown as a few exact
 *      faces; boundary facets given back to the neighbour they lie on; the simplest exact type for each group;
 *      slivers on a neighbour's surface joined to it; neighbours on one surface joined; groups apart on one surface
 *      made a supergroup; outlines smoothed; doubtful and freeform groups split into exact pieces; touching members
 *      of a supergroup joined.
 *
 * It works at any point: before anything is painted, or after, when it fills only what is left. Facets already in
 * a group (`owner` >= 0) and facets in `skip` are never painted and never moved: to every fill and pass they are
 * outside the part.
 */

import { creaseRing, fitPrimitives } from './seedFeatures.js';
import { paintContext, sortedTris, DOF, PREFLIGHT_DEV } from './paintContext.js';
import { regrowFreeform, giveBack, simplestTypes, adoptSlivers, splitPatches } from './paintRefine.js';
import { joinNeighbours, findSupergroups, adoptShared, joinTouchingMembers, refreshSupergroups } from './supergroups.js';
import { smoothOutlines } from './outlineSmooth.js';

export const COHERENT_RING = 24;
export const COHERENT_CREASE = 30;
/** The crease barrier for a region with no analytic type. */
export const FREEFORM_CREASE = 30;
/** Facets round a seed its type is read from. */
export const SEED_RING = 24;
/** Unpainted islands up to this size join the neighbouring new group after the fills. */
export const ABSORB_UP_TO = 8;
/** typeFinalGroup's exactness bar, x the diagonal (float32 coordinates quantise at ~6e-8 of their size). */
export const EXACT_TYPE_BAR = 1e-6;
/** An edge bending less than this (degrees) is inside one plane. */
export const FLAT_DEG = 0.05;
/** Facets round the click its own type is read from (the second opinion). */
export const LOCAL_FACETS = 16;
/** A region this exact (median vertex distance from its fit, x the diagonal) is a CAD tessellation's face. */
export const EXACT_REGION = 1e-5;
/** On such a region, facets with a vertex this many times the median distance off the fit are not on its surface. */
export const OFF_SURFACE = 10;
/** On a mostly exact part, a group further than this (x the diagonal) from its surface is freeform. */
export const FREEFORM_DEV = 1e-4;

const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// ── seed order ───────────────────────────────────────────────────────────────────────────────────────────────────

/** Unsigned distance and |cos| of facet (q, nt) to one fit from seedFeatures.fitPrimitives. */
export function distanceAndCos(kind, fit, q, nt) {
  if (kind === 'plane') {
    return [Math.abs(dot3([q[0] - fit.origin[0], q[1] - fit.origin[1], q[2] - fit.origin[2]], fit.normal)),
            Math.abs(dot3(nt, fit.normal))];
  }
  if (kind === 'sphere') {
    const w = [q[0] - fit.center[0], q[1] - fit.center[1], q[2] - fit.center[2]];
    const y = Math.hypot(w[0], w[1], w[2]);
    return y > 1e-30 ? [Math.abs(y - fit.radius), Math.abs(dot3(nt, w)) / y] : [Infinity, 0];
  }
  const base = kind === 'cylinder' ? fit.center : fit.apex;
  const v = [q[0] - base[0], q[1] - base[1], q[2] - base[2]];
  const al = dot3(v, fit.axis);
  const w = [v[0] - al * fit.axis[0], v[1] - al * fit.axis[1], v[2] - al * fit.axis[2]];
  const y = Math.hypot(w[0], w[1], w[2]);
  if (!(y > 1e-30)) return [Infinity, 0];
  if (kind === 'cylinder') return [Math.abs(y - fit.radius), Math.abs(dot3(nt, w)) / y];
  const sg = al < 0 ? -1 : 1;
  const nrm = [0, 1, 2].map((a) => (fit.cos * w[a]) / y - fit.sin * sg * fit.axis[a]);
  return [Math.abs(y * fit.cos - Math.abs(al) * fit.sin), Math.abs(dot3(nt, nrm))];
}

/** How well one simple primitive explains facet t's crease-bounded neighbourhood: lower is better. */
export function coherenceOf(t, facets, adjacency) {
  const ring = creaseRing(t, adjacency, COHERENT_RING, COHERENT_CREASE);
  if (ring.length < 8) return Infinity;
  const C = facets.centroids, Nr = facets.normals;
  const fits = fitPrimitives(ring, facets);
  let m0 = 0, m1 = 0, m2 = 0;
  for (const u of ring) { m0 += C[u * 3]; m1 += C[u * 3 + 1]; m2 += C[u * 3 + 2]; }
  m0 /= ring.length; m1 /= ring.length; m2 /= ring.length;
  let ss = 0;
  for (const u of ring) ss += (C[u * 3] - m0) ** 2 + (C[u * 3 + 1] - m1) ** 2 + (C[u * 3 + 2] - m2) ** 2;
  const radius = Math.sqrt(ss / ring.length) || 1;
  let best = Infinity;
  for (const kind of ['plane', 'cylinder', 'cone', 'sphere']) {
    const fit = fits[kind];
    if (!fit) continue;
    let d2 = 0, mis = 0;
    for (const u of ring) {
      const [d, cos] = distanceAndCos(kind, fit, [C[u * 3], C[u * 3 + 1], C[u * 3 + 2]], [Nr[u * 3], Nr[u * 3 + 1], Nr[u * 3 + 2]]);
      d2 += d * d;
      mis += 1 - Math.min(1, cos);
    }
    const s = Math.sqrt(d2 / ring.length) / radius + mis / ring.length;
    if (Number.isFinite(s) && s < best) best = s;
  }
  return best;
}

/**
 * Coherence for every facet (Infinity for degenerate facets and unfittable neighbourhoods).
 * Yields to the event loop every `chunk` facets so a page stays responsive.
 */
export async function coherentScores(facets, adjacency, { chunk = 4000, onProgress = null } = {}) {
  const n = facets.count;
  const scores = new Float64Array(n).fill(Infinity);
  for (let t = 0; t < n; t++) {
    if (!facets.degenerate[t]) scores[t] = coherenceOf(t, facets, adjacency);
    if ((t + 1) % chunk === 0) {
      onProgress?.((t + 1) / n);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  onProgress?.(1);
  return scores;
}

/** Facet ids best seed first: lowest coherence score, larger facet on ties; degenerate facets left out. */
export function seedOrder(scores, facets) {
  const ids = [];
  for (let t = 0; t < facets.count; t++) if (!facets.degenerate[t]) ids.push(t);
  const A = facets.areas;
  return ids.sort((a, b) => scores[a] - scores[b] || A[b] - A[a]);
}

// ── one fill ─────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * Grow on a fitted surface: start from `seedRegion` (cut to what the seed reaches without crossing a crease) or the
 * dozen facets round the seed, fit `type`, then grow and refit up to four times until the region stops changing
 * (regionGrow.paintFrom with its defaults, fitted on sorted facets). Growth takes facets whose centroid is within
 * half a facet of the surface and whose normal is within 15 degrees of its, never across the type's crease.
 */
function paintFrom(ctx, seed, type, seedRegion, taken) {
  const crease = ctx.creaseFor(type);
  let region;
  if (seedRegion && seedRegion.size) {
    const allowed = new Set();
    for (const t of seedRegion) if (!taken[t]) allowed.add(t);
    region = ctx.creaseComponent(seed, allowed, crease);
  } else {
    region = ctx.neighbourhood(seed, taken, 12, crease);
  }
  let fit = ctx.fitAs(type, sortedTris(region));
  if (!fit) return { region: new Set([seed]), fit: null };
  for (let i = 0; i < 4; i++) {
    const grown = growOn(ctx, region, fit.surface, taken, crease);
    if (!grown.size) break;
    const refit = ctx.fitAs(type, sortedTris(grown));
    if (!refit) break;
    const stable = grown.size === region.size;
    region = grown;
    fit = refit;
    if (stable) break;
  }
  return { region, fit };
}

function growOn(ctx, start, s, taken, crease) {
  const { C, N, tolD, cosTol } = ctx;
  const fits = (t) => {
    const c = [C[t * 3], C[t * 3 + 1], C[t * 3 + 2]];
    if (!(Math.abs(s.distance(c)) <= tolD)) return false;
    const m = s.normal(c);
    return Math.abs(N[t * 3] * m[0] + N[t * 3 + 1] * m[1] + N[t * 3 + 2] * m[2]) >= cosTol;
  };
  const region = new Set();
  const stack = [];
  for (const t of sortedTris(start)) if (!taken[t] && fits(t)) { region.add(t); stack.push(t); }
  while (stack.length) {
    const t = stack.pop();
    for (const e of ctx.adj[t]) {
      const nb = e.neighbor;
      if (taken[nb] || region.has(nb) || e.angle >= crease || !fits(nb)) continue;
      region.add(nb);
      stack.push(nb);
    }
  }
  return region;
}

/**
 * EXACTNESS TRIM. Growth takes any facet whose centroid is within half a facet of the surface and whose normal is
 * within 15 degrees, and across a tangent edge that is the neighbour's first row: a flat strip running into a large
 * fillet fits the fillet's cylinder that loosely, and the fillet's first row fits the wall's plane. On a CAD mesh the
 * face's own vertices lie ON its surface, so when the region's median vertex is (EXACT_REGION), the facets with a
 * vertex well off the surface (OFF_SURFACE x the median, never less than EXACT_TYPE_BAR x the diagonal) are left for
 * another fill, and the seed's piece of the rest is kept. Two rounds: the second fit is no longer pulled by them. A
 * scanned or game mesh is not that exact and is left as grown.
 */
function trimToSurface(ctx, seed, region, type) {
  for (let round = 0; round < 2; round++) {
    const tris = sortedTris(region);
    const fit = ctx.fitAs(type, tris);
    if (!fit) break;
    const all = ctx.vertexDistances(tris, fit.surface);
    if (!all.length) break;
    all.sort((a, b) => a - b);
    const median = all[all.length >> 1];
    if (median > EXACT_REGION * ctx.diagonal) break;
    const tol = Math.max(OFF_SURFACE * median, EXACT_TYPE_BAR * ctx.diagonal);
    const on = new Set();
    for (const t of tris) {
      let ok = true;
      for (let k = 0; k < 3 && ok; k++) ok = Math.abs(fit.surface.distance(ctx.corner(t, k))) <= tol;
      if (ok) on.add(t);
    }
    if (on.size === region.size || !on.has(seed)) break;
    region = ctx.creaseComponent(seed, on, 181);
  }
  return region;
}

function growFill(ctx, seed, type, start, taken) {
  const grown = paintFrom(ctx, seed, type, start, taken);
  const piece = ctx.connectedPiece(seed, grown.region, ctx.creaseFor(type));
  return { region: trimToSurface(ctx, seed, piece, type), type, secondOpinion: false };
}

/**
 * Whether the surface `type` fitted to `region` passes through the click: fitted without the flat patch the click
 * is on, that patch must lie on it as closely as the rest of the region does.
 */
function holdsClick(ctx, seed, region, type, flat) {
  if (!region.has(seed)) return false;
  const all = sortedTris(region);
  const core = all.filter((t) => !flat.has(t));
  const fitOn = core.length >= (type === 'plane' ? 1 : 3) ? core : all;
  const fit = ctx.fitAs(type, fitOn);
  if (!fit) return false;
  const rest = ctx.vertexDistances(fitOn, fit.surface).sort((a, b) => a - b);
  const p90 = rest[Math.floor(0.9 * (Math.max(rest.length, 1) - 1))] ?? 0;
  const mine = new Set([seed]);
  for (const t of flat) if (region.has(t)) mine.add(t);
  let worst = 0;
  for (const d of ctx.vertexDistances(sortedTris(mine), fit.surface)) worst = Math.max(worst, d);
  return worst <= Math.max(3 * p90, EXACT_TYPE_BAR * ctx.diagonal);
}

/** The facets of `region` on the plane through the flat patch, joined to the seed. */
function onPlaneOf(ctx, seed, flat, region) {
  const flatList = sortedTris(flat);
  const fit = ctx.fitAs('plane', flatList);
  if (!fit) return new Set(region);
  let spread = 0;
  for (const d of ctx.vertexDistances(flatList, fit.surface)) spread = Math.max(spread, d);
  const tol = Math.max(EXACT_TYPE_BAR * ctx.diagonal, 3 * spread);
  const on = new Set();
  for (const t of region) if (flat.has(t) || ctx.worstDistance([t], fit.surface) <= tol) on.add(t);
  on.add(seed);
  return ctx.creaseComponent(seed, on, 181);
}

/** Fill from `seed`, typed automatically, never entering taken facets: {region: Set, type, secondOpinion}. */
export function fillFrom(ctx, seed, taken) {
  // the type: the simplest primitive explaining the facets round the seed (a smaller ring when that is freeform)
  const ring = ctx.creaseRing(seed, SEED_RING, FREEFORM_CREASE, taken);
  let type = null, start = new Set(ring);
  for (const size of [SEED_RING, SEED_RING / 2]) {
    const r = ring.slice(0, size);
    if (r.length < 3) break;
    const f = ctx.classify(Int32Array.from(r));
    if (f) { type = f.type; start = new Set(r); break; }
  }
  if (!type) {
    // no primitive: the ring's crease-bounded piece, untyped
    return { region: ctx.connectedPiece(seed, new Set(ring), FREEFORM_CREASE), type: null, secondOpinion: false };
  }
  let out = growFill(ctx, seed, type, start, taken);

  // SECOND OPINION: the ring can reach past a tangent edge (a flat face running into its fillet) and type the click
  // as the neighbour. When the surface the fill settled on does not pass through the click, the click's own surface
  // is tried, grown from the click, and kept when it does.
  if (out.region.size) {
    const flat = ctx.neighbourhood(seed, taken, Infinity, FLAT_DEG);
    if (!holdsClick(ctx, seed, out.region, type, flat)) {
      const tries = [];
      if (flat.size >= 2 && type !== 'plane') tries.push(['plane', flat]);
      const near = sortedTris(ctx.neighbourhood(seed, taken, LOCAL_FACETS, FREEFORM_CREASE));
      if (near.length >= 3) {
        const local = ctx.classify(near)?.type;
        if (local && local !== type && !tries.some(([k]) => k === local)) {
          tries.push([local, ctx.neighbourhood(seed, taken, LOCAL_FACETS, ctx.creaseFor(local))]);
        }
      }
      for (const [k, from] of tries) {
        const alt = growFill(ctx, seed, k, from, taken);
        if (k === 'plane') alt.region = onPlaneOf(ctx, seed, flat, alt.region);
        if (holdsClick(ctx, seed, alt.region, k, flat)) {
          out = { ...alt, secondOpinion: true };
          break;
        }
      }
    }
  }
  return out;
}

// ── typing ───────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * The type a finished group exports as: the classifier's type replaces the painted one only when it fits every
 * vertex within EXACT_TYPE_BAR x the diagonal, on at least 3 x its degrees of freedom vertices; an untyped group
 * takes the classifier's type; one or two facets painted curved become a plane when they are flat.
 */
export function typeFinalGroup(ctx, tris, painted) {
  const keep = [painted, 'fill'];
  if (tris.length < 3) {
    if (painted === 'plane' || !tris.length) return keep;
    const plane = ctx.fitAs('plane', tris);
    if (plane) {
      let d = 0;
      for (const x of ctx.vertexDistances(tris, plane.surface)) d = Math.max(d, x);
      if (d <= 5e-4 * ctx.diagonal) return ['plane', 'small flat'];
    }
    return keep;
  }
  const c = ctx.classify(tris);
  if (!c) return keep;
  if (!painted) return [c.type, 'classifier'];
  if (c.type === painted) return keep;
  const d = ctx.vertexDistances(tris, c.surface);
  let worst = 0;
  for (const x of d) worst = Math.max(worst, x);
  if (worst <= EXACT_TYPE_BAR * ctx.diagonal && d.length >= 3 * DOF[c.type]) return [c.type, 'exact rule'];
  return keep;
}

/**
 * FREEFORM FACES. Growth takes a B-spline face as whatever primitive explains it loosely (a cone, a torus): on a CAD
 * mesh, where the faces' vertices lie on their surfaces, such a group stands out by its distance. When most of the
 * part's area is in exact groups, each group further than FREEFORM_DEV from its surface is untyped, so the export
 * fits it a B-spline. A scanned or game mesh has no exact majority and keeps its types.
 */
function markFreeform(ctx, groups) {
  let total = 0, exact = 0;
  for (const g of groups) {
    const a = ctx.area(g.tris);
    total += a;
    if (g.fit && g.maxDeviation <= ctx.exact()) exact += a;
  }
  if (!(total > 0) || exact < 0.5 * total) return;
  for (const g of groups) {
    if (g.fit && g.maxDeviation > FREEFORM_DEV * ctx.diagonal) {
      Object.assign(g, { kind: null, fit: null, maxDeviation: NaN, typedBy: 'freeform (no surface fits it exactly)' });
    }
  }
}

// ── the whole part ───────────────────────────────────────────────────────────────────────────────────────────────

/**
 * Auto-paint a prepared mesh (paintCore.preparePaintPositions).
 *
 * @param {{facets, adjacency}} prepared
 * @param {object}     [o]
 * @param {Int32Array} [o.owner]      group per facet, -1 unpainted: painted facets are never touched
 * @param {Uint8Array} [o.skip]       facets never painted (hole caps)
 * @param {number[]}   [o.order]      seed order (seedOrder of coherentScores); worked out when not given
 * @param {number}     [o.onRel]      the tolerance, x the diagonal (default PREFLIGHT_DEV)
 * @param {number}     [o.tol]        the tolerance in model units, in place of onRel: never under PREFLIGHT_DEV x the diagonal
 * @param {Function}   [o.shouldStop] checked between fills: true keeps the fills so far and skips the passes
 * @param {Function}   [o.onProgress] ({phase, done, of})
 * @returns {Promise<{groups, supergroups, owner: Int32Array, fills, secondOpinions, absorbed, joined, unpainted,
 *   stopped, ctx}>}  groups [{id, tris: Int32Array, painted, kind, fit, maxDeviation, typedBy, supergroup}], ids from 0;
 *   supergroups [{id, surface, maxDeviation, members}]; owner: the new groups' ids per facet (-1 elsewhere, including
 *   facets painted before); unpainted: facets left that could have been painted
 */
export async function autoPaint(prepared, { owner: before = null, skip = null, order = null, onRel = PREFLIGHT_DEV,
                                            tol = null, shouldStop = () => false, onProgress = null } = {}) {
  const ctx = paintContext(prepared, { onRel, tol });
  const n = ctx.count;
  const taken = new Uint8Array(n);
  for (let t = 0; t < n; t++) if (ctx.degenerate[t] || (before && before[t] >= 0) || (skip && skip[t])) taken[t] = 1;
  if (!order) order = seedOrder(await coherentScores(prepared.facets, prepared.adjacency), prepared.facets);

  // the event loop gets a turn now and then, so a stop (or a page) is heard
  let lastYield = performance.now();
  const breathe = async () => {
    if (performance.now() - lastYield < 30) return;
    await new Promise((resolve) => setTimeout(resolve, 0));
    lastYield = performance.now();
  };
  const report = (phase, done, of) => onProgress?.({ phase, done, of });

  // FILLS, best seed first
  const tried = new Uint8Array(n);
  const segOf = new Int32Array(n).fill(-1);
  const found = [];
  let fills = 0, seconds = 0, free = 0, stopped = false;
  for (let t = 0; t < n; t++) if (!taken[t]) free++;
  const free0 = free;
  for (const seed of order) {
    if (taken[seed] || tried[seed]) continue;
    await breathe();
    if (shouldStop()) { stopped = true; break; }
    tried[seed] = 1;
    const out = fillFrom(ctx, seed, taken);
    fills++;
    const claim = [];
    for (const t of out.region) if (!taken[t]) claim.push(t);
    if (!claim.length) continue;
    claim.sort((a, b) => a - b);
    if (out.secondOpinion) seconds++;
    for (const t of claim) { taken[t] = 1; segOf[t] = found.length; }
    free -= claim.length;
    found.push({ tris: claim, painted: out.type });
    report('paint', free0 - free, free0);
  }

  // ISLANDS: unpainted pieces of up to ABSORB_UP_TO facets join the new group they share the most gentle edges with
  let absorbed = 0;
  if (!stopped) {
    const seen = new Uint8Array(n);
    for (let s = 0; s < n; s++) {
      if (taken[s] || seen[s] || ctx.degenerate[s]) continue;
      const island = [s];
      seen[s] = 1;
      const votes = new Map();
      for (let i = 0; i < island.length; i++) {
        for (const e of ctx.adj[island[i]]) {
          const u = e.neighbor;
          if (!taken[u] && !ctx.degenerate[u]) {
            if (!seen[u]) { seen[u] = 1; island.push(u); }
          } else if (segOf[u] >= 0 && e.angle < COHERENT_CREASE) {
            votes.set(segOf[u], (votes.get(segOf[u]) ?? 0) + 1);
          }
        }
      }
      if (island.length > ABSORB_UP_TO || !votes.size) continue;
      let best = -1, bestVotes = 0;
      for (const [seg, v] of votes) if (v > bestVotes || (v === bestVotes && seg < best)) { best = seg; bestVotes = v; }
      for (const t of island) { taken[t] = 1; segOf[t] = best; }
      found[best].tris.push(...island);
      absorbed += island.length;
    }
  }

  // TYPING: each group's export type and fit
  const owner = new Int32Array(n).fill(-1);
  let groups = found.map(({ tris, painted }, id) => {
    const sorted = tris.slice().sort((a, b) => a - b);
    for (const t of sorted) owner[t] = id;
    return { id, tris: sorted, painted, kind: null, fit: null, maxDeviation: NaN, typedBy: 'fill', supergroup: null };
  });
  for (const g of groups) {
    await breathe();
    const [kind, typedBy] = typeFinalGroup(ctx, g.tris, g.painted);
    const fit = kind ? ctx.fitAs(kind, g.tris) : null;
    g.typedBy = typedBy;
    if (fit) {
      g.kind = kind;
      g.fit = fit;
      g.maxDeviation = ctx.fitOn(g.tris, fit.surface).maxDeviation;
    }
    report('type', g.id + 1, groups.length);
  }

  let supergroups = [], joined = 0;
  if (!stopped) {
    markFreeform(ctx, groups);
    report('refine', 0, 1);
    await breathe();
    // regions no surface fits, regrown as a few exact faces when they are
    ({ groups } = regrowFreeform(ctx, groups, owner));
    // a group painted a strip too far gives it back to the neighbour it lies on
    ({ groups } = giveBack(ctx, groups, owner, true));
    // the simplest type that holds each group exactly, so the pieces of one surface agree
    simplestTypes(ctx, groups);
    // slivers on a neighbour's surface, facing a little further off than growth allows, join it
    ({ groups } = adoptSlivers(ctx, groups, owner));
    report('join', 0, 1);
    await breathe();
    // neighbours on one surface are one face: joined; then the groups still apart on one surface, supergroups
    ({ groups, joined } = joinNeighbours(ctx, groups, owner));
    supergroups = findSupergroups(ctx, groups);
    adoptShared(ctx, groups, supergroups);
    report('smooth', 0, 1);
    await breathe();
    // outlines as smooth as the surfaces allow
    if (smoothOutlines(ctx, groups, owner) > 0) {
      refreshSupergroups(supergroups, groups);
      // a group that gave facets away may now be held by a simpler type
      simplestTypes(ctx, groups);
    }
    report('split', 0, 1);
    await breathe();
    // a freeform or doubtful group painted with an analytic face beside it: the two apart
    if (splitPatches(ctx, groups, owner) > 0) refreshSupergroups(supergroups, groups);
    // members of one supergroup the passes above brought together are one face
    let touching;
    ({ groups, supergroups, joined: touching } = joinTouchingMembers(ctx, groups, supergroups, owner));
    joined += touching;
  }
  let unpainted = 0;
  for (let t = 0; t < n; t++) if (owner[t] < 0 && !taken[t]) unpainted++;
  for (const g of groups) g.tris = Int32Array.from(g.tris);
  return { groups, supergroups, owner, fills, secondOpinions: seconds, absorbed, joined, unpainted, stopped, ctx };
}
