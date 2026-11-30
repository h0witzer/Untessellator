/**
 * paintRefine.js — auto-paint's repairs to what growth got wrong (untessellator-rs src/refine.rs).
 *
 * - giveBack: painting can end a group a strip too far: on gear40mm, 4 of 80 identical tooth flanks took one facet
 *   strip of the neighbouring face along with them, and no surface fitted them any more. A group without an exact
 *   surface gives back the facets on its boundary that a neighbour's surface holds as closely as its own facets, up to
 *   LAYERS deep; when what is left then fits one surface exactly, the facets go to that neighbour and the group takes
 *   the surface. A group its exact neighbours' surfaces cover entirely is given away to them.
 * - adoptSlivers: a sliver whose every vertex lies on a larger neighbour's exact surface joins it, facing a little
 *   further off than growth allows (a coarse mesh's chord facet at a cylinder's end).
 * - simplestTypes: every group takes the simplest type holding it exactly, so the pieces of one surface agree.
 * - regrowFreeform: a region no surface fits is often a few simple faces painted together (a hole's cylinder and its
 *   chamfers' cones, coarsely tessellated); it is regrown as at most three exact pieces when it is that.
 * - splitPatches: a freeform group, or one only doubtful on its surface, split into exact pieces when the rest of it
 *   joins its neighbours.
 *
 * Groups are {id, tris (sorted array), painted, kind, fit, maxDeviation, typedBy, supergroup}; `owner` maps facets
 * to group ids and follows every change.
 */

import { TYPES, findRoot, renumber } from './paintContext.js';
import { cross, perp } from './meshCore.js';

/** How many facets deep a group gives back from its boundary. */
const LAYERS = 2;
/** A group gives back at most this share of its facets: more is a different group, not a boundary fix. */
const AT_MOST = 0.25;
/** A group of at most this many facets is a sliver. */
export const SLIVER = 8;

/** The simplest surface of `kinds` holding `tris` within `tol`, every facet facing along it; null if none. */
export function holding(ctx, tris, tol, kinds = TYPES) {
  for (const k of kinds) {
    const f = ctx.fitAs(k, tris);
    if (f && ctx.holds(tris, f.surface, tol)) return f.surface;
  }
  return null;
}

/** Group g's surface holds facet t: every vertex within `near`, the facet facing along it. */
const holdsFacet = (ctx, g, t, near) => !!g.fit && ctx.holds([t], g.fit.surface, near);

/** Sets a group's surface to `s`, refitted on its facets. */
export function takeSurface(ctx, g, s, typedBy = null) {
  const { fit, maxDeviation } = ctx.fitOn(g.tris, s);
  g.kind = s.type;
  g.fit = fit;
  g.maxDeviation = maxDeviation;
  if (typedBy) g.typedBy = typedBy;
}

/**
 * The facets of group `gi` its neighbours' surfaces spread over from its boundary, up to `layers` deep, each with the
 * neighbour taking it: a facet on a neighbour's surface (every vertex within that neighbour's own deviation, or the
 * exact bar; facing along it), next to that neighbour or to a facet already going to it. With `exactOnly`, only
 * neighbours on an exact surface spread. A Map facet -> group.
 */
function spread(ctx, groups, owner, gi, layers, exactOnly) {
  const tol = ctx.exact();
  const give = new Map();
  for (let layer = 0; layer < layers; layer++) {
    const next = [];
    for (const t of groups[gi].tris) {
      if (give.has(t)) continue;
      for (const e of ctx.adj[t]) {
        const nb = e.neighbor;
        let h;
        if (owner[nb] === gi) {
          if (!give.has(nb)) continue;
          h = give.get(nb);
        } else if (owner[nb] >= 0) {
          h = owner[nb];
        } else {
          continue;
        }
        const hg = groups[h];
        if (!hg.fit || (exactOnly && !(hg.maxDeviation <= tol))) continue;
        // as close as the neighbour's own facets (at least the exact bar)
        if (holdsFacet(ctx, hg, t, Math.max(tol, hg.maxDeviation))) {
          next.push([t, h]);
          break;
        }
      }
    }
    if (!next.length) break;
    for (const [t, h] of next) give.set(t, h);
  }
  return give;
}

/** Moves facets to the neighbours taking them (a Map facet -> group), refitting each on its own surface. */
export function handOver(ctx, groups, owner, give) {
  const touched = new Set();
  for (const t of [...give.keys()].sort((a, b) => a - b)) {
    const h = give.get(t);
    groups[h].tris.push(t);
    owner[t] = h;
    touched.add(h);
  }
  for (const h of [...touched].sort((a, b) => a - b)) {
    const hg = groups[h];
    hg.tris.sort((a, b) => a - b);
    if (hg.fit) {
      const { fit, maxDeviation } = ctx.fitOn(hg.tris, hg.fit.surface);
      hg.fit = fit;
      hg.maxDeviation = maxDeviation;
    }
  }
}

/**
 * Gives facets of groups without an exact surface back to the neighbours they lie on: all of a group when its exact
 * neighbours' surfaces spread over the whole of it, or its boundary facets up to LAYERS deep when what is left then
 * fits one surface exactly. Without `dissolve`, no group is given away entirely, and groups in a supergroup keep
 * their facets. Returns {groups (renumbered), refined}.
 */
export function giveBack(ctx, groups, owner, dissolve) {
  const tol = ctx.exact();
  let refined = 0;
  for (let gi = 0; gi < groups.length; gi++) {
    const g = groups[gi];
    if ((g.fit && g.maxDeviation <= tol) || !g.tris.length || (!dissolve && g.supergroup !== null)) continue;
    const all = spread(ctx, groups, owner, gi, Infinity, true);
    if (dissolve && all.size === g.tris.length) {
      handOver(ctx, groups, owner, all);
      g.tris = [];
      refined++;
      continue;
    }
    if (g.tris.length < 4) continue;
    const give = spread(ctx, groups, owner, gi, LAYERS, false);
    if (!give.size || give.size > AT_MOST * g.tris.length) continue;
    const rest = g.tris.filter((t) => !give.has(t));
    const surface = holding(ctx, rest, tol);
    if (!surface) continue;
    g.tris = rest;
    takeSurface(ctx, g, surface, 'refined: boundary facets given to the neighbours they lie on');
    handOver(ctx, groups, owner, give);
    refined++;
  }
  return { groups: renumber(groups, owner), refined };
}

/**
 * A sliver (at most SLIVER facets) whose every vertex lies on a larger neighbour's exact analytic surface joins that
 * neighbour, when its facets face along that surface within twice growth's angle tolerance: a coarse mesh's chord
 * facet at a cylinder's end (00009988_002: its corners on the cylinder, its normal 15.0 degrees off it) misses the
 * usual facing check by a hair; a flat cap facet with its corners on the rim faces 90 degrees off and stays out.
 * Returns {groups (renumbered), adopted}.
 */
export function adoptSlivers(ctx, groups, owner) {
  const tol = ctx.exact();
  const cos = Math.cos(2 * Math.acos(ctx.cosTol));
  let adopted = 0;
  for (let gi = 0; gi < groups.length; gi++) {
    const tris = groups[gi].tris;
    const n = tris.length;
    if (!n || n > SLIVER) continue;
    const near = new Set();
    for (const t of tris) for (const e of ctx.adj[t]) { const o = owner[e.neighbor]; if (o >= 0 && o !== gi) near.add(o); }
    let best = null;
    for (const h of [...near].sort((a, b) => a - b)) {
      const hg = groups[h];
      if (!hg.fit || hg.tris.length <= n || !(hg.maxDeviation <= tol)) continue;
      const d = ctx.worstDistance(tris, hg.fit.surface, tol);
      if (d <= tol && ctx.facesAlong(tris, hg.fit.surface, cos) && (!best || d < best[0])) best = [d, h];
    }
    if (!best) continue;
    const h = best[1], hg = groups[h];
    const surface = hg.fit.surface;
    hg.tris.push(...tris);
    hg.tris.sort((a, b) => a - b);
    const { fit, maxDeviation } = ctx.fitOn(hg.tris, surface);
    hg.fit = fit;
    hg.maxDeviation = maxDeviation;
    for (const t of tris) owner[t] = h;
    groups[gi].tris = [];
    adopted++;
  }
  return { groups: renumber(groups, owner), adopted };
}

/**
 * Every group takes the simplest type holding it exactly (every vertex within the tolerance, every facet facing
 * along it), when that is simpler than its own: a piece of a cylinder painted on its own can fit a torus closely too,
 * and then never joins the rest of its cylinder. A supergroup's members keep its surface. Returns how many changed.
 */
export function simplestTypes(ctx, groups) {
  const tol = ctx.exact();
  let changed = 0;
  for (const g of groups) {
    if (!g.kind) continue;
    const own = TYPES.indexOf(g.kind);
    if (own === 0 || g.tris.length < 3 || g.supergroup !== null) continue;
    const s = holding(ctx, g.tris, tol, TYPES.slice(0, own));
    if (!s) continue;
    takeSurface(ctx, g, s, 'simplest: the simplest type holding it exactly');
    changed++;
  }
  return changed;
}

// ── exact pieces of a freeform region ────────────────────────────────────────────────────────────────────────────

/** A region is regrown into at most this many pieces, each at least PIECE_SHARE of its area and PIECE_MIN facets,
 * together at least REGROWN of it; anything else is a freeform face, left alone. */
const MAX_PIECES = 3;
const PIECE_SHARE = 0.03;
const PIECE_MIN = 8;
const REGROWN = 0.95;
/** The patches (facets round a seed) a piece's candidate surfaces are fitted to. */
const PATCHES = [4, 8, 16];
/** Refit-and-grow rounds of a piece. */
const GROW_ROUNDS = 4;
/** Seeds whose patches give no piece a region may have before it is left as it is. */
const MISSES = 2;
/** Directions round an axis closer than this (degrees) are one. */
const ANGLE_STEP = 0.2;
/** A cylinder, cone or torus piece needs vertices in this many directions round its axis. */
const MIN_DIRECTIONS = 6;
/** A group splits into at most this many groups (splitPatches). */
const SPLIT_GROUPS = 3;
/** Seeds without a piece a split of a patch may have before it stops looking. */
const SPLIT_MISSES = 8;

/**
 * `n` facets of `free` round `seed`, grown smoothest edge first: the facet across the gentlest edge from the patch
 * joins next, so on a coarse cylinder the patch runs along its strips before it crosses into a chamfer.
 */
function patch(ctx, seed, free, n) {
  const out = [seed];
  const inside = new Set(out);
  while (out.length < n) {
    let next = null;
    for (const t of out) {
      for (const e of ctx.adj[t]) {
        if (!free[e.neighbor] || inside.has(e.neighbor)) continue;
        if (!next || e.angle < next.angle || (e.angle === next.angle && e.neighbor < next.neighbor)) next = e;
      }
    }
    if (!next) break;
    out.push(next.neighbor);
    inside.add(next.neighbor);
  }
  return out;
}

/** How many distinct directions round the axis of `s` (cylinder, cone, torus) the vertices of `piece` lie in. */
function aroundAxis(ctx, piece, s) {
  const p = s.params;
  const at = s.type === 'cylinder' ? p.axisPoint : s.type === 'cone' ? p.apex : s.type === 'torus' ? p.center : null;
  if (!at) return null;
  const axis = p.axis, u = perp(axis), v = cross(axis, u);
  const ang = [];
  for (const t of piece) {
    for (let k = 0; k < 3; k++) {
      const q = ctx.corner(t, k);
      const d = [q[0] - at[0], q[1] - at[1], q[2] - at[2]];
      ang.push(Math.atan2(d[0] * v[0] + d[1] * v[1] + d[2] * v[2], d[0] * u[0] + d[1] * u[1] + d[2] * u[2]));
    }
  }
  ang.sort((a, b) => a - b);
  const step = ANGLE_STEP * Math.PI / 180;
  let count = 0, last = -Infinity;
  for (const a of ang) {
    if (a - last > step) count++;
    last = a;
  }
  return count;
}

/** A piece pins its surface down: a cylinder, cone or torus needs vertices in MIN_DIRECTIONS directions round its
 * axis. A gear's flank a few facets wide has three to five, and a circle through them fits it whatever its shape. */
function determined(ctx, piece, s) {
  const n = aroundAxis(ctx, piece, s);
  return n === null || n >= MIN_DIRECTIONS;
}

/** The facets of `free` joined to `seed` through facets `s` holds exactly, sorted. */
function heldPiece(ctx, s, seed, free, tol) {
  const piece = [seed];
  const seen = new Set(piece);
  for (let i = 0; i < piece.length; i++) {
    for (const e of ctx.adj[piece[i]]) {
      const nb = e.neighbor;
      if (free[nb] && !seen.has(nb)) {
        seen.add(nb);
        if (ctx.holds([nb], s, tol)) piece.push(nb);
      }
    }
  }
  return piece.sort((a, b) => a - b);
}

/**
 * Splits a region into a few exact pieces, or null. From the largest facet not yet placed, every type is fitted to
 * the patches round it (and a neighbouring face's surface is tried); the fit holding the largest connected piece
 * through the seed takes it, refitted to it and grown again while that holds it and grows. A seed whose best piece
 * is too small is passed over, and more than `maxMisses` of them, or too many pieces, end the attempt. Returns
 * {pieces: [[tris, surface]], left}.
 */
function splitExact(ctx, region, around, tol, cover, maxMisses) {
  const total = ctx.area(region);
  const free = new Uint8Array(ctx.count);
  for (const t of region) free[t] = 1;
  const order = region.slice().sort((a, b) => ctx.A[b] - ctx.A[a] || a - b);
  const pieces = [];
  let covered = 0, misses = 0;
  for (const seed of order) {
    if (!free[seed]) continue;
    // past `cover` the region is settled: pieces still found are kept, the attempt no longer fails
    const settled = covered >= cover * total;
    if (pieces.length === MAX_PIECES) {
      if (settled) break;
      return null;
    }
    let best = null;
    const consider = (piece, s) => {
      if (!determined(ctx, piece, s)) return;
      const a = ctx.area(piece);
      if (!best || a > best[0] * (1 + 1e-9)) best = [a, piece, s];
    };
    // a neighbouring face's surface: a sliver of it painted with the region
    for (const s of around) if (ctx.holds([seed], s, tol)) consider(heldPiece(ctx, s, seed, free, tol), s);
    for (const n of PATCHES) {
      const p = patch(ctx, seed, free, n);
      if (p.length < n) continue;
      // a torus only on the largest patch: fitted to a few facets it holds them whatever the face
      const kinds = n === PATCHES[PATCHES.length - 1] ? TYPES : TYPES.slice(0, 4);
      for (const k of kinds) {
        const f = ctx.fitAs(k, p);
        if (!f || !ctx.holds(p, f.surface, tol)) continue;
        consider(heldPiece(ctx, f.surface, seed, free, tol), f.surface);
      }
    }
    if (!best || best[1].length < PIECE_MIN || !(settled || best[0] >= PIECE_SHARE * total)) {
      // the seed may sit where two faces meet: the next one, a few times
      if (++misses > maxMisses) {
        if (settled) break;
        return null;
      }
      continue;
    }
    // refitted to the piece and grown again while it grows: a patch's fit reaches only so far
    let [a, piece, s] = best;
    for (let round = 0; round < GROW_ROUNDS; round++) {
      const r = ctx.fitAs(s.type, piece)?.surface;
      if (!r || !ctx.holds(piece, r, tol)) break;
      const more = heldPiece(ctx, r, seed, free, tol);
      s = r;
      if (more.length <= piece.length) break;
      a = ctx.area(more);
      piece = more;
    }
    for (const t of piece) free[t] = 0;
    covered += a;
    pieces.push([piece, s]);
  }
  if (covered < cover * total) return null;
  return { pieces, left: region.filter((t) => free[t]) };
}

/** The connected parts of a set of facets, each sorted. */
function connectedParts(ctx, tris) {
  const set = new Set(tris), seen = new Set(), parts = [];
  for (const s of tris) {
    if (seen.has(s)) continue;
    seen.add(s);
    const part = [s];
    for (let i = 0; i < part.length; i++) {
      for (const e of ctx.adj[part[i]]) {
        if (set.has(e.neighbor) && !seen.has(e.neighbor)) { seen.add(e.neighbor); part.push(e.neighbor); }
      }
    }
    parts.push(part.sort((a, b) => a - b));
  }
  return parts;
}

/** The groups with an exact analytic surface next to `tris` (of group `gi`), ascending. */
function exactNear(ctx, groups, owner, tris, gi) {
  const tol = ctx.exact();
  const near = new Set();
  for (const t of tris) {
    for (const e of ctx.adj[t]) {
      const o = owner[e.neighbor];
      if (o >= 0 && o !== gi && groups[o].fit && groups[o].maxDeviation <= tol) near.add(o);
    }
  }
  return [...near].sort((a, b) => a - b);
}

/** The first of `near` whose surface holds `tris` exactly, or undefined. */
const holder = (ctx, groups, near, tris) => near.find((h) => groups[h].fit && ctx.holds(tris, groups[h].fit.surface, ctx.exact()));

const newGroup = (id, tris, painted, s, ctx, typedBy) => {
  const g = { id, tris, painted, kind: null, fit: null, maxDeviation: NaN, typedBy, supergroup: null };
  if (s) takeSurface(ctx, g, s);
  return g;
};

/**
 * Splits a freeform group, or an analytic group only doubtful on its surface, into exact analytic pieces when every
 * connected part of the rest goes somewhere: an exact analytic neighbour holding it; a piece, refitted with it; or,
 * smaller than a piece, the simplest analytic type holding it. A piece on an exact neighbour's surface joins that
 * neighbour; the others are new groups after the rest (ids stay as they are), at most SPLIT_GROUPS of them. Returns
 * how many groups were split.
 */
export function splitPatches(ctx, groups, owner) {
  const tol = ctx.exact();
  const candidates = [];
  for (let gi = 0; gi < groups.length; gi++) {
    const g = groups[gi];
    const doubtful = g.fit && !(g.maxDeviation <= tol);
    if ((!g.fit || doubtful) && g.supergroup === null && g.tris.length >= 2 * PIECE_MIN) candidates.push(gi);
  }
  let split = 0;
  for (const gi of candidates) {
    const g = groups[gi];
    const around = exactNear(ctx, groups, owner, g.tris, gi).map((h) => groups[h].fit.surface);
    const found = splitExact(ctx, g.tris, around, tol, 0, SPLIT_MISSES);
    if (!found || !found.pieces.length) continue;
    const { pieces, left } = found;
    const give = new Map();
    let ok = true;
    for (const part of connectedParts(ctx, left)) {
      const on = holder(ctx, groups, exactNear(ctx, groups, owner, part, gi), part);
      if (on !== undefined) { for (const t of part) give.set(t, on); continue; }
      // a piece's surface, refitted with it, holding both
      let refit = false;
      for (let k = 0; k < pieces.length && !refit; k++) {
        const tris = [...pieces[k][0], ...part];
        const f = ctx.fitAs(pieces[k][1].type, tris);
        if (f && ctx.holds(tris, f.surface, tol)) { pieces[k] = [tris, f.surface]; refit = true; }
      }
      if (refit) continue;
      // a face of its own, smaller than a piece: the simplest analytic type holding it
      const s = part.length < PIECE_MIN ? holding(ctx, part, tol) : null;
      if (s) { pieces.push([part, s]); continue; }
      ok = false;
      break;
    }
    if (!ok) continue;
    // a few faces, or it stays as it was: a doubtful helicoid cut into many small pieces only makes outlines longer
    const alone = pieces.filter(([tris]) => holder(ctx, groups, exactNear(ctx, groups, owner, tris, gi), tris) === undefined).length;
    if (alone > SPLIT_GROUPS) continue;
    const painted = g.painted;
    handOver(ctx, groups, owner, give);
    g.tris = [];
    for (const [piece, s] of pieces) {
      const tris = piece.slice().sort((a, b) => a - b);
      // on an exact neighbour's surface: that neighbour's (the group itself keeps one piece, at least)
      const on = holder(ctx, groups, exactNear(ctx, groups, owner, tris, gi), tris);
      if (on !== undefined && g.tris.length) {
        handOver(ctx, groups, owner, new Map(tris.map((t) => [t, on])));
        continue;
      }
      const typedBy = 'split: an exact piece of a freeform patch';
      if (!g.tris.length) {
        // the group itself becomes its first piece
        for (const t of tris) owner[t] = gi;
        g.tris = tris;
        takeSurface(ctx, g, s, typedBy);
        continue;
      }
      const id = groups.length;
      for (const t of tris) owner[t] = id;
      groups.push(newGroup(id, tris, painted, s, ctx, typedBy));
    }
    split++;
  }
  return split;
}

/**
 * Regrows the regions without a surface (connected facets of groups with no fit) as a few exact faces: a freeform
 * group is often simple faces painted together (a hole's cylinder and the cones of its chamfers, coarsely
 * tessellated: no two neighbouring facets fit a plane, so growth found no surface). A region is replaced only when
 * splitExact finds it to be at most MAX_PIECES large exact pieces. Returns {groups (renumbered), regrown}.
 */
export function regrowFreeform(ctx, groups, owner) {
  const tol = ctx.exact();
  const noFit = groups.map((g) => !g.fit);
  const freeTri = (t) => owner[t] >= 0 && noFit[owner[t]];
  const seen = new Uint8Array(ctx.count);
  const regions = [];
  for (let t = 0; t < ctx.count; t++) {
    if (seen[t] || !freeTri(t)) continue;
    const r = [t];
    seen[t] = 1;
    for (let i = 0; i < r.length; i++) {
      for (const e of ctx.adj[r[i]]) if (!seen[e.neighbor] && freeTri(e.neighbor)) { seen[e.neighbor] = 1; r.push(e.neighbor); }
    }
    regions.push(r);
  }
  const found = regions.map((region) => {
    // the exact surfaces of the groups round it
    const near = new Set();
    for (const t of region) for (const e of ctx.adj[t]) { const o = owner[e.neighbor]; if (o >= 0 && !noFit[o]) near.add(o); }
    const around = [...near].sort((a, b) => a - b)
      .filter((h) => groups[h].maxDeviation <= tol && groups[h].fit).map((h) => groups[h].fit.surface);
    return splitExact(ctx, region, around, tol, REGROWN, MISSES);
  });
  const regrown = found.filter(Boolean).length;
  if (!regrown) return { groups, regrown: 0 };
  const added = [];
  found.forEach((f, i) => {
    if (!f) return;
    const painted = groups[owner[regions[i][0]]].painted;
    for (const t of regions[i]) owner[t] = -2;
    for (const [tris, s] of f.pieces) added.push(newGroup(0, tris, painted, s, ctx, 'regrown: an exact piece of a freeform region'));
    if (f.left.length) {
      added.push(newGroup(0, f.left.slice().sort((a, b) => a - b), painted, null, ctx, 'freeform (no surface fits it exactly)'));
    }
  });
  for (const g of groups) g.tris = g.tris.filter((t) => owner[t] !== -2);
  return { groups: renumber([...groups, ...added], owner), regrown };
}

export { findRoot };
