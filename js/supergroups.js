/**
 * supergroups.js — face groups that lie on one surface (untessellator-rs src/supergroup.rs).
 *
 * JOINING. Neighbouring groups that one surface holds are one face split in painting, and become one group carrying
 * that surface (joinNeighbours).
 *
 * SUPERGROUPS. Groups still apart on one surface (a gear's teeth, the pieces of a hole a slot cuts through) are a
 * supergroup, whose surface an export can write once; its members take that surface, and its type, as their own
 * (findSupergroups, adoptShared). A supergroup's surface holds every vertex of every member, within the exactness of
 * the members' own fits: on a tessellated cone a narrow strip can fit a plane or a cylinder on its own, and only its
 * neighbours on the cone show what it is.
 *
 * Candidate surfaces come from each group's own fit, and from the joint fit of groups that repeat round an axis (a
 * gear's teeth): such copies often lie on one surface of revolution about that axis. Each candidate collects the
 * groups lying on it; the candidate holding the most area wins and its groups are taken, then the next.
 */

import { TYPES, findRoot, doubtRel, surfaceOf } from './paintContext.js';
import { takeSurface } from './paintRefine.js';
import { dot, sub, cross, norm, normalize } from './meshCore.js';

/** A group lies on a surface when every vertex is within this many times its own fit's largest deviation of it, and
 * never less than the tolerance; but never past the bar of its own verdict. */
export const ON_FACTOR = 4;
/** Lengths (x the diagonal) and angles (radians) within which two surfaces are copies about an axis. */
export const COPY_LEN = 1e-3;
export const COPY_ANGLE = 0.5 * Math.PI / 180;
/** Copies of one surface round an axis, at least this many, are fitted jointly as a candidate. */
export const COPIES_MIN = 3;
/** Axes tried for copies: those of this many of the part's largest coaxial families of cylinders, cones and tori. */
export const COPY_AXES = 5;
/** The most a facet may tilt from a curved surface it lies on (facesAlongCoarse), in degrees. */
const MAX_CHORD_TILT = 45;

const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const neg = (a) => [-a[0], -a[1], -a[2]];
const parallel = (a, b, angle) => Math.abs(dot(a, b)) >= Math.cos(angle);

/** The surface's smallest radius of curvature at p (null: flat). */
function curvatureRadius(s, p) {
  const q = s.params;
  switch (s.type) {
    case 'plane': return null;
    case 'cylinder': case 'sphere': return q.radius;
    case 'torus': return q.minorRadius;
    default: {
      const v = sub(p, q.apex);
      const off = norm(sub(v, scale(q.axis, dot(v, q.axis))));
      return off / Math.max(Math.cos(q.halfAngle), 1e-9);
    }
  }
}

/**
 * facesAlong, allowing for a coarse mesh of a small radius: a facet with its corners on a curved surface tilts from
 * its normal by up to about half the angle it spans there, asin(edge / 2r), which on a small hole is past growth's
 * angle; each facet may tilt that far, up to MAX_CHORD_TILT (a flat cap triangulated from its rim faces 90 degrees off
 * and stays out). Only for a group already painted as the surface's type lying on it.
 */
function facesAlongCoarse(ctx, tris, s) {
  const base = Math.acos(ctx.cosTol);
  for (const t of tris) {
    if (ctx.degenerate[t]) continue;
    const c = ctx.centroid(t);
    const r = curvatureRadius(s, c);
    let tilt = base;
    if (r !== null) {
      let edge = 0;
      for (let k = 0; k < 3; k++) edge = Math.max(edge, norm(sub(ctx.corner(t, k), ctx.corner(t, (k + 1) % 3))));
      tilt = Math.min(Math.max(base, Math.asin(Math.min(edge / (2 * r), 1))), MAX_CHORD_TILT * Math.PI / 180);
    }
    if (Math.abs(dot(ctx.normal(t), s.normal(c))) < Math.cos(tilt)) return false;
  }
  return true;
}

/** The tolerance for a group whose own fit is off by `own` (NaN: no fit). */
function onTol(ctx, own) {
  if (!Number.isFinite(own)) own = 0;
  const tol = Math.max(ON_FACTOR * own, ctx.exact());
  const bar = [ctx.onRel, doubtRel(ctx.onRel)].map((b) => b * ctx.diagonal).find((b) => own <= b);
  return bar === undefined ? tol : Math.min(tol, bar);
}

/**
 * A surface described about a candidate axis: what a rotation about the axis keeps (shape, the height and distance
 * of a reference point, a direction in the cylindrical frame there). null when the surface is symmetric about it.
 */
function place(s, p, a, len, angle) {
  const q0 = s.params;
  let q, d, flip, shape;
  switch (s.type) {
    case 'plane':
      q = sub(p, scale(q0.normal, dot(sub(p, q0.origin), q0.normal)));
      d = q0.normal; flip = true; shape = [];
      break;
    case 'cylinder': {
      const { axis, axisPoint: point } = q0;
      const b = dot(axis, a);
      const w = sub(point, p);
      if (1 - b * b < 1e-12) q = add(point, scale(axis, -dot(w, axis)));
      else q = add(point, scale(axis, (b * dot(a, w) - dot(axis, w)) / (1 - b * b)));   // its axis point nearest the line
      d = axis; flip = true; shape = [q0.radius];
      break;
    }
    case 'cone': q = q0.apex; d = q0.axis; flip = false; shape = [q0.halfAngle]; break;
    case 'sphere': q = q0.center; d = null; flip = false; shape = [q0.radius]; break;
    default: q = q0.center; d = q0.axis; flip = true; shape = [q0.majorRadius, q0.minorRadius];
  }
  const w = sub(q, p);
  const z = dot(w, a);
  const rv = sub(w, scale(a, z));
  const r = norm(rv);
  let eR;
  if (r > len) eR = scale(rv, 1 / r);
  else {
    if (!d) return null;
    const pp = sub(d, scale(a, dot(d, a)));
    if (norm(pp) < Math.sin(angle)) return null;
    eR = normalize(pp);
  }
  const eT = cross(a, eR);
  return { type: s.type, shape, z, r: r > len ? r : 0, dir: d ? [[dot(d, a), dot(d, eR), dot(d, eT)], flip] : null };
}

function samePlaced(x, y, len, angle) {
  if (x.type !== y.type || Math.abs(x.z - y.z) > len || Math.abs(x.r - y.r) > len) return false;
  const shapeTol = x.type === 'cone' ? angle : len;
  for (let i = 0; i < Math.min(x.shape.length, y.shape.length); i++) if (Math.abs(x.shape[i] - y.shape[i]) > shapeTol) return false;
  if (!x.dir && !y.dir) return true;
  if (!x.dir || !y.dir) return false;
  const [u, flip] = x.dir, v = y.dir[0];
  const close = (w) => [0, 1, 2].every((i) => Math.abs(u[i] - w[i]) <= angle);
  return close(v) || (flip && close(neg(v)));
}

/** Candidate axes: lines shared by the part's cylinders, cones and tori, largest families by area first. */
function copyAxes(ctx, groups, len, angle) {
  const lines = [];
  for (const g of groups) {
    if (!g.fit || !['cylinder', 'cone', 'torus'].includes(g.fit.type)) continue;
    const p = g.fit.params;
    const axis = p.axis, point = g.fit.type === 'cylinder' ? p.axisPoint : g.fit.type === 'cone' ? p.apex : p.center;
    const area = ctx.area(g.tris);
    const found = lines.find(([a, q]) => {
      const d = sub(point, q);
      return parallel(a, axis, angle) && norm(sub(d, scale(a, dot(d, a)))) <= len;
    });
    if (found) found[2] += area;
    else lines.push([normalize(axis), point, area]);
  }
  return lines.map((l, i) => [l, i]).sort((x, y) => y[0][2] - x[0][2] || x[1] - y[1])
    .slice(0, COPY_AXES).map(([l]) => [l[0], l[1]]);
}

/** Sets of typed groups that are copies of one surface round one of the part's axes. */
function copySets(ctx, groups) {
  const len = COPY_LEN * ctx.diagonal, angle = COPY_ANGLE;
  const sets = [];
  for (const [a, p] of copyAxes(ctx, groups, len, angle)) {
    const placed = groups.map((g) => (g.fit ? place(g.fit.surface, p, a, len, angle) : null));
    const taken = new Uint8Array(groups.length);
    for (let i = 0; i < groups.length; i++) {
      const x = placed[i];
      if (!x || taken[i]) continue;
      const copies = [];
      for (let j = i; j < groups.length; j++) if (!taken[j] && placed[j] && samePlaced(x, placed[j], len, angle)) copies.push(j);
      if (copies.length >= COPIES_MIN) {
        for (const j of copies) taken[j] = 1;
        sets.push(copies);
      }
    }
  }
  return sets;
}

/** The simplest primitive that holds every vertex of `tris` within the tolerance of members of deviation `own`. */
function jointFit(ctx, tris, own) {
  const tol = onTol(ctx, own);
  for (const k of TYPES) {
    const f = ctx.fitAs(k, tris);
    if (f && ctx.worstDistance(tris, f.surface, tol) <= tol && ctx.facesAlong(tris, f.surface)) return f.surface;
  }
  return null;
}

/** Candidate surfaces: each group's fit, then each set of copies' joint fit. */
function candidates(ctx, groups) {
  const out = groups.filter((g) => g.fit).map((g) => g.fit.surface);
  for (const set of copySets(ctx, groups)) {
    const tris = set.flatMap((m) => groups[m].tris);
    const own = set.reduce((m, g) => Math.max(m, groups[g].maxDeviation), 0);
    const s = jointFit(ctx, tris, own);
    if (s) out.push(s);
  }
  return out;
}

/**
 * A group lies on a surface: every vertex within its tolerance (onTol), every facet facing along it. A group whose
 * own fit is likely wrong gets no tolerance from it: it lies on a surface only exactly, as a piece of a neighbour's
 * face painted with the wrong type does.
 */
function liesOn(ctx, g, s) {
  const tol = g.maxDeviation > doubtRel(ctx.onRel) * ctx.diagonal ? ctx.exact() : onTol(ctx, g.maxDeviation);
  return g.tris.length > 0 && ctx.worstDistance(g.tris, s, tol) <= tol
    && (ctx.facesAlong(g.tris, s) || (g.kind === s.type && facesAlongCoarse(ctx, g.tris, s)));
}

/** For each candidate, the groups lying on it. */
const holdings = (ctx, groups, cands) => cands.map((s) => groups.map((g, i) => i).filter((i) => liesOn(ctx, groups[i], s)));

/** The supergroups of a painted part (after joinNeighbours: what is left are groups apart on one surface). */
export function findSupergroups(ctx, groups) {
  const cands = candidates(ctx, groups);
  const held = holdings(ctx, groups, cands);
  const area = groups.map((g) => ctx.area(g.tris));
  const free = new Uint8Array(groups.length).fill(1);
  const used = new Uint8Array(cands.length);
  const out = [];
  const on = (g, s) => ctx.worstDistance(groups[g].tris, s) <= ctx.exact();
  for (;;) {
    // the candidate holding the most area of the groups still free wins, then the next
    let best = null;
    held.forEach((h, c) => {
      if (used[c]) return;
      const members = h.filter((g) => free[g]);
      if (members.length < 2) return;
      const a = members.reduce((s, g) => s + area[g], 0);
      if (!best || a > best[0]) best = [a, c];
    });
    if (!best) break;
    const c = best[1];
    let members = held[c].filter((g) => free[g]);
    const s0 = cands[c];
    // the members' joint fit when it holds them as well, else the candidate itself
    const settle = (ms) => {
      const tris = ms.flatMap((g) => groups[g].tris);
      const d0 = ctx.worstDistance(tris, s0);
      const f = ctx.fitAs(s0.type, tris);
      if (f) {
        const d = ctx.worstDistance(tris, f.surface);
        const holdsAll = ms.every((g) => { const tol = onTol(ctx, groups[g].maxDeviation); return ctx.worstDistance(groups[g].tris, f.surface, tol) <= tol; });
        if (d <= d0 && holdsAll && facesAlongCoarse(ctx, tris, f.surface)) return [f.surface, d];
      }
      return [s0, d0];
    };
    let [surface, maxDeviation] = settle(members);
    // never doubtful members with members on the surface: those of the largest member's verdict stay
    let lead = members[0];
    for (const g of members) if (area[g] > area[lead] || (area[g] === area[lead] && g < lead)) lead = g;
    const leadOn = on(lead, surface);
    if (members.some((g) => on(g, surface) !== leadOn)) {
      members = members.filter((g) => on(g, surface) === leadOn);
      if (members.length < 2) { used[c] = 1; continue; }
      [surface, maxDeviation] = settle(members);
    }
    for (const g of members) free[g] = 0;
    out.push({ id: 0, surface, maxDeviation, members });
  }
  out.sort((a, b) => a.members[0] - b.members[0]);
  out.forEach((s, id) => { s.id = id; });
  return out;
}

/** Members of a supergroup take its surface (and so its type) as their own; each member's `supergroup` is set. */
export function adoptShared(ctx, groups, supergroups) {
  let adopted = 0;
  for (const sg of supergroups) {
    for (const m of sg.members) {
      groups[m].supergroup = sg.id;
      takeSurface(ctx, groups[m], sg.surface, 'shared: its supergroup\'s surface');
      adopted++;
    }
  }
  return adopted;
}

/** A supergroup's deviation is its members' worst on its surface: refreshed after they take facets. */
export function refreshSupergroups(supergroups, groups) {
  for (const sg of supergroups) sg.maxDeviation = sg.members.reduce((m, g) => Math.max(m, groups[g].maxDeviation), 0);
}

/**
 * JOINING, before supergroups. Neighbouring groups (sharing mesh edges below the surface type's crease) that one
 * surface holds are one face split in painting, and become one group carrying that surface. The surfaces tried are
 * the supergroups' candidates, and a group lies on one as a supergroup's member does. Neighbours join only with one
 * verdict on the surface (on it with on it, doubtful with doubtful). The candidate whose joinable neighbours hold the
 * most area joins them first, then the next. Returns {groups (renumbered: a joined group takes its first member's
 * place), joined}.
 */
export function joinNeighbours(ctx, groups, owner) {
  const n = groups.length;
  // touching groups, with the steepest edge between them
  const steepest = new Map();
  groups.forEach((g, a) => {
    for (const t of g.tris) {
      for (const e of ctx.adj[t]) {
        const o = owner[e.neighbor];
        if (o < 0 || o === a) continue;
        const key = Math.min(a, o) * n + Math.max(a, o);
        steepest.set(key, Math.max(steepest.get(key) ?? 0, e.angle));
      }
    }
  });
  if (!steepest.size) return { groups, joined: 0 };
  const area = groups.map((g) => ctx.area(g.tris));
  const cands = candidates(ctx, groups);
  const held = holdings(ctx, groups, cands);
  const verdict = (g, s) => {
    const d = ctx.worstDistance(g.tris, s) / ctx.diagonal;
    return d <= ctx.onRel ? 0 : d <= doubtRel(ctx.onRel) ? 1 : 2;
  };
  // the touching pieces (two groups or more) of the free groups a candidate holds
  const pieces = (c, free) => {
    const s = cands[c];
    const crease = ctx.creaseFor(s.type);
    const members = held[c].filter((g) => free[g]);
    if (members.length < 2) return [];
    const cls = new Map(members.map((g) => [g, verdict(groups[g], s)]));
    const rep = Array.from({ length: n }, (_, i) => i);
    for (let i = 0; i < members.length; i++) {
      for (let j = i + 1; j < members.length; j++) {
        const a = members[i], b = members[j];
        const angle = steepest.get(a * n + b);
        if (angle !== undefined && angle < crease && cls.get(a) === cls.get(b)) {
          const ra = findRoot(rep, a), rb = findRoot(rep, b);
          rep[Math.max(ra, rb)] = Math.min(ra, rb);
        }
      }
    }
    const byRoot = new Map();
    for (const g of members) {
      const r = findRoot(rep, g);
      if (!byRoot.has(r)) byRoot.set(r, []);
      byRoot.get(r).push(g);
    }
    return [...byRoot].sort((x, y) => x[0] - y[0]).map(([, p]) => p).filter((p) => p.length >= 2);
  };
  const free = new Uint8Array(n).fill(1);
  const joins = [];
  for (;;) {
    let best = null;
    for (let c = 0; c < cands.length; c++) {
      const p = pieces(c, free);
      const a = p.flat().reduce((s, g) => s + area[g], 0);
      if (a > 0 && (!best || a > best[0])) best = [a, c, p];
    }
    if (!best) break;
    for (const piece of best[2]) {
      for (const g of piece) free[g] = 0;
      joins.push([piece, cands[best[1]]]);
    }
  }
  if (!joins.length) return { groups, joined: 0 };
  const joined = joins.reduce((s, [p]) => s + p.length - 1, 0);
  const joinOf = new Array(n).fill(-1);
  joins.forEach(([piece], j) => { for (const g of piece) joinOf[g] = j; });
  const out = [];
  for (let r = 0; r < n; r++) {
    let g;
    const j = joinOf[r];
    if (j < 0) g = groups[r];
    else if (joins[j][0][0] !== r) continue;
    else {
      const [piece, candidate] = joins[j];
      const members = piece.map((m) => groups[m]);
      const tris = members.flatMap((m) => m.tris).sort((a, b) => a - b);
      // the joined group's own fit, of the candidate's type, when it holds the group at least as closely and each
      // member as a candidate must: the candidate only had to hold them within their tolerances
      const d0 = ctx.worstDistance(tris, candidate);
      const f = ctx.fitAs(candidate.type, tris);
      const refit = f && ctx.worstDistance(tris, f.surface, d0) <= d0 && members.every((m) => liesOn(ctx, m, f.surface)) ? f.surface : null;
      let largest = members[0];
      for (const m of members) if (m.tris.length >= largest.tris.length) largest = m;   // the last of the largest
      g = { id: 0, tris, painted: largest.painted, kind: null, fit: null, maxDeviation: NaN, typedBy: '', supergroup: null };
      takeSurface(ctx, g, refit ?? candidate, 'joined: neighbours on one surface');
    }
    g.id = out.length;
    for (const t of g.tris) owner[t] = g.id;
    out.push(g);
  }
  return { groups: out, joined };
}

/**
 * Members of one supergroup that share an edge are one face: joined into the first of them, on the supergroup's
 * surface (outline smoothing, after the supergroups are found, can bring two members together). Groups are
 * renumbered (empty ones dropped), supergroups left with one member dissolved, `owner` follows. Returns {groups,
 * supergroups, joined}.
 */
export function joinTouchingMembers(ctx, groups, supergroups, owner) {
  const rep = groups.map((_, i) => i);
  for (let t = 0; t < ctx.count; t++) {
    for (const e of ctx.adj[t]) {
      const a = owner[t], b = owner[e.neighbor];
      if (a < 0 || b < 0 || a === b) continue;
      if (groups[a].supergroup !== null && groups[a].supergroup === groups[b].supergroup) {
        const ra = findRoot(rep, a), rb = findRoot(rep, b);
        rep[Math.max(ra, rb)] = Math.min(ra, rb);
      }
    }
  }
  const roots = groups.map((_, g) => findRoot(rep, g));
  const joined = roots.filter((r, g) => r !== g).length;
  const took = new Set();
  roots.forEach((r, g) => {
    if (r === g) return;
    groups[r].tris.push(...groups[g].tris);
    groups[g].tris = [];
    took.add(r);
  });
  for (const r of [...took].sort((a, b) => a - b)) {
    const g = groups[r];
    g.tris.sort((a, b) => a - b);
    takeSurface(ctx, g, supergroups[g.supergroup].surface, 'joined: touching members of one supergroup');
  }
  // renumbered: the groups still holding facets
  const id = new Array(groups.length).fill(-1);
  const out = [];
  groups.forEach((g, i) => {
    if (!g.tris.length) return;
    id[i] = out.length;
    g.id = out.length;
    for (const t of g.tris) owner[t] = g.id;
    out.push(g);
  });
  // supergroups keep their members still apart; one left is no supergroup
  const kept = [];
  for (const sg of supergroups) {
    const m = [...new Set(sg.members.map((g) => id[roots[g]]).filter((g) => g >= 0))].sort((a, b) => a - b);
    if (m.length >= 2) kept.push({ ...sg, id: kept.length, members: m });
  }
  for (const g of out) g.supergroup = null;
  for (const sg of kept) for (const g of sg.members) out[g].supergroup = sg.id;
  return { groups: out, supergroups: kept, joined };
}

export { surfaceOf };
