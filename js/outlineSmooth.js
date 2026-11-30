/**
 * outlineSmooth.js — how smooth the groups' outlines are, and a pass that smooths them (untessellator-rs
 * src/smooth.rs).
 *
 * A group's outline should be as smooth as its tolerance allows: a face's true edge is a smooth curve, and a jagged
 * outline (a staircase of facets along a tangent edge) is a worse face for an export than one a little further from
 * its surface. The measure is the boundary's turning: every mesh edge between two groups is boundary, and at each
 * vertex where a boundary curve just continues (two boundary edges meet) it turns by the angle between them. Vertices
 * where three or more boundary edges meet are corners, where faces meet, and do not count. The total, in turns, is 1
 * for a circular edge and grows with every zig-zag. The outline's length is the other measure: shorter is better.
 */

/** What a junction (three or more boundary edges at a vertex) or a loose end costs in the smoothing pass's score, in
 * radians: half a turn, so a move cannot buy smoothness by making corners. */
const CORNER = Math.PI;
/** A group stays connected when a facet leaves it: its facets next to the facet must reach each other within this
 * many steps through the group. */
const REACH = 64;
/** The most passes over the boundary. */
const PASSES = 20;

const dist = (P, a, b) => Math.hypot(P[a * 3] - P[b * 3], P[a * 3 + 1] - P[b * 3 + 1], P[a * 3 + 2] - P[b * 3 + 2]);

/** The turning (radians) at a boundary vertex v joined to a and b: pi less the angle between the two edges. */
function turningAt(P, v, a, b) {
  const x = [P[a * 3] - P[v * 3], P[a * 3 + 1] - P[v * 3 + 1], P[a * 3 + 2] - P[v * 3 + 2]];
  const y = [P[b * 3] - P[v * 3], P[b * 3 + 1] - P[v * 3 + 1], P[b * 3 + 2] - P[v * 3 + 2]];
  const nx = Math.hypot(...x), ny = Math.hypot(...y);
  if (!(nx > 0 && ny > 0)) return 0;
  return Math.PI - Math.acos(Math.max(-1, Math.min(1, (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / (nx * ny))));
}

/** The mesh's vertices (by exact position, ctx.vid) and edges, for local outline scores. */
function topology(ctx) {
  const n = ctx.count, vid = ctx.vid;
  const pos = new Float64Array(ctx.vertexCount * 3);
  for (let t = 0; t < n; t++) for (let k = 0; k < 3; k++) pos.set(ctx.corner(t, k), vid[t * 3 + k] * 3);
  const fan = Array.from({ length: ctx.vertexCount }, () => []);
  const edges = new Map();
  const edgeKey = (a, b) => Math.min(a, b) * ctx.vertexCount + Math.max(a, b);
  for (let t = 0; t < n; t++) {
    for (let k = 0; k < 3; k++) {
      fan[vid[t * 3 + k]].push(t);
      const key = edgeKey(vid[t * 3 + k], vid[t * 3 + (k + 1) % 3]);
      if (!edges.has(key)) edges.set(key, []);
      edges.get(key).push(t);
    }
  }
  // the facet across each edge (t * 3 + k: corners k, k + 1) when the edge is manifold, else -1
  const across = new Int32Array(n * 3).fill(-1);
  for (let t = 0; t < n; t++) {
    for (let k = 0; k < 3; k++) {
      const on = edges.get(edgeKey(vid[t * 3 + k], vid[t * 3 + (k + 1) % 3]));
      if (on.length === 2) across[t * 3 + k] = on[0] === t ? on[1] : on[0];
    }
  }
  return { vid, pos, fan, across };
}

/** The outline's score at vertex v: its turning if two boundary edges meet there, CORNER if one or three or more do. */
function scoreAt(topo, v, owner) {
  const { vid, pos, fan, across } = topo;
  const ends = [];
  for (const t of fan[v]) {
    for (let k = 0; k < 3; k++) {
      const a = vid[t * 3 + k], b = vid[t * 3 + (k + 1) % 3];
      if (a !== v && b !== v) continue;
      const nb = across[t * 3 + k];
      if (nb < 0 || owner[t] < 0 || owner[nb] < 0 || owner[t] === owner[nb]) continue;
      const w = a === v ? b : a;
      if (!ends.includes(w)) ends.push(w);
    }
  }
  if (!ends.length) return 0;
  return ends.length === 2 ? turningAt(pos, v, ends[0], ends[1]) : CORNER;
}

const scoreOf = (topo, t, owner) => scoreAt(topo, topo.vid[t * 3], owner) + scoreAt(topo, topo.vid[t * 3 + 1], owner)
  + scoreAt(topo, topo.vid[t * 3 + 2], owner);

/** The length of t's edges that are boundary. */
function edgeLength(topo, t, owner) {
  let len = 0;
  for (let k = 0; k < 3; k++) {
    const nb = topo.across[t * 3 + k];
    if (nb >= 0 && owner[nb] >= 0 && owner[t] >= 0 && owner[nb] !== owner[t]) {
      len += dist(topo.pos, topo.vid[t * 3 + k], topo.vid[t * 3 + (k + 1) % 3]);
    }
  }
  return len;
}

/** Group g's facets next to t still reach each other through g without t. */
function staysConnected(topo, t, g, owner) {
  const { across } = topo;
  const mine = [];
  for (let k = 0; k < 3; k++) { const nb = across[t * 3 + k]; if (nb >= 0 && owner[nb] === g) mine.push(nb); }
  if (mine.length < 2) return true;
  const seen = [mine[0]];
  const queue = [mine[0]];
  for (let qi = 0; qi < queue.length; qi++) {
    if (seen.length > REACH) return false;
    const f = queue[qi];
    for (let k = 0; k < 3; k++) {
      const nb = across[f * 3 + k];
      if (nb >= 0 && nb !== t && owner[nb] === g && !seen.includes(nb)) { seen.push(nb); queue.push(nb); }
    }
    if (mine.every((m) => seen.includes(m))) return true;
  }
  return mine.every((m) => seen.includes(m));
}

/** The total turning (in turns) and length of the boundary between the groups `owner` paints. */
export function outline(ctx, owner) {
  const topo = topology(ctx);
  const links = new Map();
  for (let t = 0; t < ctx.count; t++) {
    for (let k = 0; k < 3; k++) {
      const nb = topo.across[t * 3 + k];
      if (nb <= t || owner[t] < 0 || owner[nb] < 0 || owner[t] === owner[nb]) continue;
      const a = topo.vid[t * 3 + k], b = topo.vid[t * 3 + (k + 1) % 3];
      if (a === b) continue;
      if (!links.has(a)) links.set(a, new Set());
      if (!links.has(b)) links.set(b, new Set());
      links.get(a).add(b);
      links.get(b).add(a);
    }
  }
  let turning = 0, length = 0;
  for (const [v, l] of links) {
    for (const w of l) if (w > v) length += dist(topo.pos, v, w);
    if (l.size === 2) { const [a, b] = l; turning += turningAt(topo.pos, v, a, b); }
  }
  return { turns: turning / (2 * Math.PI), length };
}

/**
 * Smooths the groups' outlines: a boundary facet moves to the neighbouring group across one of its edges when that
 * group's surface holds it (every vertex within the exact bar, or that group's own deviation; facing along it), the
 * outline gets smoother or shorter there and neither rougher nor longer (the score at its corners, the length of its
 * boundary edges), and the group it leaves stays connected and not empty. Repeats until no move helps. The groups'
 * deviations are refitted on their own surfaces; returns how many facets moved.
 */
export function smoothOutlines(ctx, groups, owner) {
  const topo = topology(ctx);
  const exact = ctx.exact();
  const size = groups.map((g) => g.tris.length);
  const changed = new Uint8Array(groups.length);
  let moved = 0;
  for (let pass = 0; pass < PASSES; pass++) {
    let any = false;
    for (let t = 0; t < ctx.count; t++) {
      const a = owner[t];
      if (a < 0 || size[a] <= 1) continue;
      // neighbouring groups across t's edges, in edge order
      const cands = [];
      for (let k = 0; k < 3; k++) {
        const nb = topo.across[t * 3 + k];
        if (nb < 0) continue;
        const b = owner[nb];
        if (b >= 0 && b !== a && !cands.includes(b)) cands.push(b);
      }
      if (!cands.length) continue;
      const before = scoreOf(topo, t, owner);
      const long = edgeLength(topo, t, owner);
      let best = null;
      for (const b of cands) {
        const g = groups[b];
        if (!g.fit || !ctx.holds([t], g.fit.surface, Math.max(exact, g.maxDeviation))) continue;
        owner[t] = b;
        const after = scoreOf(topo, t, owner);
        const longer = edgeLength(topo, t, owner);
        owner[t] = a;
        // better in turning or length, and worse in neither
        const eps = 1e-9 * (1 + long);
        const better = (after < before - 1e-9 && longer <= long + eps) || (longer < long - eps && after <= before + 1e-9);
        if (better && (!best || after < best[0])) best = [after, b];
      }
      if (!best || !staysConnected(topo, t, a, owner)) continue;
      const b = best[1];
      owner[t] = b;
      size[a]--;
      size[b]++;
      changed[a] = changed[b] = 1;
      moved++;
      any = true;
    }
    if (!any) break;
  }
  if (!moved) return 0;
  for (const g of groups) g.tris = [];
  for (let t = 0; t < ctx.count; t++) if (owner[t] >= 0) groups[owner[t]].tris.push(t);
  groups.forEach((g, i) => {
    if (!changed[i] || !g.fit) return;
    const { fit, maxDeviation } = ctx.fitOn(g.tris, g.fit.surface);
    g.fit = fit;
    g.maxDeviation = maxDeviation;
  });
  return moved;
}
