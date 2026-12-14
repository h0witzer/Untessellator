/**
 * knit/own/check.js — the knitter's judging and writing on our own record (knit/own/build.js's OwnShape), in place of
 * OpenCASCADE's: rust/brep's checker (knit/brep.js judge) for closed, valid, every face tessellated, the volume and each
 * face's area integrated over its surface; the preview it tessellates for the faces off the mesh; rust/brep's writer
 * for the STEP. Each function answers what build.js's of the same name answers, so repair.js and index.js run as
 * they did on OCCT's shapes:
 *
 *   score          closed, valid, vol_err (against the mesh's volume plus the bulge), off_mesh, the solid to write
 *   patchProblems  the groups whose face is missing, invalid, used an edge alike with its neighbour (orient), off its
 *                  patch's mesh area (area), or bounded by a free edge (open)
 *   regionProblems the same for a region built alone, its edges to the rest of the part not free
 *   strayFaces     the groups whose face strays more than tol from the mesh
 *   buildPolyhedral, tidy, writeStep, compound
 *
 * The record is judged as one solid per piece of faces joined by edges; with an oriented mesh a piece whose volume is
 * negative (its faces toward its inside) is a void of the smallest piece holding it, written as that solid's shell.
 */

import { BODY_STRIDE } from '../mesh.js';
import { OFF_MESH, nearMesh, nearMeshWithin, LOOP_AREA_RATIO, FACETED_MAX_TRIANGLES, tooManyFacets } from '../build.js';
import { sub, cross, norm, unit } from '../geometry.js';
import { AnalyticSurface } from '../../subd/analytic.js';
import { unify } from './build.js';

const bump = (info, k, n = 1) => { info[k] = (info[k] ?? 0) + n; };
// problem kinds that say a face is bounded by a free edge, not that it is wrong
const OPEN_KINDS = new Set(['free_edge']);
const ORIENT_KINDS = new Set(['same_direction']);

// ── the record as solids ────────────────────────────────────────────────────────────────────────────────────────

/** The pieces of the record's faces (not dropped) joined by edges: [[face index]]. */
function pieces(shape) {
  const n = shape.faces.length, parent = Array.from({ length: n }, (_, i) => i);
  const find = (i) => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  const firstUse = new Map();
  shape.faces.forEach((f, fi) => {
    if (f.dropped) return;
    for (const b of f.bounds) for (const u of b.edges) {
      if (!firstUse.has(u.e)) firstUse.set(u.e, fi);
      else parent[find(fi)] = find(firstUse.get(u.e));
    }
  });
  const out = new Map();
  shape.faces.forEach((f, fi) => { if (!f.dropped) { const r = find(fi); (out.get(r) ?? out.set(r, []).get(r)).push(fi); } });
  return [...out.values()];
}

/**
 * One solid of the record's faces `faceIdx` (re-indexed: its own points, edges and faces), shells its [[face index]]
 * groups (the first its outside), flip: faces turned over (sense and loops reversed, a seam's pcurves swapped).
 */
function solidOf(shape, faceIdx, { name = null, shells = null, flip = null } = {}) {
  const fmap = new Map(faceIdx.map((f, i) => [f, i]));
  const vmap = new Map(), emap = new Map(), points = [], edges = [], edgeBack = [];
  const vtx = (v) => { if (!vmap.has(v)) { vmap.set(v, points.length); points.push(shape.points[v]); } return vmap.get(v); };
  const edgeOf = (e) => {
    if (emap.has(e)) return emap.get(e);
    const E = shape.edges[e], i = edges.length;
    emap.set(e, i);
    edgeBack.push(e);
    const o = { v0: vtx(E.v0), v1: vtx(E.v1), curve: E.curve, exact: E.exact,
      pcurves: E.pcurves.filter((p) => fmap.has(p.face)).map((p) => ({ face: fmap.get(p.face), pc: p.pc, rev: p.rev })) };
    if (E.seam && fmap.has(E.seam.face)) {
      const pcs = flip?.has(E.seam.face) ? [E.seam.pcurves[1], E.seam.pcurves[0]] : E.seam.pcurves;
      o.seam = { face: fmap.get(E.seam.face), pcurves: pcs };
    }
    edges.push(o);
    return i;
  };
  const faces = faceIdx.map((fi) => {
    const f = shape.faces[fi], fl = !!flip?.has(fi);
    return {
      params: f.params, sense: fl ? !f.sense : f.sense,
      bounds: f.bounds.map((b) => {
        const uses = b.edges.map((u) => ({ e: edgeOf(u.e), forward: u.forward }));
        return { outer: b.outer, edges: fl ? uses.reverse().map((u) => ({ e: u.e, forward: !u.forward })) : uses };
      }),
    };
  });
  const out = { name, tolerance: shape.tolerance, points, faces, edges };
  if (shells) out.shells = shells.map((s) => s.map((f) => fmap.get(f)));
  return { solid: out, faceBack: faceIdx, edgeBack };
}

/**
 * The record judged: one solid per piece (each piece's verdict alone, so a part of several is never "not connected"),
 * then the solids to write (voids into the pieces holding them). Cached on the shape.
 */
function judged(eng, shape, mesh, { preview = true } = {}) {
  if (shape._judged && (shape._judged.preview || !preview)) return shape._judged;
  const ps = pieces(shape);
  const parts = ps.map((fs) => solidOf(shape, fs));
  // shape face index of each report face (counted across the solids in order), and each solid's base
  const faceAt = [], edgeAt = [];
  for (const p of parts) { faceAt.push(...p.faceBack); edgeAt.push(p.edgeBack); }
  const base = [];
  parts.reduce((n, p) => { base.push(n); return n + p.faceBack.length; }, 0);
  // a record looser than the mesh bar (OFF_MESH x diagonal: its vertices and edges may then lie off the mesh) is no
  // solid of it, whatever else holds: not judged, its faces with the gaps past the bar invalid (and the checker spared a
  // tolerance spanning the part, which it can't afford: 00004316_028's 65 mm of 185 ran its memory out)
  const bar = OFF_MESH * shape.diag;
  if (shape.faceGap && shape.tolerance > bar) {
    const problems = [];
    faceAt.forEach((sf, i) => {
      if (1.5 * (shape.faceGap[sf] ?? 0) <= bar) return;
      const si = base.findLastIndex((b0) => b0 <= i);
      problems.push({ kind: 'tolerance_past_mesh', solid: si, face: i - base[si], value: 1.5 * shape.faceGap[sf], limit: bar, warning: false });
    });
    const report = { closed: false, valid: false, tessellated: false, problems, counts: { tolerance_past_mesh: problems.length }, untessellated: [],
      solids: parts.map(() => ({ volume: 0, faces: 0 })), areas: [], volume: 0, worst: {} };
    shape._judged = { report, preview: null, parts, pieces: ps, faceAt, edgeAt, base, ms: 0 };
    return shape._judged;
  }
  const doc = { diag: shape.diag, max_problems: 1000000, solids: parts.map((p) => p.solid) };
  globalThis.__judgeDoc?.(doc, parts);
  const t0 = performance.now();
  const { report, preview: pv } = eng.brep.judge(doc, { deflection: 1e-3, mesh: preview });
  const ms = performance.now() - t0;
  shape._judged = { report, preview: pv, parts, pieces: ps, faceAt, edgeAt, base, ms };
  return shape._judged;
}

/** The solids to write: each piece of positive volume, the voids (negative pieces, oriented meshes) in the smallest holding them. */
function solidsToWrite(shape, mesh, j, names = null) {
  const vols = (j.report.solids ?? []).map((s) => s.volume ?? 0);
  const ps = j.pieces;
  const outer = [], voids = [], flip = new Set();
  ps.forEach((fs, i) => {
    if (vols[i] >= 0) outer.push(i);
    else if (mesh?.oriented && ps.length > 1) voids.push(i);
    else { outer.push(i); for (const f of fs) flip.add(f); }      // inside out on its own: turned outward
  });
  const holder = new Map();
  if (voids.length && j.preview) {
    // which outer piece holds each void: a ray from one of its points through the outer piece's triangles (parity)
    const tri = new Map();
    const P = j.preview.positions, F = j.preview.face;
    for (let t = 0; t < F.length; t++) {
      const sf = j.faceAt[F[t]], piece = ps.findIndex((fs) => fs.includes(sf));
      (tri.get(piece) ?? tri.set(piece, []).get(piece)).push(t);
    }
    const inside = (piece, p) => {
      const d = unit([0.5773, 0.5774, 0.5775]);
      let n = 0;
      for (const t of tri.get(piece) ?? []) {
        const o = t * 9, a = [P[o], P[o + 1], P[o + 2]], b = [P[o + 3], P[o + 4], P[o + 5]], c = [P[o + 6], P[o + 7], P[o + 8]];
        if (rayHits(p, d, a, b, c)) n++;
      }
      return n % 2 === 1;
    };
    for (const vi of voids) {
      const e0 = shape.faces[ps[vi][0]].bounds[0]?.edges[0];
      const p = e0 ? shape.points[shape.edges[e0.e].v0] : null;
      let best = -1;
      for (const oi of outer) if (p && inside(oi, p) && (best < 0 || vols[oi] < vols[best])) best = oi;
      if (best >= 0) holder.set(vi, best);
      else { outer.push(vi); for (const f of ps[vi]) flip.add(f); }
    }
  }
  return outer.map((oi, k) => {
    const mine = [...holder].filter(([, h]) => h === oi).map(([v]) => ps[v]);
    const shells = mine.length ? [ps[oi], ...mine] : null;
    const name = names ? (names[k] ?? null) : null;
    return solidOf(shape, shells ? shells.flat() : ps[oi], { name, shells, flip: flip.size ? flip : null }).solid;
  });
}

/** Moller-Trumbore: whether the ray p + s d (s > 0) crosses triangle abc. */
function rayHits(p, d, a, b, c) {
  const e1 = sub(b, a), e2 = sub(c, a), h = cross(d, e2), det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
  if (Math.abs(det) < 1e-300) return false;
  const f = 1 / det, s = sub(p, a), u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
  if (u < 0 || u > 1) return false;
  const q = cross(s, e1), v = f * (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]);
  if (v < 0 || u + v > 1) return false;
  return f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) > 0;
}

// ── score ───────────────────────────────────────────────────────────────────────────────────────────────────────

export function score(eng, shape, mesh, { bulge = 0 } = {}) {
  const out = { edges: shape.edges?.length ?? 0, free_edges: 0, nonmanifold_edges: 0, shells: 0, closed: false, valid: false, vol_err: null };
  if (!shape?.own) return out;
  const j = judged(eng, shape, mesh);
  const r = j.report;
  if (r.error) { out.error = String(r.error).slice(0, 120); return out; }
  out.free_edges = r.counts?.free_edge ?? 0;
  out.nonmanifold_edges = r.counts?.nonmanifold_edge ?? 0;
  out.shells = j.pieces.length;
  const dropped = shape.faces.some((f) => f.dropped);
  out.closed = !!r.closed && !dropped && j.pieces.length >= 1;
  out.valid = out.closed && !!r.valid && !!r.tessellated;
  out.volume = Math.abs(r.volume);
  // faces off the mesh: any point of their tessellation past OFF_MESH x diagonal (score's few points per face, all of them)
  if (out.closed && out.valid && j.preview) {
    const off = new Set(), P = j.preview.positions, F = j.preview.face;
    const seen = new Set();
    for (let t = 0; t < F.length; t++) {
      const sf = j.faceAt[F[t]];
      if (off.has(sf)) continue;
      for (let k = 0; k < 3; k++) {
        const o = t * 9 + k * 3, key = `${P[o]},${P[o + 1]},${P[o + 2]}`;
        if (seen.has(key)) continue;
        seen.add(key);
        if (!nearMesh(mesh, [P[o], P[o + 1], P[o + 2]])) { off.add(sf); break; }
      }
    }
    out.offFaces = [...off];
    out.off_mesh = off.size;
  }
  const mv = mesh.volume();
  out.bulge = bulge;
  out.vol_err = mv ? Math.abs(out.volume - (Math.abs(mv) + bulge)) / Math.abs(mv) : null;
  out.solid = shape;
  out.analyzers = [j];
  out.judge_ms = j.ms;
  // each face's area, for patchProblems' area check
  const areas = r.areas ?? [];
  setRatios(shape, j, areas);
  return out;
}

// ── problems ────────────────────────────────────────────────────────────────────────────────────────────────────

function problemsOf(shape, j, faceOf, labels, ratios, { offFaces = null, boundary = null } = {}) {
  const r = j.report;
  // (a face merged from groups on one surface stands for all of them)
  const labelsOf = (sf) => { const f = shape.faces[sf]; return f ? (f.labels ?? [f.label]) : []; };
  const invalid = new Set(), orient = new Set(), opened = new Set(), present = new Set();
  for (const [g, fi] of faceOf) if (!shape.faces[fi]?.dropped) present.add(g);
  // a report face index -> shape face; a report edge -> shape edge
  const faceIn = (p) => (p.face !== undefined ? j.faceAt[j.base[p.solid] + p.face] : undefined);
  const edgeIn = (p) => (p.edge !== undefined ? j.edgeAt[p.solid]?.[p.edge] : undefined);
  const facesOfEdge = (e) => shape.faces.map((f, fi) => (f.bounds.some((b) => b.edges.some((u) => u.e === e)) ? fi : -1)).filter((fi) => fi >= 0);
  for (const p of r.problems ?? []) {
    if (p.warning) continue;
    const e = edgeIn(p);
    if (OPEN_KINDS.has(p.kind)) {
      if (boundary && e !== undefined && boundary.has(e)) continue;
      const sf = faceIn(p);
      if (sf !== undefined) for (const g of labelsOf(sf)) opened.add(g);
      continue;
    }
    if (p.kind === 'not_connected' || p.kind === 'unused_edge') continue;
    const targets = faceIn(p) !== undefined ? [faceIn(p)] : e !== undefined ? facesOfEdge(e) : [];
    for (const sf of targets) for (const g of labelsOf(sf)) (ORIENT_KINDS.has(p.kind) ? orient : invalid).add(g);
  }
  for (const [s, f] of r.untessellated ?? []) for (const g of labelsOf(j.faceAt[j.base[s] + f])) invalid.add(g);
  for (const sf of offFaces ?? []) for (const g of labelsOf(sf)) invalid.add(g);
  for (const f of shape.faces) if (f.dropped) for (const g of f.labels ?? [f.label]) present.delete(g);
  const area = new Set();
  for (const [f, q] of ratios ?? []) if (!(q >= 1 / LOOP_AREA_RATIO && q <= LOOP_AREA_RATIO)) area.add(f);
  const missing = new Set([...new Set(labels)].filter((g) => !present.has(g)));
  for (const f of invalid) orient.delete(f);
  const minus = (s, ...others) => new Set([...s].filter((x) => x !== undefined && !others.some((o) => o.has(x))));
  const out = { missing, invalid: minus(invalid), orient: minus(orient), area: minus(area, invalid, orient), open: minus(opened, invalid, orient) };
  Object.defineProperty(out, 'orientShare', { value: new Map([...out.orient].map((f) => [f, 1])) });
  return out;
}

export function patchProblems(eng, result, faceOf, labels, ratios, analyzers = null, { offFaces = null, boundary = null } = {}) {
  const j = analyzers?.[0] ?? judged(eng, result, null, { preview: false });
  return problemsOf(result, j, faceOf, labels, ratios, { offFaces, boundary });
}

export function regionProblems(eng, r, region) {
  const j = judged(eng, r.shape, null, { preview: false });
  fillRatios(r.shape, j);
  return problemsOf(r.shape, j, r.faceOf, [...region], r.shape.ratios, { boundary: r.boundaryEdges });
}

function fillRatios(shape, j) {
  setRatios(shape, j, j.report.areas ?? []);
}

/**
 * Each group's area ratio: the area of the faces standing for it over the painted area of the groups they stand for
 * (a face merged from groups on one surface stands for all of them, and one label's faces are summed).
 */
function setRatios(shape, j, areas) {
  shape.ratios.clear();
  if (!shape._patchArea) return;
  const built = new Map(), groupsOf = new Map();
  for (let i = 0; i < areas.length; i++) {
    const f = shape.faces[j.faceAt[i]], gs = f.labels ?? [f.label], key = gs.join(',');
    built.set(key, (built.get(key) ?? 0) + areas[i]);
    groupsOf.set(key, { gs, facet: f.facet });
  }
  for (const [key, a] of built) {
    const { gs, facet } = groupsOf.get(key);
    let ma = 0;
    for (const g of gs) ma += shape._patchArea.get(g) ?? 0;
    if (ma) for (const g of gs) shape.ratios.set(g, facet ? 1 : a / ma);
  }
}

export function strayFaces(eng, faceOf, labels, mesh, tol) {
  const shape = faceOf._shape, out = new Set();
  if (!shape) return out;
  const j = judged(eng, shape, mesh);
  if (!j.preview) return out;
  const want = new Map();
  // (a face merged from groups on one surface: all of them)
  for (const g of labels) { const fi = faceOf.get(g); if (fi !== undefined) (want.get(fi) ?? want.set(fi, []).get(fi)).push(g); }
  const P = j.preview.positions, F = j.preview.face, lim = Math.min(tol, OFF_MESH * mesh.diag);
  for (let t = 0; t < F.length; t++) {
    const sf = j.faceAt[F[t]], gs = want.get(sf);
    if (gs === undefined || out.has(gs[0])) continue;
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      if (!nearMeshWithin(mesh, [P[o], P[o + 1], P[o + 2]], lim)) { for (const g of gs) out.add(g); break; }
    }
  }
  return out;
}

// ── the mesh as facets, tidy, writing ───────────────────────────────────────────────────────────────────────────

export function buildPolyhedral(eng, mesh) {
  const { V, T } = mesh;
  if (T.length > FACETED_MAX_TRIANGLES) throw tooManyFacets(T.length);
  const info = {}, points = [], vid = new Map(), edges = [], pending = new Map(), faces = [];
  const vert = (v, bd) => { const k = v * BODY_STRIDE + bd; if (!vid.has(k)) { vid.set(k, points.length); points.push(V[v]); } return vid.get(k); };
  for (let t = 0; t < T.length; t++) {
    const q = T[t].map((v) => V[v]), nrm = cross(sub(q[1], q[0]), sub(q[2], q[0]));
    if (norm(nrm) <= 1e-12 * mesh.diag * mesh.diag) { bump(info, 'facet_degenerate'); continue; }
    const bd = mesh.body[t], uses = [];
    for (let k = 0; k < 3; k++) {
      // one edge per paired mesh edge (mesh.across: a non-manifold mesh edge is two pairs, two edges), as build.js's
      const u = T[t][k], v = T[t][(k + 1) % 3], a = vert(u, bd), b = vert(v, bd), id = mesh.eid(u, v);
      let e = pending.get(t * 2 ** 26 + id);
      if (e !== undefined) pending.delete(t * 2 ** 26 + id);
      else {
        const d = sub(points[b], points[a]), L = norm(d);
        e = edges.length;
        edges.push({ v0: a, v1: b, curve: null, exact: { line: { o: points[a], d: L > 0 ? d.map((x) => x / L) : [1, 0, 0], len: L } }, pcurves: [] });
        const n = mesh.across(t, u, v);
        if (n >= 0) pending.set(n * 2 ** 26 + id, e);
      }
      uses.push({ e, forward: edges[e].v0 === a });
    }
    const S = new AnalyticSurface('plane', { origin: q[0], normal: unit(nrm) }, q);
    faces.push({ label: -1 - t, facet: true, params: S.stepParams(), sense: true, bounds: [{ outer: true, edges: uses }] });
    bump(info, 'facet_faces');
  }
  return { shape: { own: true, points, faces, edges, tolerance: 1e-7 * mesh.diag, diag: mesh.diag, ratios: new Map(), info, faceted: true }, info };
}

/**
 * build.js tidy's ShapeUpgrade_UnifySameDomain pass on our record (own/build.js unify): adjacent faces on one surface
 * merged, edges on one line or circle joined, with the same tolerances; kept only when the solid stays closed, valid,
 * within the volume bar and on the mesh, and its tolerance is no looser. Small faces are not removed yet.
 */
export function tidy(eng, shape, mesh, info, { bulge = 0 } = {}) {
  if (!shape?._pre) return shape;
  let rec;
  try { rec = unify(shape, mesh, { lin: 1e-7 * mesh.diag, ang: 1e-9 }); } catch (err) { info.tidy_unify_error = String(err?.message ?? err).slice(0, 80); return shape; }
  if (!rec) return shape;
  rec._mesh = shape._mesh;
  rec._patchArea = shape._patchArea;
  const sc = score(eng, rec, mesh, { bulge });
  if (!(sc.closed && sc.valid && sc.vol_err !== null && sc.vol_err < 0.01 && !sc.off_mesh)) { bump(info, 'tidy_rejected'); return shape; }
  if (rec.tolerance > shape.tolerance * 1.01) { bump(info, 'tidy_rejected_loose'); return shape; }
  if (rec._unified.faces) info.tidy_unified_faces = rec._unified.faces;
  if (rec._unified.edges) info.tidy_unified_edges = rec._unified.edges;
  return rec;
}

/** The STEP text of a record (score's solid, or compound's), named solids when names are given. */
export function writeStep(eng, shape, { names = null, part = 'Part' } = {}) {
  const docs = shape.compound ?? [shape];
  const solids = [];
  let k = 0;
  for (const s of docs) {
    const j = s._judged ?? judged(eng, s, null, { preview: true });
    const out = solidsToWrite(s, s._mesh ?? { oriented: true }, j, names ? names.slice(k) : null);
    k += out.length;
    solids.push(...out);
  }
  return eng.brep.step({ name: part, solids: solids.map(({ name, ...rest }, i) => ({ ...rest, name: name ?? (names?.[i] ?? `Body ${i + 1}`) })) });
}

/** How many solids the record writes (its pieces less its voids). */
export function solidCount(eng, shape) {
  if (shape.compound) return shape.compound.reduce((n, s) => n + solidCount(eng, s), 0);
  const j = shape._judged ?? judged(eng, shape, null, { preview: true });
  return solidsToWrite(shape, shape._mesh ?? { oriented: true }, j).length;
}

/** Several bodies' records as one, for writeStep. */
export function compound(eng, shapes) {
  return { own: true, compound: shapes.filter(Boolean), faces: [], edges: [], points: [] };
}

/**
 * The solid tessellated for the studio's preview (knit/preview.js previewMesh's form): our checker's own triangles,
 * each face's type, the edges along the tessellation's boundary (seams left out); several bodies' records in turn.
 */
export function previewMesh(eng, shape, deflection) {
  const parts = shape.compound ?? [shape];
  const pos = [], nrm = [], face = [], edges = [], types = [];
  let base = 0;
  for (const s of parts) {
    const diag = s.diag || 1;
    let j = s._judged;
    if (!j?.preview || Math.abs((deflection / diag) - 1e-3) > 1e-9) {
      const ps = pieces(s), solids = ps.map((fs) => solidOf(s, fs).solid);
      const { report, preview } = eng.brep.judge({ diag, solids }, { deflection: deflection / diag, mesh: true });
      j = { report, preview };
    }
    const p = j.preview;
    pos.push(p.positions); nrm.push(p.normals); edges.push(p.edges);
    face.push(Int32Array.from(p.face, (f) => f + base));
    types.push(...p.types);
    base += p.types.length;
  }
  const cat = (arrs, T) => { const n = arrs.reduce((a, x) => a + x.length, 0), out = new T(n); let o = 0; for (const x of arrs) { out.set(x, o); o += x.length; } return out; };
  return { positions: cat(pos, Float32Array), normals: cat(nrm, Float32Array), face: cat(face, Int32Array), edges: cat(edges, Float32Array), types, faces: types.length };
}

/** A body's record as text, for the worker to post and a later run to take back (readBrep): the caches left out. */
export function brepText(eng, shape) {
  return JSON.stringify(shape, (k, v) => (k.startsWith('_') || k === 'ratios' ? undefined : v));
}

/** brepText's record back. */
export function readBrep(eng, text) {
  const shape = JSON.parse(text);
  shape.ratios = new Map();
  return shape;
}
