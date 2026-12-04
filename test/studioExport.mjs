/**
 * studioExport.mjs — the studio's auto-paint and STEP export on mesh files, headless: the same code
 * (js/autoPaint.js, js/knit) and settings. What it writes is what the studio's Export STEP would download after one
 * Auto-paint with the default settings.
 *
 * Usage:  node test/studioExport.mjs <out dir> <file.stl> [<file.stl> ...] [--dump] [--no-axes] [--repair]
 *
 * --bodies: the studio's bodies (js/bodies.js findBodies on the welded mesh): each body's triangles turned to face out
 * (a void's in), each body built on its own, as the studio's export does with several; --dump also writes <name>.bodies
 * (Int32, a body per triangle).
 *
 * --repair: the studio's flow when that export is not every face analytic: press Repair (knit/index.js
 * repairGroups with the worker's defaults, every move it keeps applied) and Export STEP again. The STEP is the
 * second export unless it is worse than the first (compareExports), when the studio undoes Repair's changes and
 * the first is kept; the row has both (`first`, `after`), which was kept (`kept`) and the kept moves (`repair`).
 *
 * Per file: <name>.step and <name>.json (the knitter's report, groups by type, timings). The mesh is
 * centred as js/stlLoader.js does and moved back for the export, as the studio does. --synthetic: where
 * <file>.src exists next to the STL (js/meshRepair.js's src, as test/meshDamage.mjs writes it), triangles with
 * src -1 (hole caps) are never painted (as the studio's auto-paint skips them), then join the group most of the input
 * triangles around them are in, so a flat cap on a curved face does not make its group inexact; they go to the
 * knitter in that group, with the vertices only caps use
 * moved onto that group's fitted surface (a cap's centre would otherwise sit inside a curved face). --dump also writes
 * the painted part as test/knit.mjs input: <name>.pos (float32 soup), <name>.fid (group per triangle) and
 * <name>.fits.json, so the export can be rerun without painting again (positions in float32, so a rerun
 * can differ slightly from the run that wrote them).
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';

import { preparePaintPositions } from '../js/paintCore.js';
import { autoPaint } from '../js/autoPaint.js';
import { loadOcct, knitSolid, repairGroups, writeStep, compareExports } from '../js/knit/index.js';
import { distNormal } from '../js/knit/geometry.js';
import { findBodies } from '../js/bodies.js';

const args = process.argv.slice(2);
const flag = (name, dflt) => { const i = args.indexOf(name); if (i < 0) return dflt; const v = args[i + 1]; args.splice(i, 2); return v; };
const DEADLINE = Number(flag('--deadline', '150'));   // the studio's EXPORT_DEADLINE_S
const DUMP = args.includes('--dump');
const NO_AXES = args.includes('--no-axes');
const SYNTHETIC = args.includes('--synthetic');
const REPAIR = args.includes('--repair');
const BODIES = args.includes('--bodies');
if (BODIES) args.splice(args.indexOf('--bodies'), 1);
if (REPAIR) args.splice(args.indexOf('--repair'), 1);
if (SYNTHETIC) args.splice(args.indexOf('--synthetic'), 1);
if (NO_AXES) args.splice(args.indexOf('--no-axes'), 1);
if (DUMP) args.splice(args.indexOf('--dump'), 1);
const [OUT, ...FILES] = args;
if (!OUT || !FILES.length) { console.error('usage: node test/studioExport.mjs <out dir> <file.stl> ...'); process.exit(2); }
mkdirSync(OUT, { recursive: true });

/** Triangle soup (float32, as three.js holds it) from a binary or ASCII STL. */
function readStl(path) {
  const buf = readFileSync(path);
  const n = buf.length >= 84 ? buf.readUInt32LE(80) : 0;
  if (buf.length === 84 + 50 * n) {
    const P = new Float32Array(n * 9);
    for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) P[t * 9 + k] = buf.readFloatLE(84 + 50 * t + 12 + 4 * k);
    return P;
  }
  const vs = [...buf.toString('utf8').matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)].map((m) => [+m[1], +m[2], +m[3]]);
  return Float32Array.from(vs.flat());
}

const oc = await loadOcct();
for (const file of FILES) {
  const name = basename(file).replace(/\.[^.]+$/, '');
  const t0 = performance.now();
  const raw = readStl(file);
  // centred on the bounding box, in float32, as js/stlLoader.js setupGeometry does
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < raw.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], raw[i + k]); hi[k] = Math.max(hi[k], raw[i + k]); }
  const offset = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
  const centred = Float32Array.from(raw, (v, i) => v - offset[i % 3]);
  const mesh = preparePaintPositions(Float64Array.from(centred));
  const { facets, adjacency } = mesh;
  // --synthetic: hole caps (src -1) are never painted
  const srcPath = file.replace(/\.[^.]+$/, '.src');
  const srcBuf = SYNTHETIC && existsSync(srcPath) ? readFileSync(srcPath) : null;
  const src = srcBuf ? new Int32Array(srcBuf.buffer.slice(srcBuf.byteOffset, srcBuf.byteOffset + srcBuf.length)) : null;
  const result = await autoPaint(mesh, { skip: src ? Uint8Array.from(src, (v) => (v < 0 ? 1 : 0)) : null });
  const owner = result.owner;
  const paintSecs = (performance.now() - t0) / 1000;
  if (src) {
    // a cap says nothing about the shape: each connected run of cap triangles joins the group most of the
    // input triangles around it are in
    const seen = new Uint8Array(owner.length);
    for (let s0 = 0; s0 < owner.length; s0++) {
      if (src[s0] >= 0 || seen[s0]) continue;
      const comp = [s0], votes = new Map();
      seen[s0] = 1;
      for (let qi = 0; qi < comp.length; qi++) for (const { neighbor: u } of adjacency.get(comp[qi]) ?? []) {
        if (src[u] >= 0) { if (owner[u] >= 0) votes.set(owner[u], (votes.get(owner[u]) ?? 0) + 1); continue; }
        if (!seen[u]) { seen[u] = 1; comp.push(u); }
      }
      let best = -1, n = 0;
      for (const [g, c] of votes) if (c > n) { n = c; best = g; }
      if (best >= 0) for (const t of comp) owner[t] = best;
    }
  }
  // each group's type and fit, as auto-paint made them (on the input's own triangles)
  const surfaces = new Map();
  const typeCount = {};
  for (const g of result.groups) {
    typeCount[g.kind ?? 'freeform'] = (typeCount[g.kind ?? 'freeform'] ?? 0) + 1;
    if (!g.fit) continue;
    const p = { ...g.fit.params };
    for (const k of ['origin', 'axisPoint', 'apex', 'center']) if (p[k]) p[k] = p[k].map((v, a) => v + offset[a]);
    surfaces.set(g.id, [g.kind, p]);
  }
  const positions = Float64Array.from(centred, (v, i) => v + offset[i % 3]);
  if (src) {
    // a vertex only caps use goes onto the fitted surface of the one group its triangles are in
    const users = new Map();
    for (let t = 0; t < owner.length; t++) for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3, key = `${positions[o]},${positions[o + 1]},${positions[o + 2]}`;
      const u = users.get(key) ?? users.set(key, { synth: true, groups: new Set(), at: [] }).get(key);
      if (src[t] >= 0) u.synth = false;
      u.groups.add(owner[t]); u.at.push(o);
    }
    for (const u of users.values()) {
      if (!u.synth || u.groups.size !== 1) continue;
      const s = surfaces.get([...u.groups][0]);
      if (!s || s[0] === 'bspline') continue;
      const x = [positions[u.at[0]], positions[u.at[0] + 1], positions[u.at[0] + 2]];
      const [d, n] = distNormal(s[0], s[1], x);
      for (const o of u.at) for (let j = 0; j < 3; j++) positions[o + j] = x[j] - d * n[j];
    }
  }
  // the studio's bodies: welded by exact position, each turned to face out; then built one by one
  let bodies = null;
  if (BODIES) {
    const ids = new Map(), V = [], idx = new Int32Array(owner.length * 3);
    for (let t = 0; t < owner.length; t++) for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3, key = `${positions[o]},${positions[o + 1]},${positions[o + 2]}`;
      let id = ids.get(key);
      if (id === undefined) { ids.set(key, id = V.length / 3); V.push(positions[o], positions[o + 1], positions[o + 2]); }
      idx[t * 3 + k] = id;
    }
    const found = findBodies(idx, Float64Array.from(V));
    for (let t = 0; t < owner.length; t++) {
      if (!found.flip[t]) continue;
      for (let j = 0; j < 3; j++) { const a = t * 9 + 3 + j, b = t * 9 + 6 + j; const x = positions[a]; positions[a] = positions[b]; positions[b] = x; }
    }
    bodies = found.bodyOf;
  }
  if (DUMP) {
    if (bodies) writeFileSync(join(OUT, `${name}.bodies`), Buffer.from(Int32Array.from(bodies).buffer));
    writeFileSync(join(OUT, `${name}.pos`), Buffer.from(Float32Array.from(positions).buffer));
    writeFileSync(join(OUT, `${name}.fid`), Buffer.from(owner.buffer));
    writeFileSync(join(OUT, `${name}.fits.json`), JSON.stringify({ faces: [...surfaces].map(([id, [type, params]]) => ({ id, type, params })) }));
  }
  const t1 = performance.now();
  let { solid, report } = knitSolid(oc, { positions, labels: owner, surfaces, ...(bodies ? { bodies, oriented: true } : {}) }, { deadline: DEADLINE, axes: !NO_AXES });
  const knitSecs = (performance.now() - t1) / 1000;
  let repaired = {};
  let step = solid ? writeStep(oc, solid) : null;
  if (REPAIR && report.tier !== 'analytic') {
    const t2 = performance.now();
    const r = repairGroups(oc, { positions, labels: owner, surfaces }, { axes: !NO_AXES });
    const repairSecs = (performance.now() - t2) / 1000;
    const before = { solid, report, step };
    const first = { tier: report.tier, secs: report.secs, facetArea: report.facetArea, splineArea: report.splineArea ?? 0 };
    ({ solid, report } = knitSolid(oc, { positions, labels: r.labels, surfaces: r.surfaces }, { deadline: DEADLINE, axes: !NO_AXES }));
    const after = { tier: report.tier, secs: report.secs, facetArea: report.facetArea, splineArea: report.splineArea ?? 0 };
    // the studio's Repair keeps its changes only when the export after it is not worse (compareExports): else they
    // are undone and the export before it is the one to save
    const keptFirst = compareExports(before.report, report) < 0;
    if (keptFirst) ({ solid, report, step } = before);
    else step = solid ? writeStep(oc, solid) : null;
    repaired = { first, after, kept: keptFirst ? 'first' : 'repaired', repair: { ok: r.ok, secs: Math.round(repairSecs * 10) / 10, builds: r.info.repair_builds,
      kept: r.moves.filter((m) => m.kept).map(({ move, group, groups, from, to }) => ({ move, group, groups, from, to })) } };
  }
  if (step) writeFileSync(join(OUT, `${name}.step`), step);
  const row = { file, name, triangles: facets.count, groups: result.groups.length, supergroups: result.supergroups.length,
    joined: result.joined, unpainted: result.unpainted, typeCount,
    paint_secs: Math.round(paintSecs * 10) / 10, knit_secs: Math.round(knitSecs * 10) / 10, ...report, ...repaired };
  writeFileSync(join(OUT, `${name}.json`), JSON.stringify(row, null, 1));
  console.log(JSON.stringify({ ...row, info: undefined }));
}
