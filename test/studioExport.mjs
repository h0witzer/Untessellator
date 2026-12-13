/**
 * studioExport.mjs — Untessellator's Auto-paint and Export STEP on mesh files, headless, as the page runs them: the
 * page's two workers unchanged (js/paintWorker.js for fills, edge scores, seed scores, the freeform merge and the
 * group typer; js/knit/worker.js for the export: the face path, the knitter, the never-facets rung and Repair), each
 * in a Node worker thread (test/workers/nodeWorker.mjs, onnxruntime-node in place of onnxruntime-web), and the page's
 * own steps between them copied from js/studio/studio.js with its default settings:
 *
 *   open         js/meshRepair.js on the mesh as it opens (the Fill menu's repair, on by default), then the mesh
 *                model (js/studio/meshModel.js): bodies, and every body turned to face out, in place
 *   auto-paint   studio.js runAutoPaint: seeds by coherence (a cap seeds nothing), v7 fills with the learned edge
 *                wall and the refiner, freeform pieces joined, caps into the group around them, each new group
 *                typed (the group typer where it is sure, typeFinalGroup elsewhere) and fitted
 *   export       studio.js knitPayload and exportStep: every body built on its own, the worker's deadline
 *                (EXPORT_DEADLINE_S) and the hard stop (EXPORT_HARD_STOP_S) after which the mesh goes out as a
 *                faceted solid (bodies already built kept), the knitter's result when the stop comes during the
 *                never-facets rung. The export check (exportDoubts) is passed over, as "Export anyway" does
 *
 * Usage:  node test/studioExport.mjs <out dir> <file.stl> [<file.stl> ...] [--repair] [--dump] [--no-mesh-repair]
 *                                    [--deadline 150] [--hard-stop 240] [--engine own|occt]
 *
 * --repair: the one-shot flow when that export is not every face analytic: Repair (the worker's repair, every move
 * it keeps applied) and Export STEP again. The STEP is the second export unless it is worse than the first
 * (compareExports), when the studio undoes Repair's changes and the first is kept; the row has both (`first`,
 * `after`), which was kept (`kept`) and the kept moves (`repair`).
 *
 * Per file: <name>.step and <name>.json (the export's report, groups by type, timings). --dump also writes the
 * export's input as test/knit.mjs and test/exportPath.mjs read it: <name>.pos (float32 soup, file coordinates),
 * <name>.fid (group per triangle), <name>.fits.json and <name>.bodies (Int32, a body per triangle).
 *
 * The model files and settings below are studio.js's (MODELS[0], EDGE_MODEL_V2, REFINER, GROUP_TYPER,
 * EDGE_WALL_TYPES, settings): change them there and here together.
 */

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';
import { Worker } from 'node:worker_threads';

import { preparePaintPositions } from '../js/paintCore.js';
import { seedOrder, autoPaint } from '../js/autoPaint.js';
import { fitRegionAs } from '../js/gaussMap.js';
import { repairMesh } from '../js/meshRepair.js';
import { buildMeshModel } from '../js/studio/meshModel.js';
import { capOwners, fitTriangles, projectCapVertices } from '../js/studio/caps.js';
import { compareExports } from '../js/knit/index.js';

const args = process.argv.slice(2);
const flag = (name, dflt) => { const i = args.indexOf(name); if (i < 0) return dflt; const v = args[i + 1]; args.splice(i, 2); return v; };
const bool = (name) => { const i = args.indexOf(name); if (i < 0) return false; args.splice(i, 1); return true; };
const DEADLINE = Number(flag('--deadline', '150'));    // studio.js EXPORT_DEADLINE_S
const HARD_STOP = Number(flag('--hard-stop', '240'));  // studio.js EXPORT_HARD_STOP_S
const ENGINE = flag('--engine', 'own');          // the worker's engine: our own (the default), or 'occt', the oracle
const DUMP = bool('--dump');
const REPAIR = bool('--repair');
const MESH_REPAIR = !bool('--no-mesh-repair');
const unknown = args.filter((a) => a.startsWith('--'));
if (unknown.length) { console.error(`unknown option ${unknown.join(' ')} (bodies are always on, as in the studio)`); process.exit(2); }
const [OUT, ...FILES] = args;
if (!OUT || !FILES.length) { console.error('usage: node test/studioExport.mjs <out dir> <file.stl> ... [--repair] [--dump]'); process.exit(2); }
mkdirSync(OUT, { recursive: true });

// studio.js: MODELS[0] (features v6), settings.refine (EDGE_MODEL_V2 and REFINER), settings.groupTyper, settings.edgeWall
const model = (f) => new URL(`../models/${f}`, import.meta.url).href;
const SEED_MODEL = model('seedfill-v7gnn.onnx'), EXTENDED = true;
const EDGE_MODEL = model('edge-boundary-v2.onnx'), REFINER = model('fill-refiner.onnx'), GROUP_TYPER = model('group-typer.onnx');
const EDGE_WALL_TYPES = ['cylinder', 'cone', 'sphere', 'torus'];
const NODE_WORKER = new URL('./workers/nodeWorker.mjs', import.meta.url);

/** A studio worker in a thread, resolved once it is ready (a kernel worker: once its kernel has loaded). */
function startWorker(module, kernel = false) {
  const worker = new Worker(NODE_WORKER, { workerData: { module: new URL(module, import.meta.url).href, kernel } });
  return new Promise((resolve, reject) => {
    const ready = ({ type }) => { if (type === 'warm') { worker.off('message', ready); worker.off('error', reject); resolve(worker); } };
    worker.on('message', ready);
    worker.once('error', reject);
  });
}

/** js/studio/paintClient.js's calls, on one mesh held by one paint worker. */
async function paintClient(positions) {
  const worker = await startWorker('../js/paintWorker.js');
  let nextId = 1;
  const pending = new Map();
  worker.on('message', (data) => {
    const call = pending.get(data.id);
    if (!call || data.progress !== undefined) return;
    pending.delete(data.id);
    if (data.error !== undefined) call.reject(new Error(data.error)); else call.resolve(data.result);
  });
  worker.on('error', (error) => { for (const call of pending.values()) call.reject(error); pending.clear(); });
  const key = 1;
  const post = (message) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...message, id, key });
  });
  await post({ op: 'load', positions: Float32Array.from(positions) });
  return {
    scoreEdges: (url, wallTypes) => post({ op: 'scoreEdges', url, wallTypes }),
    coherence: () => post({ op: 'coherence' }),
    fill: (seed, opts) => post({ op: 'fill', seed, opts }),
    freeformMerge: (owner, only) => post({ op: 'freeformMerge', owner: Int32Array.from(owner), only: [...only] }),
    typeGroups: (groups, typerUrl) => post({ op: 'typeGroups', groups, typerUrl }),
    close: () => worker.terminate(),
  };
}

/**
 * studio.js knitInWorker: one build in a fresh export worker (its kernel loaded first, as the studio's warm one),
 * rejected with TimeoutError after `limitS` (with the knitter's interim result when the stop came during the
 * never-facets rung); onBody keeps each body the worker finished.
 */
async function knitInWorker(payload, limitS = Infinity, onBody = null, onMove = null) {
  const worker = await startWorker('../js/knit/worker.js', ENGINE);
  payload = { ...payload, options: { ...payload.options, engine: ENGINE } };
  return new Promise((resolve, reject) => {
    let timer = null, interim = null, builds = 0;
    const finish = () => { clearTimeout(timer); worker.terminate(); };
    if (Number.isFinite(limitS)) {
      timer = setTimeout(() => {
        finish();
        const error = new Error(`the solid build took longer than ${limitS} s`);
        error.name = 'TimeoutError';
        error.interim = interim;
        reject(error);
      }, limitS * 1000);
    }
    worker.on('message', (data) => {
      if (data.type === 'status' || data.type === 'warm') return;
      if (data.type === 'body') onBody?.(data);
      else if (data.type === 'interim') interim = data;
      else if (data.type === 'move') onMove?.(data.move);
      else if (data.type === 'progress') builds = Math.max(builds, data.builds ?? 0);
      else {
        finish();
        if (data.type === 'done') resolve({ ...data, builds });
        else reject(new Error(data.message));
      }
    });
    worker.on('error', (error) => { finish(); reject(error); });
    worker.postMessage(payload);
  });
}

const TOO_MANY_FACETS = /too many triangles for a faceted export/;

/** studio.js exportStep after its check: the export, and the mesh as facets when it stops or fails. */
async function exportStep(payload) {
  const t = performance.now();
  const finished = new Map();
  let result;
  try {
    result = await knitInWorker({ ...payload, options: { deadline: DEADLINE } }, HARD_STOP, (b) => finished.set(b.id, { brep: b.brep, report: b.report }));
  } catch (error) {
    if (error.name === 'TimeoutError' && error.interim) {
      result = { step: error.interim.step, report: error.interim.report, interim: true };
    } else {
      if (TOO_MANY_FACETS.test(error.message)) return { step: null, report: { tier: 'none', failed: error.message }, secs: (performance.now() - t) / 1000 };
      const timedOut = error.name === 'TimeoutError';
      const keep = [...finished];
      result = await knitInWorker({ ...payload, options: { mode: 'faceted', ...(keep.length ? { keep } : {}) } });
      if (keep.length) result.report.keptBodies = keep.length;
      if (timedOut) result.report.timedOut = true; else result.report.failed = error.message;
    }
  }
  return { ...result, secs: (performance.now() - t) / 1000 };
}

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

/** studio.js repairChanges, as counts: whether the repair changed the mesh. */
const repairChanged = (r) => !!(r.dup_same || r.dup_walls || r.collapsed + r.needles || r.zipped || r.holes_capped || r.welded || r.flipped);

/** studio.js shifted: a fit's anchor points moved by `d` (fits are anchored by points, never directions). */
function shifted(p, d) {
  const out = { ...p };
  for (const k of ['origin', 'axisPoint', 'apex', 'center']) if (p[k]) out[k] = [p[k][0] + d[0], p[k][1] + d[1], p[k][2] + d[2]];
  return out;
}

for (const file of FILES) {
  const name = basename(file).replace(/\.[^.]+$/, '');
  const t0 = performance.now();
  // open: centred on the bounding box, in float32, as js/stlLoader.js setupGeometry does; then the repair and the model
  const raw = readStl(file);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < raw.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], raw[i + k]); hi[k] = Math.max(hi[k], raw[i + k]); }
  const offset = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
  let positions = Float32Array.from(raw, (v, i) => v - offset[i % 3]);
  let synthetic = null, meshRepair = null;
  if (MESH_REPAIR) {
    const r = repairMesh(positions);
    meshRepair = r.report;
    if (repairChanged(meshRepair)) {
      positions = Float32Array.from(r.positions);
      if (meshRepair.cap_triangles) synthetic = Uint8Array.from(r.src, (s) => (s < 0 ? 1 : 0));
    }
  }
  const meshModel = buildMeshModel(positions);   // turns triangles round in place: every body faces out
  const count = meshModel.count;
  const names = meshModel.bodies.length === 1 ? [name] : meshModel.bodies.map((_, i) => `Body ${i + 1}`);

  // auto-paint (studio.js runAutoPaint), the fills and typing in the paint worker
  const painter = await paintClient(positions);
  const scored = painter.scoreEdges(EDGE_MODEL, EDGE_WALL_TYPES).catch((e) => { console.warn('no learned face boundaries:', e.message); return null; });
  const paintMesh = preparePaintPositions(positions);
  const order = seedOrder(await painter.coherence(), paintMesh.facets).filter((t) => !synthetic?.[t]);   // a cap seeds nothing
  const refineUrl = (await scored) ? REFINER : null;
  const owner = new Int32Array(count).fill(-1);
  const fitterOf = new Map();
  const created = [];
  let nextGroup = 1;                                      // js/studio/groups.js GroupStore ids
  const result = await autoPaint({
    facets: paintMesh.facets, order, owner, minKeep: 1, adjacency: paintMesh.adjacency, absorbUpTo: 8,
    fill: (seed, taken) => painter.fill(seed, { method: 'model', type: 'auto', modelUrl: SEED_MODEL, taken, extended: EXTENDED,
      reportFit: false, wall: true, grow: {}, refineUrl }),
    onSegment: (claim, out) => { const id = nextGroup++; fitterOf.set(id, out.fitter ?? null); for (const t of claim) owner[t] = id; created.push(id); return id; },
    onAbsorb: (island, id) => { for (const t of island) owner[t] = id; },
    onDiscard: (claim, id) => { for (const t of claim) owner[t] = -1; created.splice(created.indexOf(id), 1); },
    shouldStop: () => false,
  });
  const merged = await painter.freeformMerge(owner, created);
  owner.set(merged.owner);
  const freeform = new Set(merged.freeform);
  for (const [t, id] of capOwners(owner, synthetic, meshModel.neighbours)) owner[t] = id;
  const byGroup = new Map(created.map((id) => [id, new Set()]));
  for (let t = 0; t < count; t++) if (!synthetic?.[t]) byGroup.get(owner[t])?.add(t);
  for (const [id, tris] of byGroup) if (!tris.size) byGroup.delete(id);
  const typed = await painter.typeGroups([...byGroup].map(([id, tris]) => ({ id, tris: Int32Array.from(tris), type: fitterOf.get(id) ?? null,
    freeform: freeform.has(id) })), GROUP_TYPER);
  painter.close();
  const groups = new Map(typed.map((r) => [r.id, { type: r.type, typedBy: r.typedBy, fit: r.type && r.type !== 'skip' && r.fit?.params ? r.fit : null }]));
  const paintSecs = (performance.now() - t0) / 1000;

  // studio.js knitPayload: each group's fit (fitted again where auto-paint's failed), file coordinates, caps onto surfaces
  const { facets } = paintMesh;
  const surfaces = [];
  const typeCount = {};
  for (const [id, g] of groups) {
    typeCount[g.type ?? 'freeform'] = (typeCount[g.type ?? 'freeform'] ?? 0) + 1;
    if (!g.type || g.type === 'skip') continue;
    const fit = g.fit?.params ? g.fit : fitRegionAs(g.type, fitTriangles(byGroup.get(id), synthetic), facets);
    if (fit.params) surfaces.push([id, [g.type, shifted(fit.params, offset)]]);
  }
  const filePositions = Float64Array.from(facets.positions, (v, i) => v + offset[i % 3]);
  const labels = Int32Array.from(owner);
  for (const [t, id] of capOwners(labels, synthetic, meshModel.neighbours)) labels[t] = id;
  projectCapVertices(filePositions, labels, synthetic, new Map(surfaces));
  const payload = { positions: filePositions, labels, surfaces, bodies: Int32Array.from(meshModel.bodyOf), names, oriented: true, part: name };
  if (DUMP) {
    writeFileSync(join(OUT, `${name}.bodies`), Buffer.from(payload.bodies.buffer));
    writeFileSync(join(OUT, `${name}.pos`), Buffer.from(Float32Array.from(filePositions).buffer));
    writeFileSync(join(OUT, `${name}.fid`), Buffer.from(labels.buffer));
    writeFileSync(join(OUT, `${name}.fits.json`), JSON.stringify({ faces: surfaces.map(([id, [type, params]]) => ({ id, type, params })) }));
  }

  // Export STEP; then, one-shot, Repair and Export STEP again when that is not every face analytic
  const first = await exportStep(payload);
  let kept = first, repaired = {};
  // (an export that failed outright, too big for facets, gets the studio's failure card: nothing to repair from)
  if (REPAIR && first.step && first.report.tier !== 'analytic') {
    const tr = performance.now();
    const moves = [];
    let repair = null;
    try {
      repair = (await knitInWorker({ ...payload, repair: true }, Infinity, null, (m) => moves.push(m))).repair;
    } catch (error) {
      repaired = { repair: { error: String(error?.message ?? error).slice(0, 200) } };
    }
    const repairSecs = (performance.now() - tr) / 1000;
    if (repair) {
      const after = await exportStep({ ...payload, labels: Int32Array.from(repair.labels), surfaces: repair.surfaces });
      // studio.js exportStep: Repair's changes are undone when the export after it is worse than the one before,
      // a build that ran out of time or failed (out as facets, or nothing when too big for facets) included
      const keptFirst = compareExports(first.report, after.report) < 0;
      kept = keptFirst ? first : after;
      const brief = (x) => ({ tier: x.report.tier, secs: Math.round(x.secs * 10) / 10, facetArea: x.report.facetArea, splineArea: x.report.splineArea ?? 0,
        path: x.report.info?.path ?? 'knit', ...(x.report.timedOut ? { timedOut: true } : {}), ...(x.interim ? { interim: true } : {}) });
      repaired = { first: brief(first), after: brief(after), kept: keptFirst ? 'first' : 'repaired',
        repair: { ok: repair.ok, secs: Math.round(repairSecs * 10) / 10, builds: repair.info?.repair_builds,
          kept: moves.map(({ move, group, groups: gs, from, to }) => ({ move, group, groups: gs, from, to })) } };
    }
  }
  if (kept.step) writeFileSync(join(OUT, `${name}.step`), kept.step);
  const row = { file, name, triangles: count, mesh_repair: meshRepair && repairChanged(meshRepair) ? meshRepair : null,
    segments: result.segments, groups: byGroup.size, freeform: freeform.size, unpainted: owner.filter((g) => g < 0).length, typeCount,
    typedBy: Object.fromEntries([...groups.values()].reduce((m, g) => m.set(g.typedBy, (m.get(g.typedBy) ?? 0) + 1), new Map())),
    paint_secs: Math.round(paintSecs * 10) / 10, knit_secs: Math.round(first.secs * 10) / 10, path: kept.report.info?.path ?? 'knit',
    ...(kept.interim ? { interim: true } : {}), ...kept.report, ...repaired,
    secs: Math.round((performance.now() - t0) / 100) / 10 };
  writeFileSync(join(OUT, `${name}.json`), JSON.stringify(row, null, 1));
  console.log(JSON.stringify({ ...row, info: undefined }));
}
