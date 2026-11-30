/**
 * paintWorker.js — the studio's fills off the main thread. A fill runs the seed model, grows and refits its region
 * and may refine it with a second model: tens of milliseconds to seconds, which froze the viewport while it ran.
 * The learned boundary's scoring of every edge (seconds on a big mesh) and the whole of auto-paint run here too.
 *
 * The worker keeps its own copy of the mesh's facets and adjacency (paintCore.preparePaintPositions on the same
 * positions, so triangle indices match the page's), and the edge scores live only on this copy: growth is their
 * only reader. Jobs run one at a time, in the order they came, so a fill never sees half-scored edges.
 *
 * Messages in (each with an `id` the reply carries, and every one but `load` with the `key` of the mesh it is for):
 *   {op: 'load', key, positions: Float32Array (9 per triangle)}   this mesh replaces the last; its scores are dropped
 *   {op: 'scoreEdges', url, wallTypes}   score every edge with the boundary model at `url` (absolute); the wall stops
 *                                        fills of `wallTypes` at the model's 2% false-wall threshold
 *   {op: 'coherence'}                    autoPaint.coherentScores, Float64Array (kept for the next auto-paint)
 *   {op: 'fill', seed, opts}             paintTool.paintAt's options, with `wall: true` for the learned wall (when
 *                                        the edges are scored) in place of a wall function
 *   {op: 'autoPaint', owner, skip, tol}  js/autoPaint.js over the facets `owner` leaves unpainted (-1) and `skip`
 *                                        does not name, to `tol` (model units; null: its own): {groups: [{tris: Int32Array, type, params, relResidual,
 *                                        typedBy, painted, supergroup, deviation}], supergroups: [{type, params,
 *                                        members, deviation}], fills, secondOpinions, absorbed, joined, unpainted,
 *                                        stopped}; progress {phase, done, of}
 *   {op: 'stopAutoPaint'}                answered at once, outside the queue: the running auto-paint keeps its
 *                                        fills so far and skips the passes after them
 * Replies: {id, result} or {id, error}; a long job also sends {id, progress} as it goes. A fill's result is paintWith's, its region an Int32Array and without
 * the parts the page never reads (the model's own region, the refiner's per-facet membership).
 */

import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs';   // = ortModels.ORT_URL
import { ortModels } from './ortModels.js';
import { preparePaintPositions, paintWith } from './paintCore.js';
import { annotateEdges, edgeWall } from './edgeWall.js';
import { coherentScores, seedOrder, autoPaint } from './autoPaint.js';

const models = ortModels(ort);

/** The mesh in hand: {key, mesh (preparePaintPositions), scored: {url, wall} | null, scores: coherence | null}. */
let current = null;
/** Set by a stopAutoPaint message; the running auto-paint reads it between fills. */
let stopAuto = false;

const ops = {
  load({ key, positions }) {
    current = { key, mesh: preparePaintPositions(positions), scored: null, scores: null };
    return { triangles: current.mesh.facets.count };
  },

  async scoreEdges({ url, wallTypes }) {
    if (current.scored?.url === url) return { url, edges: 0, ms: 0, cached: true };
    const { runner, meta } = await models.edgeScorerFor(url);
    const { facets, adjacency } = current.mesh;
    const { edges, ms } = await annotateEdges(facets, adjacency, runner, meta.columns);
    const logit = meta.thresholds['fpr0.02'].logit;
    current.scored = { url, wall: edgeWall(1 / (1 + Math.exp(-logit)), wallTypes) };
    return { url, edges, ms };
  },

  async coherence() {
    current.scores ??= await coherentScores(current.mesh.facets, current.mesh.adjacency, { chunk: Infinity });
    return Float64Array.from(current.scores);   // a copy: the reply hands its buffer over
  },

  async fill({ seed, opts }) {
    const { method, type, modelUrl, taken = null, extended = false, grow = {}, wall = false, reportFit = true,
            refineUrl = null } = opts;
    const needsModel = method !== 'plain' || type === 'auto';
    const runner = needsModel ? await models.runnerFor(modelUrl) : null;
    const refine = refineUrl ? { runner: await models.runnerFor(refineUrl) } : null;
    const growWith = wall && current.scored ? { ...grow, wall: current.scored.wall } : grow;
    const out = await paintWith(runner, seed, current.mesh, { method, type, taken, extended, grow: growWith, reportFit, refine });
    const { modelRegion, member, hypothesis, ...rest } = out;
    return { ...rest, region: Int32Array.from(out.region) };
  },

  /**
   * Auto-paint (js/autoPaint.js) over what is left unpainted. The seeds' coherence is the one worked out when the mesh
   * opened (op coherence), or now.
   */
  async autoPaint({ owner, skip = null, tol = null }, progress) {
    const job = current;
    const { mesh } = job;
    job.scores ??= await coherentScores(mesh.facets, mesh.adjacency, { chunk: Infinity });
    stopAuto = false;
    const tick = clock(progress);
    const r = await autoPaint(mesh, {
      owner, skip, tol, order: seedOrder(job.scores, mesh.facets),
      shouldStop: () => stopAuto || current !== job,
      onProgress: tick,
    });
    return {
      groups: r.groups.map((g) => ({
        tris: g.tris, type: g.kind, params: g.fit?.params ?? null, relResidual: g.fit?.relResidual ?? null,
        typedBy: g.typedBy, painted: g.painted, supergroup: g.supergroup, deviation: g.maxDeviation,
      })),
      supergroups: r.supergroups.map((sg) => ({ type: sg.surface.type, params: sg.surface.params, members: sg.members,
                                                deviation: sg.maxDeviation })),
      fills: r.fills, secondOpinions: r.secondOpinions, absorbed: r.absorbed, joined: r.joined,
      unpainted: r.unpainted, stopped: r.stopped, tolerance: r.ctx.exact(),
    };
  },
};

/** A progress reporter that sends at most every 40 ms, and always the last step. */
function clock(progress) {
  let last = 0;
  return (p) => {
    const now = performance.now();
    if (now - last < 40 && p.done < p.of) return;
    last = now;
    progress(p);
  };
}

/** The buffers a result can hand over rather than copy. */
const transferables = (result) => [result?.region, result?.owner, result instanceof Float64Array ? result : null,
  ...(result?.groups ?? []).map((g) => g.tris)]
  .filter((a) => ArrayBuffer.isView(a)).map((a) => a.buffer);

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  // a stop is heard while the job it stops runs (auto-paint gives the event loop a turn between fills)
  if (data.op === 'stopAutoPaint') {
    stopAuto = true;
    self.postMessage({ id: data.id, result: true });
    return;
  }
  queue = queue.then(async () => {
    const { id, op, key } = data;
    try {
      if (!(op in ops)) throw new Error(`paint worker: no op ${op}`);
      if (op !== 'load' && current?.key !== key) throw new Error('paint worker: that mesh is no longer loaded');
      const result = await ops[op](data, (progress) => self.postMessage({ id, progress }));
      self.postMessage({ id, result }, transferables(result));
    } catch (error) {
      self.postMessage({ id, error: String(error?.message ?? error) });
    }
  });
};
