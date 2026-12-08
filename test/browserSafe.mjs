/**
 * browserSafe.mjs — the thread pass (js/helical.js) as the studio runs it, in a browser worker: no `process`. Node-only
 * debug switches read unguarded threw "process is not defined" there, the paint worker's merge failed and no thread
 * was ever found in the studio, while every node harness passed.
 *
 * Usage:  node test/browserSafe.mjs [file.stl]   (default: test/fixtures/user/multiboard-border-2x2.stl)
 */
import { readFileSync } from 'node:fs';
const file = process.argv[2] ?? new URL('./fixtures/user/multiboard-border-2x2.stl', import.meta.url).pathname;
const stl = readFileSync(file);
const n = stl.readUInt32LE(80), pos = new Float64Array(n * 9);
for (let t = 0; t < n; t++) for (let k = 0; k < 9; k++) pos[t * 9 + k] = stl.readFloatLE(84 + t * 50 + 12 + k * 4);
const log = console.log.bind(console), saved = globalThis.process;
const results = [];
delete globalThis.process;
try {
  const { buildFacets, buildAdjacency } = await import('../js/meshCore.js');
  const { helicalMerge, helicalGroups } = await import('../js/helical.js');
  const f = buildFacets(pos), a = buildAdjacency(pos, f);
  const r = helicalMerge(new Int32Array(n).fill(-1), f, a);
  results.push(['helicalMerge (paint worker)', `${r.faces.length} thread faces, ${r.bands.length} bands, ${r.walls.length} wall joins`]);
  const g = helicalGroups(f, r.owner, new Set(r.helical));
  results.push(['helicalGroups (export worker)', `${g.size} thread faces`]);
} catch (e) {
  results.push(['FAILED', String(e)]);
}
globalThis.process = saved;
for (const [k, v] of results) log(`${k}: ${v}`);
if (results.some(([k]) => k === 'FAILED')) process.exitCode = 1;
