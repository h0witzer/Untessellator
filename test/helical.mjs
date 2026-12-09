/**
 * helical.mjs — js/helical.js on a painted part, offline: thread flanks found and fitted exactly, then
 * (with --knit) the STEP export of the groups with the flanks as their helicoids.
 *
 * Usage:  node test/helical.mjs <dir> <stem> [--knit out.step]
 *   <dir>/<stem>.pos (float32 soup), <stem>.fid (group per triangle) and <stem>.fits.json, as
 *   test/studioExport.mjs --dump writes them.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildFacets, buildAdjacency } from '../js/meshCore.js';
import { helicalMerge } from '../js/helical.js';

const args = process.argv.slice(2);
const flag = (name) => { const i = args.indexOf(name); if (i < 0) return null; const v = args[i + 1]; args.splice(i, 2); return v; };
const KNIT = flag('--knit');
const [DIR, STEM] = args;
const buf = (ext) => readFileSync(join(DIR, `${STEM}.${ext}`));
const pb = buf('pos'), fb = buf('fid');
const positions = Float64Array.from(new Float32Array(pb.buffer, pb.byteOffset, pb.length / 4));
const owner = new Int32Array(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.length));
const facets = buildFacets(positions);
const adjacency = buildAdjacency(positions, facets);
const t0 = performance.now();
const r = process.env.NOHELIX ? { owner: Int32Array.from(owner), helical: new Set(), fresh: [], faces: [] } : helicalMerge(owner, facets, adjacency);
const secs = (performance.now() - t0) / 1000;
const groupsBefore = new Set(owner).size, groupsAfter = new Set(r.owner).size;
console.log(JSON.stringify({ secs: +secs.toFixed(1), faces: r.faces.length, groupsBefore, groupsAfter, fresh: r.fresh.length,
  helicalTris: r.faces.reduce((a, f) => a + f.tris.length, 0) }));
const threads = new Map();
for (const f of r.faces) {
  const k = `lead ${f.lead.toFixed(4)} axis [${f.axis.map((v) => v.toFixed(4))}] through [${f.point.map((v) => v.toFixed(3))}]`;
  const e = threads.get(k) ?? threads.set(k, { faces: 0, tris: 0, dev: 0 }).get(k);
  e.faces++; e.tris += f.tris.length; e.dev = Math.max(e.dev, f.dev);
}
for (const [k, e] of threads) console.log(`  thread ${k}: ${e.faces} faces, ${e.tris} triangles, max dev ${e.dev.toExponential(2)}`);
if (process.env.VERBOSE) for (const f of r.faces) console.log(`  label ${f.label}: ${f.tris.length} tris, lead ${f.lead.toFixed(4)}, axis [${f.axis.map((v) => v.toFixed(4))}] through [${f.point.map((v) => v.toFixed(3))}], dev ${f.dev.toExponential(2)}`);
if (KNIT) {
  const { loadOcct, knitSolid, writeStep } = await import('../js/knit/index.js');
  const fits = JSON.parse(buf('fits.json'));
  const surfaces = new Map();
  for (const f of fits.faces) if (!r.helical.has(f.id) && f.type) surfaces.set(f.id, [f.type, f.params]);
  for (const f of r.faces) surfaces.set(f.label, ['bspline', f.params]);
  // groups that lost triangles to a flank are refitted as the export would: by their type, on what is left
  const { fitRegionAs } = await import('../js/gaussMap.js');
  const { typeFinalGroup } = await import('../js/paintCore.js');
  const changed = new Set();
  for (let t = 0; t < owner.length; t++) if (owner[t] !== r.owner[t] && owner[t] >= 0) changed.add(owner[t]);
  for (const w of r.walls ?? []) changed.add(w.label);   // wall strips joined: one plane over all of them
  for (const g of changed) {
    if (r.helical.has(g) || !surfaces.has(g)) continue;
    const tris = new Set();
    for (let t = 0; t < owner.length; t++) if (r.owner[t] === g) tris.add(t);
    if (!tris.size) { surfaces.delete(g); continue; }
    // typed again, as the studio types every group the merge changed (paintCore.typeFinalGroup)
    const type = typeFinalGroup(tris, facets, surfaces.get(g)[0]).type ?? surfaces.get(g)[0];
    const fit = fitRegionAs(type, tris, facets);
    if (fit.params) surfaces.set(g, [type, fit.params]); else surfaces.delete(g);
  }
  // thread roots and crests: exact cylinders on the thread's axis (helicalMerge's bands)
  for (const b of r.bands ?? []) surfaces.set(b.label, ['cylinder', b.params]);
  // a thread's wall strips and split pieces: exact planes (helicalMerge's walls)
  for (const w of r.walls ?? []) if (w.params) surfaces.set(w.label, ['plane', w.params]);
  const oc = await loadOcct();
  const t1 = performance.now();
  const { solid, report } = knitSolid(oc, { positions, labels: r.owner, surfaces }, { freeform: true, deadline: Number(process.env.DEADLINE ?? 150), onProgress: (p) => process.env.PROGRESS && console.error(JSON.stringify(p)) });
  const { faces, info, ...row } = report;
  const probs = Object.fromEntries(Object.entries(faces?.problems ?? {}).map(([k, ids]) => [k, { n: ids.length, helical: ids.filter((g) => r.helical.has(g)).length }]));
  console.log('problems', JSON.stringify(probs), 'helical_faces', info?.helical_faces, 'info', JSON.stringify(Object.fromEntries(Object.entries(info ?? {}).filter(([k]) => /tier|first|demot|progress|recover|retry|deadline/.test(k)))));
  console.log(JSON.stringify({ knit_secs: +((performance.now() - t1) / 1000).toFixed(1), ...row }));
  writeFileSync(KNIT, writeStep(oc, solid));
}
