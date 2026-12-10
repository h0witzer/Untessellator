// The face path end to end (knit/facePath.js tryFacePath: its rebuild rounds included, the app's 50 s budget) with
// one judge: OCCT reading the STEP back ('occt', as the app does today) or our own (rust/brep, 'brep'). One JSON line
// per part: taken or why not, the rounds, the time, the volume against the surfaces.
//   node test/faceJudge.mjs <dump dir> <set> <occt|brep> <stem>...
import fs from 'node:fs';
import path from 'node:path';
import { loadOcct } from '../js/knit/index.js';
import { tryFacePath } from '../js/knit/facePath.js';
import { loadBrep } from '../js/knit/brep.js';

const [dir, set, judge, ...stems] = process.argv.slice(2);
const oc = judge === 'occt' ? await loadOcct() : null;
if (judge === 'brep') await loadBrep();

for (const stem of stems) {
  const row = { set, stem, judge };
  try {
    const rd = (f, T) => { const b = fs.readFileSync(path.join(dir, f)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
    const positions = Float64Array.from(rd(`${stem}.pos`, Float32Array)), labels = rd(`${stem}.fid`, Int32Array);
    const surfaces = new Map(JSON.parse(fs.readFileSync(path.join(dir, `${stem}.fits.json`), 'utf8')).faces.map(({ id, type, params }) => [id, [type, params]]));
    const t0 = performance.now();
    const r = tryFacePath(oc, { positions, labels, surfaces, bodies: null, names: null, oriented: false }, { part: stem, budgetS: 50, judge });
    const info = r.info ?? r.report?.info ?? {};
    Object.assign(row, {
      taken: !!r.step, rejected: r.rejected ?? null, secs: Math.round(performance.now() - t0) / 1000,
      rounds: info.rounds, kernel_rounds: info.kernel_rounds, freed: info.freed,
      vol_err_surfaces: info.vol_err_surfaces ?? null, check_ms: info.check_ms ?? null, face_ms: info.face_ms ?? null,
      tolerance_ratio: info.tolerance_ratio ?? null, problems: info.problems ?? null,
      preview_triangles: r.preview ? r.preview.face.length : null,
    });
  } catch (err) {
    row.error = String(err?.message ?? err).slice(0, 200);
  }
  console.log(JSON.stringify(row));
}
