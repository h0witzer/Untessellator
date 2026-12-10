// The face path with our judge (rust/brep), and OCCT's reading of what it takes: the STEP the user would get, read
// back and judged as the face path's OCCT judge would (score: closed, valid; BRepCheck; every face tessellated; the
// volume against the mesh's plus the bulge, by mass properties and by OCCT's own tessellation). One JSON line a part.
//   node test/faceCross.mjs <dump dir> <set> <stem>...
import fs from 'node:fs';
import path from 'node:path';
import { loadOcct, readStep } from '../js/knit/index.js';
import { tryFacePath } from '../js/knit/facePath.js';
import { loadBrep } from '../js/knit/brep.js';
import { score, subShapes } from '../js/knit/build.js';
import { previewMesh } from '../js/knit/preview.js';
import { KnitMesh } from '../js/knit/mesh.js';

const [dir, set, ...stems] = process.argv.slice(2);
const oc = await loadOcct();
await loadBrep();
const W = oc.TopAbs_ShapeEnum;

for (const stem of stems) {
  const row = { set, stem };
  try {
    const rd = (f, T) => { const b = fs.readFileSync(path.join(dir, f)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
    const positions = Float64Array.from(rd(`${stem}.pos`, Float32Array)), labels = rd(`${stem}.fid`, Int32Array);
    const surfaces = new Map(JSON.parse(fs.readFileSync(path.join(dir, `${stem}.fits.json`), 'utf8')).faces.map(({ id, type, params }) => [id, [type, params]]));
    const r = tryFacePath(null, { positions, labels, surfaces, bodies: null, names: null, oriented: false }, { part: stem, budgetS: 50, judge: 'brep' });
    const info = r.info ?? r.report?.info ?? {};
    Object.assign(row, { taken: !!r.step, rejected: r.rejected ?? null, kernel_rounds: info.kernel_rounds, ours_vol_err: info.vol_err_surfaces ?? null });
    if (r.step) {
      const mesh = new KnitMesh(positions, labels), truth = Math.abs(mesh.volume()) + (info.bulge_volume ?? 0);
      const t0 = performance.now();
      const shape = readStep(oc, r.step);
      if (!shape) { row.occt = { read: false }; console.log(JSON.stringify(row)); continue; }
      const faces = subShapes(oc, shape, W.TopAbs_FACE);
      const sc = score(oc, shape, mesh);
      const ana = new oc.BRepCheck_Analyzer(shape, true, false);
      const badFaces = [];
      faces.forEach((fc, i) => { if (!ana.IsValid_1(fc)) badFaces.push(i); });
      ana.delete();
      let pv = null;
      try { pv = previewMesh(oc, shape, 1e-3 * mesh.diag); } catch { pv = null; }
      let pvol = null;
      if (pv) {
        const p = pv.positions;
        pvol = 0;
        for (let o = 0; o < p.length; o += 9) pvol += (p[o] * (p[o + 4] * p[o + 8] - p[o + 5] * p[o + 7]) - p[o + 1] * (p[o + 3] * p[o + 8] - p[o + 5] * p[o + 6]) + p[o + 2] * (p[o + 3] * p[o + 7] - p[o + 4] * p[o + 6])) / 6;
      }
      row.occt = {
        read: true, faces: faces.length, closed: !!sc.closed, valid: !!sc.valid, off_mesh: !!sc.off_mesh, bad_faces: badFaces,
        tessellated: pv ? pv.faces === faces.length : false,
        vol_err_mass: sc.volume != null ? Math.abs(Math.abs(sc.volume) - truth) / truth : null,
        vol_err_mesh: pvol != null ? Math.abs(Math.abs(pvol) - truth) / truth : null,
        ms: Math.round(performance.now() - t0),
      };
    }
  } catch (err) {
    row.error = String(err?.message ?? err).slice(0, 200);
  }
  console.log(JSON.stringify(row));
}
