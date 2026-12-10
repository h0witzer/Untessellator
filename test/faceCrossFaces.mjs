// For one part: the face path with our judge; the faces OCCT cannot tessellate or integrate in what it takes, each
// with our judge's problems on it and its surface. Debugging the cross-check.
//   node test/faceCrossFaces.mjs <dump dir> <stem>
import fs from 'node:fs';
import path from 'node:path';
import { loadOcct, readStep } from '../js/knit/index.js';
import { tryFacePath } from '../js/knit/facePath.js';
import { loadBrep, brepNow, brepDoc } from '../js/knit/brep.js';
import { subShapes } from '../js/knit/build.js';
import { KnitMesh } from '../js/knit/mesh.js';

const [dir, stem] = process.argv.slice(2);
const oc = await loadOcct();
await loadBrep();
const rd = (f, T) => { const b = fs.readFileSync(path.join(dir, f)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const positions = Float64Array.from(rd(`${stem}.pos`, Float32Array)), labels = rd(`${stem}.fid`, Int32Array);
const surfaces = new Map(JSON.parse(fs.readFileSync(path.join(dir, `${stem}.fits.json`), 'utf8')).faces.map(({ id, type, params }) => [id, [type, params]]));
// keep the taken build's solids: wrap faceExport's result through the judge's doc
let lastDoc = null;
const brep = brepNow(), judge0 = brep.judge;
brep.judge = (doc, o) => { lastDoc = doc; return judge0(doc, o); };
const r = tryFacePath(null, { positions, labels, surfaces, bodies: null, names: null, oriented: false }, { part: stem, budgetS: 50, judge: 'brep' });
console.log('taken', !!r.step, r.rejected ?? '', 'rounds', r.report?.info?.kernel_rounds);
if (!r.step) process.exit(0);
const mesh = new KnitMesh(positions, labels);
const { report } = judge0(lastDoc, { mesh: false });
fs.writeFileSync(`${process.env.TEMP ?? '.'}/cross_${stem}.brep.json`, JSON.stringify(lastDoc));
const shape = readStep(oc, r.step), W = oc.TopAbs_ShapeEnum;
const faces = subShapes(oc, shape, W.TopAbs_FACE);
console.log('faces written', report.types.length, 'read', faces.length, 'ours ok', report.ok, 'volume', report.volume.toFixed(3), 'diag', mesh.diag.toFixed(2));
new oc.BRepMesh_IncrementalMesh_2(shape, 1e-3 * mesh.diag, false, 0.12, false).delete();
const props = (f) => { const g = new oc.GProp_GProps_1(); oc.BRepGProp.SurfaceProperties_1(f, g, false, false); const a = g.Mass(); g.delete(); return a; };
// every face's area, OCCT's surface integral against ours (written order = read order when the counts match)
const ours = JSON.parse((await import('node:child_process')).execFileSync('D:/Github/stlToStep-kernel/rust/brep/target/release/brepcheck.exe', [`${process.env.TEMP ?? '.'}/cross_${stem}.brep.json`], { maxBuffer: 1 << 28 }).toString());
if (faces.length === ours.areas.length) {
  const diffs = faces.map((f, i) => { const a = props(f); return [i, a, ours.areas[i], Math.abs(a - ours.areas[i]) / Math.max(a, ours.areas[i], 1e-300)]; }).sort((x, y) => y[3] - x[3]);
  console.log('faces whose areas differ most (OCCT vs ours):', diffs.slice(0, 4).map(([i, a, b, d]) => `${i} ${ours.types[i]} ${a.toFixed(3)} vs ${b.toFixed(3)} (${(100 * d).toFixed(2)}%)`).join('; '));
}
for (let i = 0; i < faces.length; i++) {
  const face = oc.TopoDS.Face_1(faces[i]), loc = new oc.TopLoc_Location_1();
  const tri = oc.BRep_Tool.Triangulation(face, loc, 0);
  const ourProblems = report.problems.filter((p) => p.face === i).map((p) => p.kind);
  if (tri.IsNull()) console.log(' face', i, report.types[i], 'OCCT untessellated; area (OCCT) %s', props(faces[i]).toFixed(3), 'ours:', ourProblems.join(',') || '-');
  loc.delete();
}
