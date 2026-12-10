// The face path's solids beside OCCT's verdict on them: the data our own checker (rust/brep) is judged against.
// For each painted part (test/studioExport.mjs --dump: <stem>.pos, .fid, .fits.json), the face path's first build
// (js/subd/faceExport.js, as knit/facePath.js tryFacePath's first try, on every part, freeform or not) is written as
// <out>/<set>/<stem>.brep.json (the solids faceStep writes, as built), and OCCT reads its STEP back and judges it as
// the face path does (knit/build.js score: closed, valid, volume), plus each face's own check (BRepCheck statuses on
// the read shape as it is, before score's shell fixes) and which faces it tessellates. One JSON line per part.
//   node test/kernelDump.mjs <dump dir> <set> <out dir> <stem>...
import fs from 'node:fs';
import path from 'node:path';
import { faceExport } from '../js/subd/faceExport.js';
import { loadOcct, readStep } from '../js/knit/index.js';
import { score, subShapes } from '../js/knit/build.js';
import { previewMesh } from '../js/knit/preview.js';
import { KnitMesh } from '../js/knit/mesh.js';

const [dir, set, outDir, ...stems] = process.argv.slice(2);
const oc = await loadOcct();
const W = oc.TopAbs_ShapeEnum;
const statusName = new Map(Object.entries(oc.BRepCheck_Status).filter(([k]) => k.startsWith('BRepCheck_')).map(([k, v]) => [v.value ?? v, k.slice(10)]));
// the statuses of one checked sub-shape, read from a copy of its list (reading empties a list)
function statuses(ana, s) {
  const out = [];
  try {
    const res = ana.Result(s);
    if (res.IsNull()) return out;
    const copy = new oc.BRepCheck_ListOfStatus_1();
    copy.Assign(res.get().Status());
    while (copy.Size() > 0) { const v = copy.First_1(); out.push(statusName.get(v?.value ?? v) ?? String(v?.value ?? v)); copy.RemoveFirst(); }
    copy.delete();
  } catch (e) { out.push(`unread: ${String(e?.message ?? e).slice(0, 40)}`); }
  return out.filter((x) => x !== 'NoError');
}
const strip = (solids) => solids.map((s) => ({
  name: s.name, tolerance: s.tolerance, points: s.points,
  faces: s.faces.map((f) => ({ params: f.params, sense: f.sense, bounds: f.bounds })),
  edges: s.edges.map((e) => ({ v0: e.v0, v1: e.v1, curve: e.curve ?? null, exact: e.exact ?? null,
    pcurves: (e.pcurves ?? []).map((p) => ({ face: p.face, pc: p.pc, rev: p.rev })), seam: e.seam ?? null })),
}));

fs.mkdirSync(path.join(outDir, set), { recursive: true });
for (const stem of stems) {
  const row = { set, stem };
  try {
    const rd = (f, T) => { const b = fs.readFileSync(path.join(dir, f)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
    const positions = Float64Array.from(rd(`${stem}.pos`, Float32Array)), labels = rd(`${stem}.fid`, Int32Array);
    const surfaces = new Map(JSON.parse(fs.readFileSync(path.join(dir, `${stem}.fits.json`), 'utf8')).faces.map(({ id, type, params }) => [id, [type, params]]));
    const mesh = new KnitMesh(positions, labels);
    Object.assign(row, { triangles: labels.length, diag: mesh.diag, mesh_volume: mesh.volume() });
    let t = performance.now();
    const fx = faceExport({ positions, labels, surfaces }, { part: stem });
    row.fx_ms = Math.round(performance.now() - t);
    if (fx.error) { row.error = fx.error.slice(0, 200); console.log(JSON.stringify(row)); continue; }
    const solids = strip(fx.solids);
    row.faces = solids.reduce((n, s) => n + s.faces.length, 0);
    row.edges = solids.reduce((n, s) => n + s.edges.length, 0);
    row.tolerance = Math.max(...solids.map((s) => s.tolerance));
    row.bulge = fx.report.info.bulge_volume;
    fs.writeFileSync(path.join(outDir, set, `${stem}.brep.json`), JSON.stringify({ stem, diag: mesh.diag, mesh_volume: row.mesh_volume, bulge: row.bulge, solids }));
    fs.writeFileSync(path.join(outDir, set, `${stem}.step`), fx.step);
    const occt = row.occt = {};
    t = performance.now();
    const shape = readStep(oc, fx.step);
    occt.read_ms = Math.round(performance.now() - t);
    if (!shape) { occt.read = false; console.log(JSON.stringify(row)); continue; }
    occt.read = true;
    const faces = subShapes(oc, shape, W.TopAbs_FACE);
    occt.faces_read = faces.length;
    occt.empty_faces = faces.filter((f) => !subShapes(oc, f, W.TopAbs_WIRE).length).length;
    // each face's own verdict on the shape as read (the face path names these faces when the solid is not valid)
    t = performance.now();
    const ana = new oc.BRepCheck_Analyzer(shape, true, false);
    occt.valid_raw = ana.IsValid_2();
    occt.bad_faces = [];
    faces.forEach((fc, i) => {
      const st = { face: statuses(ana, fc), wire: [], edge: [] };
      for (const w of subShapes(oc, fc, W.TopAbs_WIRE)) st.wire.push(...statuses(ana, w));
      for (const e of subShapes(oc, fc, W.TopAbs_EDGE)) st.edge.push(...statuses(ana, e));
      for (const v of subShapes(oc, fc, W.TopAbs_VERTEX)) st.edge.push(...statuses(ana, v).map((x) => `vertex ${x}`));
      if (st.face.length || st.wire.length || st.edge.length) occt.bad_faces.push({ i, ...st });
    });
    // and the shell's and solid's own statuses
    occt.shell = subShapes(oc, shape, W.TopAbs_SHELL).flatMap((s) => statuses(ana, s));
    occt.solid = subShapes(oc, shape, W.TopAbs_SOLID).flatMap((s) => statuses(ana, s));
    ana.delete();
    occt.check_ms = Math.round(performance.now() - t);
    // the face path's own judge (closed, valid after score's shell fixes, volume)
    t = performance.now();
    const sc = score(oc, shape, mesh);
    Object.assign(occt, { closed: sc.closed, valid: sc.valid, free_edges: sc.free_edges, nonmanifold_edges: sc.nonmanifold_edges,
      shells: sc.shells, volume: sc.volume ?? null, off_mesh: sc.off_mesh ?? null, error: sc.error ?? null });
    occt.vol_err_surfaces = sc.volume != null && row.mesh_volume ? Math.abs(Math.abs(sc.volume) - (Math.abs(row.mesh_volume) + row.bulge)) / Math.abs(row.mesh_volume) : null;
    occt.score_ms = Math.round(performance.now() - t);
    // tessellation at the studio preview's deflection: the faces it could not do
    t = performance.now();
    try {
      const pv = previewMesh(oc, shape, 1e-3 * mesh.diag);
      occt.preview_faces = pv.faces;
      occt.preview_triangles = pv.positions.length / 9;
      occt.untessellated = [];
      faces.forEach((fc, i) => { const loc = new oc.TopLoc_Location_1(); if (oc.BRep_Tool.Triangulation(oc.TopoDS.Face_1(fc), loc, 0).IsNull()) occt.untessellated.push(i); loc.delete(); });
      let v = 0;
      const p = pv.positions;
      for (let o = 0; o < p.length; o += 9) {
        v += (p[o] * (p[o + 4] * p[o + 8] - p[o + 5] * p[o + 7]) - p[o + 1] * (p[o + 3] * p[o + 8] - p[o + 5] * p[o + 6]) + p[o + 2] * (p[o + 3] * p[o + 7] - p[o + 4] * p[o + 6])) / 6;
      }
      occt.preview_volume = v;
    } catch (e) { occt.tess_error = String(e?.message ?? e).slice(0, 120); }
    occt.tess_ms = Math.round(performance.now() - t);
  } catch (e) { row.threw = String(e?.message ?? e).slice(0, 200); }
  console.log(JSON.stringify(row));
}
