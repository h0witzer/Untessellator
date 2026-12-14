/**
 * knit/facePath.js — the export's first try for a part with freeform groups: the face path (js/subd/faceExport.js:
 * one trimmed face per painted group, the analytic groups on their own surfaces, the rest fitted B-splines; the STEP
 * written there), judged by the knitter's bar for its own builds (build.js grade: closed, valid, no face off the mesh,
 * within 1% of the mesh's volume), judged and tessellated by our own checker (knit/brep.js, rust/brep) on the solids as
 * built, nothing read back (judge 'occt': the kernel reads the file back to judge and tessellate it, as it did before;
 * also when the checker did not load, and in the lab's comparisons of the two). The volume: the
 * mesh's plus what lies between its chords and the faces' surfaces (faceSolid's bulgeVolume), since true surfaces
 * are off a coarse mesh by its sagitta (00000606_012's own CAD is 1.4% off its mesh's volume); what is left is what a
 * volume check is for, a face inside out or a piece missing. And its surfaces near the mesh all over, not only at
 * score's few points: every face tessellated (the studio's preview, 1e-3 x diagonal), every point of that within
 * OFF_MESH (the knitter's 1% of the diagonal) of the mesh and 99% of them within half that (this branch's suites'
 * bar); and the mesh near the solid all over the same way (each triangle's centroid, by its area: faces that stay on
 * the mesh can still leave part of it uncovered, a trim cutting into its face). When it is not that good, the caller builds with the knitter as before (knitSolid), so no part exports worse
 * than it did.
 *
 * hasFreeform: whether the payload has a group the knitter would fit a B-spline to (no surface, more than
 * FREEFORM_MIN_FACETS triangles). tryFacePath: { step, report, shape, preview } (report as knitSolid's, tier
 * 'analytic', info.path 'faces', info.judge 'brep' or 'occt'; shape the kernel's read, null with our checker) or
 * { rejected: why, info } for the knitter's report.
 */
import { faceExport } from '../subd/faceExport.js';
import { readStep } from './occt.js';
import { KnitMesh } from './mesh.js';
import { score, subShapes, OFF_MESH } from './build.js';
import { previewMesh } from './preview.js';
import { FREEFORM_MIN_FACETS } from './index.js';
import { brepNow, brepDoc } from './brep.js';
import { distNormal, sub, add, dot, scale, cross, norm } from './geometry.js';

// how near the mesh a surface counts as found (ml surfaceScore's tolerance), as a part of the diagonal
const CLOSE = 1e-3;
// a triangle's centroid, in barycentric coordinates
const THIRDS = [1 / 3, 1 / 3, 1 / 3];

export function hasFreeform(labels, surfaces) {
  const count = new Map();
  for (const g of labels) if (g >= 0 && !surfaces.has(g)) count.set(g, (count.get(g) ?? 0) + 1);
  for (const n of count.values()) if (n > FREEFORM_MIN_FACETS) return true;
  return false;
}

export function tryFacePath(oc, payload, { part = 'Part', budgetS = Infinity, close = false, judge = brepNow() ? 'brep' : 'occt', freed = [] } = {}) {
  // the kernel's verdict names faces (invalid, not tessellated, or off the mesh) and the solid is built again, three
  // times at most and within budgetS (the knitter's time after it is what is left): an analytic face named is fitted
  // freely as one B-spline face of its group, a fitted one is cut where its normals turn most (faceSolidSplit). freed:
  // groups an earlier try freed, freed from the start (their surfaces are the same here); the rejection lists the
  // groups freed by its end (freed) for the next try
  const t0 = performance.now(), split = [], seen = new Set(), free = new Set(freed), rounds = [];
  let last = null;
  for (let round = 0; round < 4; round++) {
    const surfaces = free.size ? new Map([...payload.surfaces].filter(([g]) => !free.has(g))) : payload.surfaces;
    const r = attempt(oc, { ...payload, surfaces }, part, split, close, judge);
    const info = r.info ?? r.report.info;
    rounds.push(`${r.step ? 'taken' : r.rejected} [freed ${free.size}, cut ${split.length}, splits ${info.splits?.length ?? 0}]`);
    info.kernel_rounds = round;
    info.freed = free.size;
    info.rounds = rounds;
    if (r.step) return r;
    last = r;
    let added = 0;
    for (const k of r.bad ?? []) {
      if (k.analytic) { if (!free.has(k.label)) { free.add(k.label); added++; } continue; }
      // a fitted face whose group still has a given surface (faceSolidSplit fitted it freely when that surface
      // failed): its surface goes too, or faceSolidSplit will not cut it
      if (payload.surfaces.has(k.label) && !free.has(k.label)) { free.add(k.label); added++; }
      const id = `${k.b}:${k.tris.join(',')}`;
      if (!seen.has(id)) { seen.add(id); split.push(k); added++; }
    }
    if (!added || (performance.now() - t0) / 1000 > budgetS) break;
  }
  return { rejected: last.rejected, info: last.info, freed: [...free] };
}

/**
 * The face path as the last rung before facets. A knit whose solid has facets in it (or no solid) is tried once more
 * as one face per painted group: first the groups as painted, unless the face path already tried that, then with the
 * groups the knitter could build only as facets (knitReport.faces.demoted) fitted as B-splines instead of kept on the
 * surfaces they failed on. A group a try freed (its analytic face named by the checker) starts every later try freed,
 * as do those freed by the face path before the knit (freed, tryFacePath's rejection): a group's surface is the same
 * in every try, so what failed on it once fails again. Returns tryFacePath's result for the first that passes, else
 * the last rejection; info.after_knit records what the knitter made and info.after_knit_how which try was taken.
 */
export function faceAfterKnit(oc, payload, knitReport, { part = 'Part', budgetS = Infinity, triedAsPainted = false, freed = [], judge = brepNow() ? 'brep' : 'occt' } = {}) {
  const demoted = knitReport?.faces?.demoted;
  const was = { tier: knitReport?.tier ?? 'none', facetArea: knitReport?.facetArea ?? null };
  const tries = [];
  if (!triedAsPainted) tries.push(['as painted', payload.surfaces]);
  if (Array.isArray(demoted) && demoted.length) {
    const s = new Map(payload.surfaces);
    for (const g of demoted) s.delete(g);
    tries.push(['facet groups as B-splines', s]);
  }
  const t0 = performance.now(), why = [], learned = new Set(freed);
  let last = { info: {} };
  for (const [how, surfaces] of tries) {
    const left = budgetS - (performance.now() - t0) / 1000;
    if (left <= 0) { why.push(`${how}: out of time`); break; }
    const r = tryFacePath(oc, { ...payload, surfaces }, { part, budgetS: left, close: true, judge, freed: [...learned] });
    const info = r.info ?? r.report?.info;
    if (info) { info.after_knit = was; info.after_knit_how = how; }
    if (r.step) return r;
    for (const g of r.freed ?? []) learned.add(g);
    why.push(`${how}: ${r.rejected}`);
    last = r;
  }
  return { ...last, rejected: why.join('; ') || 'nothing to try' };
}

function attempt(oc, { positions, labels, surfaces, bodies = null, names = null, oriented = false }, part, split, close = false, judge = 'occt') {
  const t0 = performance.now();
  let fx;
  try { fx = faceExport({ positions, labels, surfaces, bodies }, { part, split, names }); } catch (err) { return { rejected: `threw: ${String(err?.message ?? err).slice(0, 160)}`, info: {} }; }
  const info = { ...fx.report.info, face_ms: Math.round(performance.now() - t0) };
  if (fx.error) return { rejected: fx.error, info };
  if (judge === 'brep') return attemptBrep(fx, info, { positions, labels, oriented, surfaces }, close, t0);
  info.judge = 'occt';
  let shape = readStep(oc, fx.step);
  if (!shape) return { rejected: 'the kernel could not read it', info };
  // the reader's shape healing can add faces with no wires, each an unbounded plane (00036039_0_solidcraft: 88 faces
  // written, all bounded, 90 read): they are its artifacts, not the file's, and they wreck the volume integral
  {
    const W = oc.TopAbs_ShapeEnum, empty = subShapes(oc, shape, W.TopAbs_FACE).filter((f) => !subShapes(oc, f, W.TopAbs_WIRE).length);
    if (empty.length) {
      const rs = new oc.BRepTools_ReShape();
      for (const f of empty) rs.Remove(f);
      shape = rs.Apply(shape, W.TopAbs_SHAPE);
      rs.delete();
      info.empty_faces_dropped = empty.length;
    }
  }
  const mesh = new KnitMesh(positions, labels, { oriented });
  const sc = score(oc, shape, mesh, { roundTrip: false }), vm = mesh.volume();   // the shape is already its STEP read back
  // the volume against the mesh's plus the bulge (score's vol_err is against the mesh's alone)
  const volErr = sc.volume != null && vm ? Math.abs(Math.abs(sc.volume) - (Math.abs(vm) + info.bulge_volume)) / Math.abs(vm) : null;
  info.check_ms = Math.round(performance.now() - t0) - info.face_ms;
  info.vol_err_mesh = sc.vol_err;
  info.vol_err_surfaces = volErr;
  const faces = subShapes(oc, shape, oc.TopAbs_ShapeEnum.TopAbs_FACE);
  // the faces the kernel names, as faceExport's keys (the file's order is the read shape's)
  // (the reader's shape healing can split a face, so the counts differ: each read face then takes its key by place)
  const byPlace = faces.length === fx.faceKeys.length ? null : keysByPlace(oc, faces, fx.faceKeys, positions);
  const keyed = (idx) => idx.map((i) => (byPlace ? byPlace[i] : fx.faceKeys[i])).filter(Boolean);
  info.keyed_by_place = byPlace ? `${faces.length} read, ${fx.faceKeys.length} written` : null;
  if (!(sc.closed && sc.valid && !sc.off_mesh && volErr !== null && volErr < 0.01)) {
    let why = !sc.closed ? 'not closed' : !sc.valid ? 'not valid' : sc.off_mesh ? 'faces off the mesh' : `volume ${((volErr ?? 1) * 100).toFixed(2)}% off`;
    let bad = [];
    if (volErr !== null && !(volErr < 1)) {
      // a volume the kernel cannot integrate: list the faces whose parameter box is not bounded
      const W = oc.TopAbs_ShapeEnum;
      info.unbounded = [];
      faces.forEach((fc, i) => {
        const face = oc.TopoDS.Face_1(fc), sa = new oc.BRepAdaptor_Surface_2(face, true);
        const b = [sa.FirstUParameter(), sa.LastUParameter(), sa.FirstVParameter(), sa.LastVParameter()];
        if (!b.every((x) => Math.abs(x) < 1e6 * mesh.diag)) info.unbounded.push(`face ${i}: type ${sa.GetType()?.value ?? sa.GetType()}, ${subShapes(oc, face, W.TopAbs_WIRE).length} wires, ${subShapes(oc, face, W.TopAbs_EDGE).length} edges, key ${JSON.stringify(byPlace ? byPlace[i]?.label : fx.faceKeys[i]?.label)}`);
        sa.delete();
      });
    }
    if (sc.off_mesh) {
      // the faces that strayed (score lists a face once per stray edge)
      const idx = [];
      faces.forEach((fc, i) => { if (sc.offFaces.some((o) => o.IsSame(fc))) idx.push(i); });
      bad = keyed(idx);
      info.off_analytic = bad.filter((k) => k.analytic).length; info.off_fitted = bad.length - info.off_analytic;
      info.off_faces = bad.map((k) => `${k.analytic ? 'analytic' : 'fitted'} ${k.label}: ${k.tris.length} tris`);
      why = `${idx.length} faces off the mesh (${info.off_analytic} analytic, ${info.off_fitted} fitted)`;
    }
    if (sc.closed && !sc.valid) {
      const ana = new oc.BRepCheck_Analyzer(shape, true, false), W = oc.TopAbs_ShapeEnum, idx = [];
      faces.forEach((fc, i) => {
        if (!ana.IsValid_1(fc) || subShapes(oc, fc, W.TopAbs_WIRE).some((w) => !ana.IsValid_1(w)) || subShapes(oc, fc, W.TopAbs_EDGE).some((e) => !ana.IsValid_1(e))) idx.push(i);
      });
      ana.delete();
      bad = keyed(idx);
    }
    return { rejected: why, info, bad };
  }
  let preview;
  try { preview = previewMesh(oc, shape, 1e-3 * mesh.diag); } catch { return { rejected: 'the kernel could not tessellate it', info }; }
  // (the preview leaves out a face it cannot tessellate, and counts only those it drew: a face left with no
  // triangulation after it is one)
  if (preview.faces < faces.length) {
    const idx = [];
    faces.forEach((fc, i) => { const loc = new oc.TopLoc_Location_1(); if (oc.BRep_Tool.Triangulation(oc.TopoDS.Face_1(fc), loc, 0).IsNull()) idx.push(i); loc.delete(); });
    return { rejected: `${faces.length - preview.faces} faces the kernel could not tessellate`, info, bad: keyed(idx) };
  }
  // (each preview point also weighed by a third of its triangle's area for the closeness: the preview is denser where
  // its faces curve, where a coarse mesh's chords are farthest from them)
  const pp = preview.positions, wArea = new Float64Array(pp.length / 3);
  for (let o = 0; o < pp.length; o += 9) {
    const e1 = [pp[o + 3] - pp[o], pp[o + 4] - pp[o + 1], pp[o + 5] - pp[o + 2]], e2 = [pp[o + 6] - pp[o], pp[o + 7] - pp[o + 1], pp[o + 8] - pp[o + 2]];
    wArea[o / 3] = wArea[o / 3 + 1] = wArea[o / 3 + 2] = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 6;
  }
  const bm = close ? bentMesh(positions, labels, surfaces) : null;
  const { far, beyond, near: nearFar, totalNear } = strays(pp, positions, mesh.diag, null, false, wArea, false, bm?.bend);
  info.preview_far = far; info.preview_beyond = beyond; info.preview_close = nearFar / (totalNear || 1);
  if (beyond > 0 || far > 0.01 * (preview.positions.length / 3)) return { rejected: `off the mesh (${beyond} points past 1%, ${far} past 0.5% of its size)`, info };
  const nT = positions.length / 9, cen = new Float64Array(nT * 3), area = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    const o = t * 9, e1 = [0, 1, 2].map((k) => positions[o + 3 + k] - positions[o + k]), e2 = [0, 1, 2].map((k) => positions[o + 6 + k] - positions[o + k]);
    area[t] = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 2;
    for (let k = 0; k < 3; k++) cen[t * 3 + k] = (positions[o + k] + positions[o + 3 + k] + positions[o + 6 + k]) / 3;
  }
  const back = strays(cen, preview.positions, mesh.diag, area, close, area, true);
  info.mesh_far = back.far / (back.total || 1); info.mesh_beyond = back.beyond / (back.total || 1); info.mesh_close = back.near / (back.total || 1);
  if (back.beyond > 0 || back.far > 0.01 * back.total) {
    // the faces whose triangles the solid leaves uncovered (those past 1%, else those past half that) are named, as
    // the kernel's verdicts name faces, so the next round rebuilds them (a trim cutting into its own face)
    const owner = new Int32Array(nT).fill(-1);
    fx.faceKeys.forEach((k, i) => { for (const t of k?.g ?? []) owner[t] = i; });
    const named = new Set();
    for (const t of back.beyondAt.length ? back.beyondAt : back.farAt) if (owner[t] >= 0) named.add(owner[t]);
    const bad = [...named].map((i) => fx.faceKeys[i]);
    info.uncovered_faces = bad.map((k) => `${k.analytic ? 'analytic' : 'fitted'} ${k.label}`);
    return { rejected: `the mesh off the solid (${((100 * back.beyond) / back.total).toFixed(2)}% of its area past 1%, ${((100 * back.far) / back.total).toFixed(2)}% past 0.5% of its size)`, info, bad };
  }
  // after a knit (close): the solid replaces one whose facets lie on the mesh, so it must also be as near the mesh as
  // a surface counts as found (CLOSE x diag, the surface scorer's tolerance) both ways, over 99% of points and area
  if (close && info.mesh_close > 0.01 && info.preview_close <= 0.01) {
    // the preview's triangles are chords, up to its deflection (CLOSE x diag itself, more on B-splines) off the faces:
    // a mesh point past CLOSE from them is measured again, bent by its own surface's sag (bentMesh), to the surface of
    // the face it is nearest
    const sas = new Map(), tol = CLOSE * mesh.diag, limit = 0.01 * back.total;
    // (a point with no preview triangle within reach is past it whatever the surface)
    let past = back.near;
    for (const [i] of back.flagged) past -= area[i];
    for (const [i, t] of back.flagged) {
      const f = preview.face[t];
      let sa = sas.get(f);
      if (!sa) { sa = new oc.ShapeAnalysis_Surface(oc.BRep_Tool.Surface_2(oc.TopoDS.Face_1(faces[f]))); sas.set(f, sa); }
      const q = bm.point(i, THIRDS), gp = new oc.gp_Pnt_3(q[0], q[1], q[2]);
      sa.ValueOfUV(gp, 1e-9 * mesh.diag).delete();
      gp.delete();
      if (!(sa.Gap() <= tol)) past += area[i];
      if (past > limit) break;
    }
    for (const sa of sas.values()) sa.delete();
    info.mesh_close_preview = info.mesh_close;
    info.mesh_close = past / (back.total || 1);
  }
  if (close && (info.preview_close > 0.01 || info.mesh_close > 0.01)) return { rejected: `not close enough to replace facets (${(100 * info.preview_close).toFixed(1)}% of its points and ${(100 * info.mesh_close).toFixed(1)}% of the mesh's area past ${CLOSE * 100}% of its size)`, info };
  const report = { ...fx.report, closed: true, valid: true, vol_err: volErr, free_edges: sc.free_edges ?? 0,
    secs: Math.round((performance.now() - t0) / 100) / 10, info };
  return { step: fx.step, report, shape, preview };
}

/**
 * attempt's judging with our own judge (knit/brep.js, rust/brep) in place of reading the STEP into the kernel: the
 * same bar (closed, valid, every face tessellated, within 1% of the mesh's volume plus the bulge, the preview on the
 * mesh and the mesh on the preview, and after a knit as close as a found surface), the faces named by their written
 * order (faceKeys): nothing is read back, so nothing is split or added.
 */
function attemptBrep(fx, info, { positions, labels, oriented, surfaces }, close, t0) {
  const brep = brepNow();
  if (!brep) return { rejected: 'the checker is not loaded', info };
  const mesh = new KnitMesh(positions, labels, { oriented });
  const { report: jr, preview } = brep.judge(brepDoc(fx.solids, mesh.diag), { deflection: 1e-3, mesh: true });
  info.judge = 'brep';
  info.check_ms = Math.round(performance.now() - t0) - info.face_ms;
  info.judge_ms = Math.round(jr.ms ?? 0);
  info.tolerance_ratio = Math.max(0, ...(jr.solids ?? []).map((s) => s.tolerance_ratio ?? 0));
  info.problems = jr.counts;
  if (jr.error) return { rejected: `the checker could not read it: ${String(jr.error).slice(0, 120)}`, info };
  if (jr.stopped) return { rejected: `the checker stopped (${jr.stopped})`, info };
  const vm = mesh.volume();
  const volErr = jr.volume && vm ? Math.abs(Math.abs(jr.volume) - (Math.abs(vm) + info.bulge_volume)) / Math.abs(vm) : null;
  info.vol_err_mesh = vm ? Math.abs(Math.abs(jr.volume) - Math.abs(vm)) / Math.abs(vm) : null;
  info.vol_err_surfaces = volErr;
  const base = [];
  (jr.solids ?? []).reduce((n, s) => { base.push(n); return n + s.faces; }, 0);
  const keyed = (idx) => idx.map((i) => fx.faceKeys[i]).filter(Boolean);
  const named = (pairs) => keyed(pairs.map(([sI, f]) => base[sI] + f));
  if (!jr.closed) return { rejected: 'not closed', info, bad: named(jr.bad_faces ?? []) };
  if (!jr.valid) return { rejected: 'not valid', info, bad: named(jr.bad_faces ?? []) };
  if (!jr.tessellated) return { rejected: `${jr.untessellated.length} faces the kernel could not tessellate`, info, bad: named(jr.untessellated.map(([sI, f]) => [sI, f])) };
  // a volume off alone names the faces whose shares of it are off (volumeFaces): the checks after it name the faces off
  // the mesh, the mesh off the solid and (after a knit) the faces not close, so they run first and a volume off with
  // any of them is rejected with their faces named
  const volOff = !(volErr !== null && volErr < 0.01) ? `volume ${((volErr ?? 1) * 100).toFixed(2)}% off` : null;
  const also = (why) => (volOff ? `${volOff}; ${why}` : why);
  // the preview on the mesh (in place of score's few points per face): the faces with points past OFF_MESH named
  const pp = preview.positions, wArea = new Float64Array(pp.length / 3);
  for (let o = 0; o < pp.length; o += 9) {
    const e1 = [pp[o + 3] - pp[o], pp[o + 4] - pp[o + 1], pp[o + 5] - pp[o + 2]], e2 = [pp[o + 6] - pp[o], pp[o + 7] - pp[o + 1], pp[o + 8] - pp[o + 2]];
    wArea[o / 3] = wArea[o / 3 + 1] = wArea[o / 3 + 2] = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 6;
  }
  const bm = close ? bentMesh(positions, labels, surfaces) : null;
  const fwd = strays(pp, positions, mesh.diag, null, close, wArea, true, bm?.bend);
  info.preview_far = fwd.far; info.preview_beyond = fwd.beyond; info.preview_close = fwd.near / (fwd.totalNear || 1);
  if (fwd.beyond > 0 || fwd.far > 0.01 * (pp.length / 3)) {
    const faces = new Set((fwd.beyondAt.length ? fwd.beyondAt : fwd.farAt).map((i) => preview.face[Math.floor(i / 3)]));
    const bad = keyed([...faces]);
    info.off_analytic = bad.filter((k) => k.analytic).length; info.off_fitted = bad.length - info.off_analytic;
    info.off_faces = bad.map((k) => `${k.analytic ? 'analytic' : 'fitted'} ${k.label}: ${k.tris.length} tris`);
    return { rejected: also(`off the mesh (${fwd.beyond} points past 1%, ${fwd.far} past 0.5% of its size)`), info, bad };
  }
  const nT = positions.length / 9, cen = new Float64Array(nT * 3), area = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    const o = t * 9, e1 = [0, 1, 2].map((k) => positions[o + 3 + k] - positions[o + k]), e2 = [0, 1, 2].map((k) => positions[o + 6 + k] - positions[o + k]);
    area[t] = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 2;
    for (let k = 0; k < 3; k++) cen[t * 3 + k] = (positions[o + k] + positions[o + 3 + k] + positions[o + 6 + k]) / 3;
  }
  const back = strays(cen, preview.positions, mesh.diag, area, close, area, true);
  info.mesh_far = back.far / (back.total || 1); info.mesh_beyond = back.beyond / (back.total || 1); info.mesh_close = back.near / (back.total || 1);
  if (back.beyond > 0 || back.far > 0.01 * back.total) {
    const owner = new Int32Array(nT).fill(-1);
    fx.faceKeys.forEach((k, i) => { for (const t of k?.g ?? []) owner[t] = i; });
    const namedFaces = new Set();
    for (const t of back.beyondAt.length ? back.beyondAt : back.farAt) if (owner[t] >= 0) namedFaces.add(owner[t]);
    const bad = [...namedFaces].map((i) => fx.faceKeys[i]);
    info.uncovered_faces = bad.map((k) => `${k.analytic ? 'analytic' : 'fitted'} ${k.label}`);
    return { rejected: also(`the mesh off the solid (${((100 * back.beyond) / back.total).toFixed(2)}% of its area past 1%, ${((100 * back.far) / back.total).toFixed(2)}% past 0.5% of its size)`), info, bad };
  }
  const pastAt = [];
  if (close && info.mesh_close > 0.01 && info.preview_close <= 0.01) {
    // a mesh point past CLOSE from the preview is measured again, bent by its own surface's sag (bentMesh), to the
    // surface of the face it is nearest
    const tol = CLOSE * mesh.diag;
    let past = back.near;
    for (const [i] of back.flagged) past -= area[i];
    const byFace = new Map();
    for (const [i, t] of back.flagged) { const f = preview.face[t]; (byFace.get(f) ?? byFace.set(f, []).get(f)).push(i); }
    for (const [f, idx] of byFace) {
      const pts = new Float64Array(idx.length * 3);
      idx.forEach((i, k) => { const q = bm.point(i, THIRDS); pts[k * 3] = q[0]; pts[k * 3 + 1] = q[1]; pts[k * 3 + 2] = q[2]; });
      const d = brep.distances(f, pts);
      idx.forEach((i, k) => { if (!(d && d[k] <= tol)) { past += area[i]; pastAt.push(i); } });
    }
    info.mesh_close_preview = info.mesh_close;
    info.mesh_close = past / (back.total || 1);
  }
  if (close && (info.preview_close > 0.01 || info.mesh_close > 0.01)) {
    // named as the other verdicts name faces, so the next round fits them freely: the fewest faces whose share of what
    // is past CLOSE, largest first, brings each side under its 1% (a found surface that strays from its own group)
    const bad = closeFaces(fx, preview, fwd, back, pastAt, area, wArea, info, positions.length / 9);
    return { rejected: also(`not close enough to replace facets (${(100 * info.preview_close).toFixed(1)}% of its points and ${(100 * info.mesh_close).toFixed(1)}% of the mesh's area past ${CLOSE * 100}% of its size)`), info, bad };
  }
  if (volOff) return { rejected: volOff, info, bad: volumeFaces(fx, jr, base, mesh, vm, info) };
  const report = { ...fx.report, closed: true, valid: true, vol_err: volErr, free_edges: 0,
    secs: Math.round((performance.now() - t0) / 100) / 10, info };
  return { step: fx.step, report, shape: null, preview };
}

/**
 * Each read face's key (faceExport's faceKeys, by their g: payload triangle indices) by place: the key of the mesh
 * triangle nearest most of a 5 x 5 grid of points inside the face (its parameter box, kept where the face is). For
 * when the kernel's reader split faces, so the file's order no longer matches. A face no point of which lands
 * gets null.
 */
function keysByPlace(oc, faces, keys, P) {
  const nT = P.length / 9, owner = new Int32Array(nT).fill(-1);
  keys.forEach((k, i) => { for (const t of k?.g ?? []) owner[t] = i; });
  // a grid of triangle centroids, cells about four median triangles wide
  const C = new Float64Array(nT * 3), sizes = [];
  for (let t = 0; t < nT; t++) {
    const o = t * 9;
    for (let k = 0; k < 3; k++) C[t * 3 + k] = (P[o + k] + P[o + 3 + k] + P[o + 6 + k]) / 3;
    if (t % Math.max(1, Math.floor(nT / 2000)) === 0) sizes.push(Math.hypot(P[o + 3] - P[o], P[o + 4] - P[o + 1], P[o + 5] - P[o + 2]));
  }
  sizes.sort((a, b) => a - b);
  const h = Math.max(4 * (sizes[sizes.length >> 1] || 1), 1e-9), cells = new Map(), key = (x, y, z) => `${x},${y},${z}`;
  for (let t = 0; t < nT; t++) {
    const c = key(Math.floor(C[t * 3] / h), Math.floor(C[t * 3 + 1] / h), Math.floor(C[t * 3 + 2] / h));
    (cells.get(c) ?? cells.set(c, []).get(c)).push(t);
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < C.length; i++) { const k = i % 3; lo[k] = Math.min(lo[k], C[i]); hi[k] = Math.max(hi[k], C[i]); }
  const nearest = (p) => {
    // only points about the part (a ring search far outside it finds nothing, and huge cell indices stop counting)
    if (p.some((x, k) => !Number.isFinite(x) || x < lo[k] - 8 * h || x > hi[k] + 8 * h)) return -1;
    const c = p.map((x) => Math.floor(x / h));
    for (let r = 0; r <= 8; r++) {
      let best = -1, bd = Infinity;
      for (let x = c[0] - r; x <= c[0] + r; x++) for (let y = c[1] - r; y <= c[1] + r; y++) for (let z = c[2] - r; z <= c[2] + r; z++) {
        for (const t of cells.get(key(x, y, z)) ?? []) {
          const d = (C[t * 3] - p[0]) ** 2 + (C[t * 3 + 1] - p[1]) ** 2 + (C[t * 3 + 2] - p[2]) ** 2;
          if (d < bd) { bd = d; best = t; }
        }
      }
      if (best >= 0) return best;
    }
    return -1;
  };
  const IN = oc.TopAbs_State.TopAbs_IN;
  // (a face whose parameter box is not bounded, as a plane read back with no curves on it can be, is not sampled: its
  // grid points would lie astronomically far away)
  const bound = 1e6 * Math.max(Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), 1e-9);
  return faces.map((fc) => {
    const face = oc.TopoDS.Face_1(fc), sa = new oc.BRepAdaptor_Surface_2(face, true);
    const u0 = sa.FirstUParameter(), u1 = sa.LastUParameter(), v0 = sa.FirstVParameter(), v1 = sa.LastVParameter(), votes = new Map();
    if (![u0, u1, v0, v1].every((x) => Number.isFinite(x) && Math.abs(x) < bound)) { sa.delete(); return null; }
    const cls = new oc.BRepTopAdaptor_FClass2d(face, 1e-9);
    for (const fu of [0.1, 0.3, 0.5, 0.7, 0.9]) for (const fv of [0.1, 0.3, 0.5, 0.7, 0.9]) {
      const uv = new oc.gp_Pnt2d_3(u0 + fu * (u1 - u0), v0 + fv * (v1 - v0));
      if (cls.Perform(uv, false) === IN) {
        const q = sa.Value(uv.X(), uv.Y()), t = nearest([q.X(), q.Y(), q.Z()]);
        q.delete();
        if (t >= 0 && owner[t] >= 0) votes.set(owner[t], (votes.get(owner[t]) ?? 0) + 1);
      }
      uv.delete();
    }
    cls.delete(); sa.delete();
    let best = -1, n = 0;
    for (const [k, c] of votes) if (c > n) { n = c; best = k; }
    return best >= 0 ? keys[best] : null;
  });
}

/**
 * The mesh as its own surfaces bend it, for the after-knit closeness: a point of triangle t moved along t's normal by
 * the sag of t's group's surface there, the surface's offset at the point less the part its corners carry (the
 * volume check's rule, build.js bulgeVolume). A tessellator's vertices are on its surfaces and its chords cut across
 * them, so a face on the true surface is the sag off the chords and on the mesh so bent: against the bare chords a
 * pin 10 mm across drawn as a coarse polygon (00006774_036) had its exact cylinder and end caps 1.3 mm off its mesh,
 * past 0.1 % of the part's size. A surface off its vertices is no sag and stays off. Groups with no surface given
 * (fitted here as B-splines) and planes are not bent.
 * bend(p, t): the distance from p to triangle t so bent (at the point of t nearest p); point(t, l): t's point at
 * barycentric l, bent.
 */
function bentMesh(P, labels, surfaces) {
  const cache = new Map();
  const tri = (t) => {
    if (cache.has(t)) return cache.get(t);
    let c = null;
    const s = surfaces.get(labels[t]);
    if (s && s[1] && s[0] !== 'plane') {
      const o = t * 9, a = [P[o], P[o + 1], P[o + 2]], b = [P[o + 3], P[o + 4], P[o + 5]], d = [P[o + 6], P[o + 7], P[o + 8]];
      const N = cross(sub(b, a), sub(d, a)), A2 = norm(N);
      if (A2 > 0) {
        const nf = scale(N, 1 / A2), off = (y) => { const [dist, n] = distNormal(s[0], s[1], y); return -dist * dot(n, nf); };
        c = { nf, off, corner: [off(a), off(b), off(d)] };
      }
    }
    cache.set(t, c);
    return c;
  };
  const point = (t, l) => {
    const o = t * 9, y = [0, 1, 2].map((k) => l[0] * P[o + k] + l[1] * P[o + 3 + k] + l[2] * P[o + 6 + k]), c = tri(t);
    if (!c) return y;
    const sag = c.off(y) - (l[0] * c.corner[0] + l[1] * c.corner[1] + l[2] * c.corner[2]);
    return Number.isFinite(sag) ? add(y, scale(c.nf, sag)) : y;
  };
  const bend = (p, t) => {
    const o = t * 9, q = point(t, nearestBary([P[o], P[o + 1], P[o + 2]], [P[o + 3], P[o + 4], P[o + 5]], [P[o + 6], P[o + 7], P[o + 8]], p));
    return norm(sub(p, q));
  };
  return { bend, point };
}

/** The barycentric coordinates of the point of triangle abc nearest p (Ericson's closest point on a triangle). */
function nearestBary(a, b, c, p) {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a), d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [1, 0, 0];
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [0, 1, 0];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); return [1 - v, v, 0]; }
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [0, 0, 1];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); return [1 - w, 0, w]; }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return [0, 1 - w, w]; }
  const den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
  return [1 - v - w, v, w];
}

/**
 * How many of the points `pts` (flat xyz) lie farther than CLOSE x diag from the triangle soup P (near), farther than
 * OFF_MESH / 2 x diag (far), and farther than OFF_MESH x diag (beyond): exact point-triangle distances over a grid of
 * the triangles. w: a weight per point (near, far, beyond and total then sums of them; wNear for near and totalNear
 * alone, w unless given). flag: also list the points past
 * CLOSE with the triangle each is nearest ([point, triangle]; one past the 1-ring of cells is not listed). mark: also
 * list the points past half OFF_MESH (farAt) and past OFF_MESH (beyondAt). bend: P's triangles as their surfaces
 * bend them, for the CLOSE test (bentMesh's bend: a point past CLOSE of the bare triangles but within it of one so bent
 * is near).
 */
/**
 * The faces a closeness verdict names: on each side past its 1%, the faces holding what is past CLOSE (the preview's
 * points by their face; the mesh's triangles, past after the bent measure or, unmeasured, as flagged, by the face
 * written for their group), largest share first, until what is left is within the 1%.
 */
function closeFaces(fx, preview, fwd, back, pastAt, area, wArea, info, nT) {
  const named = new Set();
  const take = (share, total) => {
    let left = 0;
    for (const v of share.values()) left += v;
    for (const [i, v] of [...share].sort((a, b) => b[1] - a[1])) { if (left <= 0.01 * total) break; named.add(i); left -= v; }
  };
  if (info.preview_close > 0.01) {
    const share = new Map();
    for (const [v] of fwd.flagged) { const f = preview.face[Math.floor(v / 3)]; share.set(f, (share.get(f) ?? 0) + wArea[v]); }
    take(share, fwd.totalNear);
  }
  if (info.mesh_close > 0.01) {
    const owner = new Int32Array(nT).fill(-1);
    fx.faceKeys.forEach((k, i) => { for (const t of k?.g ?? []) owner[t] = i; });
    const share = new Map();
    for (const t of pastAt.length ? pastAt : back.flagged.map(([i]) => i)) if (owner[t] >= 0) share.set(owner[t], (share.get(owner[t]) ?? 0) + area[t]);
    take(share, back.total);
  }
  const bad = [...named].map((i) => fx.faceKeys[i]).filter(Boolean);
  info.far_faces = bad.map((k) => `${k.analytic ? 'analytic' : 'fitted'} ${k.label}`);
  return bad;
}

/**
 * The faces a volume verdict names: each face's share of its solid's volume (the checker's, integrated over its
 * surface about the solid's origin, the mean of its points) against its group's (its mesh triangles' about the same
 * origin, plus the volume between them and its surface, faceSolid's bulge); the faces off in the direction the whole
 * is off, largest first, until what is left is within the 1%. Faces that miss each other (their edges off their
 * surfaces, within the tolerance) bound no volume across the gap, and what is missed counts by its lever from the
 * origin: the faces it lies at come first, as the ends of a long pin whose chamfers were painted in slivers
 * (00001439_023).
 */
function volumeFaces(fx, jr, base, mesh, vm, info) {
  if (!Array.isArray(jr.volumes)) return [];
  const { V, T, src } = mesh;
  let nSoup = 0;
  for (const s of src) if (s + 1 > nSoup) nSoup = s + 1;   // (a loop: too many to spread into Math.max in a browser)
  const kept = new Int32Array(nSoup).fill(-1);
  src.forEach((s, t) => { kept[s] = t; });
  const origins = fx.solids.map(({ points }) => {
    const o = [0, 0, 0], n = Math.max(points.length, 1);
    for (const p of points) for (let k = 0; k < 3; k++) o[k] += p[k] / n;
    return o;
  });
  const tet = (o, a, b, c) => dot(sub(a, o), cross(sub(b, o), sub(c, o))) / 6;
  const off = jr.volumes.map((v, i) => {
    const k = fx.faceKeys[i], si = base.findLastIndex((b0) => b0 <= i), o = origins[si];
    if (!k || !o) return 0;
    let m = k.bulge ?? 0;
    for (const t of k.g ?? []) { const kt = kept[t]; if (kt >= 0) { const [a, b, c] = T[kt]; m += tet(o, V[a], V[b], V[c]); } }
    return v - m;
  });
  // the whole's error as the volume verdict measured it (signed: the solid's less the mesh's plus the bulge)
  const err = Math.abs(jr.volume) - (Math.abs(vm) + info.bulge_volume), sgn = Math.sign(err), bar = 0.01 * Math.abs(vm);
  info.volume_faces_sum = Math.round(off.reduce((s, x) => s + x, 0) * 10) / 10;
  info.volume_err = Math.round(err * 10) / 10;
  const named = [];
  let left = err;
  for (const i of [...off.keys()].filter((i) => Math.sign(off[i]) === sgn).sort((a, b) => Math.abs(off[b]) - Math.abs(off[a]))) {
    if (Math.abs(left) <= bar) break;
    named.push(i); left -= off[i];
  }
  const bad = named.map((i) => fx.faceKeys[i]).filter(Boolean);
  info.volume_faces = named.map((i) => `${fx.faceKeys[i].analytic ? 'analytic' : 'fitted'} ${fx.faceKeys[i].label}: ${Math.round(off[i])}`);
  return bad;
}

function strays(pts, P, diag, w = null, flag = false, wNear = w, mark = false, bend = null) {
  const h = (OFF_MESH / 2) * diag, cells = new Map(), key = (x, y, z) => `${x},${y},${z}`;
  const nT = P.length / 9;
  for (let t = 0; t < nT; t++) {
    const o = t * 9, lo = [0, 1, 2].map((k) => Math.floor(Math.min(P[o + k], P[o + 3 + k], P[o + 6 + k]) / h)), hi = [0, 1, 2].map((k) => Math.floor(Math.max(P[o + k], P[o + 3 + k], P[o + 6 + k]) / h));
    for (let x = lo[0]; x <= hi[0]; x++) for (let y = lo[1]; y <= hi[1]; y++) for (let z = lo[2]; z <= hi[2]; z++) (cells.get(key(x, y, z)) ?? cells.set(key(x, y, z), []).get(key(x, y, z))).push(t);
  }
  const dist2 = (p, t) => {
    const o = t * 9, a = [P[o], P[o + 1], P[o + 2]], b = [P[o + 3], P[o + 4], P[o + 5]], c = [P[o + 6], P[o + 7], P[o + 8]];
    const sb = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]], dt = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const ab = sb(b, a), ac = sb(c, a), ap = sb(p, a), d1 = dt(ab, ap), d2 = dt(ac, ap);
    let q;
    if (d1 <= 0 && d2 <= 0) q = a;
    else {
      const bp = sb(p, b), d3 = dt(ab, bp), d4 = dt(ac, bp), cp = sb(p, c), d5 = dt(ab, cp), d6 = dt(ac, cp);
      const vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
      if (d3 >= 0 && d4 <= d3) q = b;
      else if (d6 >= 0 && d5 <= d6) q = c;
      else if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]; }
      else if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]; }
      else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); q = [b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]; }
      else { const den = 1 / (va + vb + vc), v = vb * den, w = vc * den; q = [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]; }
    }
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  };
  // nearest within the cells r rings round p (2 rings reach 2h = OFF_MESH x diag)
  let bestT = -1;
  const near = (p, rings) => {
    const c = p.map((x) => Math.floor(x / h));
    let best = Infinity;
    bestT = -1;
    for (let x = c[0] - rings; x <= c[0] + rings; x++) for (let y = c[1] - rings; y <= c[1] + rings; y++) for (let z = c[2] - rings; z <= c[2] + rings; z++) {
      for (const t of cells.get(key(x, y, z)) ?? []) { const d = dist2(p, t); if (d < best) { best = d; bestT = t; } }
    }
    return Math.sqrt(best);
  };
  // whether a triangle of the 1-ring round p is within CLOSE of it as bend measures
  const nearBent = (p) => {
    const c = p.map((x) => Math.floor(x / h));
    for (let x = c[0] - 1; x <= c[0] + 1; x++) for (let y = c[1] - 1; y <= c[1] + 1; y++) for (let z = c[2] - 1; z <= c[2] + 1; z++) {
      for (const t of cells.get(key(x, y, z)) ?? []) if (bend(p, t) <= CLOSE * diag) return true;
    }
    return false;
  };
  let close = 0, totalNear = 0, far = 0, beyond = 0, total = 0;
  const flagged = [], farAt = [], beyondAt = [];
  for (let i = 0; i < pts.length; i += 3) {
    const p = [pts[i], pts[i + 1], pts[i + 2]], wi = w ? w[i / 3] : 1, wn = wNear ? wNear[i / 3] : 1, d = near(p, 1);
    total += wi; totalNear += wn;
    if (d > CLOSE * diag && !(bend && nearBent(p))) { close += wn; if (flag && bestT >= 0) flagged.push([i / 3, bestT]); }
    if (d <= h) continue;
    far += wi;
    if (mark) farAt.push(i / 3);
    if (near(p, 2) > 2 * h) { beyond += wi; if (mark) beyondAt.push(i / 3); }
  }
  return { near: close, totalNear, far, beyond, total, flagged, farAt, beyondAt };
}
