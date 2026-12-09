/**
 * threadScore.mjs — the studio's export of a threaded part, graded against its true B-rep (test/makeThreads.mjs).
 *
 * WHY. The thread pass (js/helical.js) has to be judged against the true surfaces, not against the mesh or the
 * old code's output. Each mesh triangle carries its true face, and every vertex of a mesh lies on the true
 * surface (OCCT's and gmsh's nodes are placed on the face), so both the grouping and the exported surfaces can
 * be checked without the code under test.
 *
 * Per part and mesher, from test/studioExport.mjs --dump (groups per triangle, the STEP, the report):
 *   once        a true face whose largest group L holds >= 95% of the face's area, and >= 95% of L's area lies
 *               on the face's true surface (faces on one surface, such as a flank the truth cut turn by turn,
 *               or wall strips a groove cut apart, may share L): found in one piece, on its own surface
 *   per surface groups needed to cover 95% of each true surface's area (1 is one piece)
 *   spurious    groups that are the largest group of no true face (extra faces in the solid)
 *   export      tier, closed and valid, faces in the STEP, its volume against the true solid's
 * No distance from the true surface to the STEP: projecting onto the untrimmed surfaces of the STEP's faces can
 * only come out nearer (a cone extended past its face passes close to a helicoid), and the trimmed measure on an
 * exported helicoid of a thousand spans needs more memory than OCCT's wasm heap gives on a 2 GB machine. The
 * volume against the true solid's is the export's accuracy here.
 * Scores are reported for all faces and for thread faces (the sweep's: flanks and the groove's root).
 *
 * Usage:  node test/threadScore.mjs <truth dir> <run dir> [--json out.json] [--only <part>-<mesher>]
 *                                  [--append rows.jsonl]
 * OCCT's heap only grows, and an analytic export's helicoids are large: on a 2 GB machine score one mesh per
 * process (--only, --append).
 *   <truth dir>  test/makeThreads.mjs's output: <part>.truth.json, <part>-<mesher>.fid
 *   <run dir>    test/studioExport.mjs <run dir> <truth dir>/<part>-<mesher>.stl ... --dump
 */

import { readFileSync, writeFileSync, appendFileSync, existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { loadOcct } from '../js/knit/index.js';

const args = process.argv.slice(2);
const flag = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args.splice(i, 2)[1] : d; };
const JSON_OUT = flag('--json', null), ONLY = flag('--only', null), APPEND = flag('--append', null);
const [TRUTH, RUN] = args;
if (!TRUTH || !RUN) { console.error('usage: node test/threadScore.mjs <truth dir> <run dir> [--json out.json]'); process.exit(2); }

const int32 = (path) => { const b = readFileSync(path); return new Int32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const float32 = (path) => { const b = readFileSync(path); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };

const oc = await loadOcct();

function readStep(path) {
  oc.FS.writeFile('/score.step', readFileSync(path));
  const rd = new oc.STEPControl_Reader_1();
  rd.ReadFile('/score.step');
  rd.TransferRoots(new oc.Message_ProgressRange_1());
  return rd.OneShape();
}

function volume(shape) {
  const p = new oc.GProp_GProps_1();
  oc.BRepGProp.VolumeProperties_1(shape, p, false, false, false);
  return p.Mass();
}

const area = (P, t) => {
  const o = t * 9, e = [0, 1, 2].map((a) => P[o + 3 + a] - P[o + a]), f = [0, 1, 2].map((a) => P[o + 6 + a] - P[o + a]);
  return Math.hypot(e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]) / 2;
};
const pct = (xs, q) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : NaN; };

const rows = [];
for (const file of readdirSync(TRUTH).filter((f) => f.endsWith('.truth.json')).sort()) {
  const part = file.replace(/\.truth\.json$/, '');
  const truth = JSON.parse(readFileSync(join(TRUTH, file), 'utf8'));
  const faces = truth.faces;
  const diag = Math.hypot(...(truth.part.body ?? [truth.part.major * 3.2, truth.part.major * 3.2, truth.part.length + 4]));
  for (const mesher of readdirSync(TRUTH).filter((f) => f.startsWith(`${part}-`) && f.endsWith('.fid')).map((f) => f.slice(part.length + 1, -4)).sort()) {
    const name = `${part}-${mesher}`;
    if (ONLY && name !== ONLY) continue;
    if (!existsSync(join(RUN, `${name}.json`))) { console.log(`${name}: no run`); continue; }
    const report = JSON.parse(readFileSync(join(RUN, `${name}.json`), 'utf8'));
    const tf = int32(join(TRUTH, `${name}.fid`)), P = float32(join(RUN, `${name}.pos`)), g = int32(join(RUN, `${name}.fid`));
    if (tf.length !== g.length) throw new Error(`${name}: ${tf.length} true triangles, ${g.length} painted`);
    // areas: per face, per group, per (face, group), per (group, surface)
    const A = Float64Array.from({ length: tf.length }, (_, t) => area(P, t));
    const faceArea = new Map(), groupArea = new Map(), fg = new Map(), gs = new Map(), surfArea = new Map(), sg = new Map();
    const add = (m, k, v) => m.set(k, (m.get(k) ?? 0) + v);
    for (let t = 0; t < tf.length; t++) {
      const f = tf[t], s = faces[f].surface;
      add(faceArea, f, A[t]); add(groupArea, g[t], A[t]); add(fg, `${f} ${g[t]}`, A[t]); add(gs, `${g[t]} ${s}`, A[t]);
      add(surfArea, s, A[t]); add(sg, `${s} ${g[t]}`, A[t]);
    }
    const largest = new Map();
    for (const [k, a] of fg) { const [f, gr] = k.split(' ').map(Number); if (!largest.has(f) || a > largest.get(f)[1]) largest.set(f, [gr, a]); }
    const score = (pick) => {
      let n = 0, once = 0;
      for (const f of faces.filter(pick)) {
        if (!faceArea.get(f.id)) continue;
        n++;
        const [L, a] = largest.get(f.id);
        if (a >= 0.95 * faceArea.get(f.id) && (gs.get(`${L} ${f.surface}`) ?? 0) >= 0.95 * groupArea.get(L)) once++;
      }
      return { faces: n, once };
    };
    const all = score(() => true), thread = score((f) => f.thread);
    // groups to cover 95% of each surface
    const per = [];
    for (const [s, total] of surfArea) {
      const parts = [...sg].filter(([k]) => +k.split(' ')[0] === s).map(([, a]) => a).sort((x, y) => y - x);
      let got = 0, k = 0;
      while (got < 0.95 * total) got += parts[k++];
      per.push(k);
    }
    const Ls = new Set([...largest.values()].map(([gr]) => gr));
    const spurious = [...groupArea.keys()].filter((gr) => !Ls.has(gr)).length;
    // the export against the true solid
    let vol = null, stepFaces = null;
    if (report.tier === 'faceted') {
      // a faceted export is the input mesh, triangle for triangle: its volume from the mesh (the divergence theorem),
      // without reading a STEP of every triangle into OCCT's heap
      vol = 0;
      for (let t = 0; t < tf.length; t++) {
        const o = t * 9, [ax, ay, az, bx, by, bz, cx, cy, cz] = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((k) => P[o + k]);
        vol += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6;
      }
      vol = Math.abs(vol);
      stepFaces = tf.length;
    } else if (existsSync(join(RUN, `${name}.step`))) {
      const shape = readStep(join(RUN, `${name}.step`));
      vol = volume(shape);
      let n = 0;
      const ex = new oc.TopExp_Explorer_2(shape, oc.TopAbs_ShapeEnum.TopAbs_FACE, oc.TopAbs_ShapeEnum.TopAbs_SHAPE);
      for (; ex.More(); ex.Next()) n++;
      stepFaces = n;
    }
    const row = {
      part, mesher, triangles: tf.length, trueFaces: faces.length, trueSurfaces: surfArea.size, groups: groupArea.size,
      once: all.once, faces: all.faces, threadOnce: thread.once, threadFaces: thread.faces,
      groupsPerSurface: +(per.reduce((a, b) => a + b, 0) / per.length).toFixed(2), worstSurface: Math.max(...per), spurious,
      tier: report.tier, closed: report.closed, valid: report.valid, stepFaces,
      volErr: vol === null ? null : +(Math.abs(vol - truth.volume) / truth.volume).toExponential(2),
    };
    rows.push(row);
    if (APPEND) appendFileSync(APPEND, `${JSON.stringify(row)}\n`);
    console.log(`${name}: once ${row.once}/${row.faces} (thread ${row.threadOnce}/${row.threadFaces}), ${row.groups} groups for ${row.trueSurfaces} surfaces `
      + `(${row.groupsPerSurface} per surface, worst ${row.worstSurface}), ${spurious} spurious · ${row.tier} ${row.valid ? 'valid' : 'INVALID'}, `
      + `${stepFaces} STEP faces, volume ${row.volErr} off the true solid's`);
  }
}
if (JSON_OUT) writeFileSync(JSON_OUT, JSON.stringify(rows, null, 1));
