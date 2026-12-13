/**
 * knit/brep.js — our own B-rep judge (rust/brep as a plain wasm module, one import: env.brep_now), in place of
 * reading the STEP back into OCCT: the solids as faceExport built them in, the verdict (closed, valid, every face
 * tessellated, volume and area integrated over the true surfaces, the problems by kind with what was measured
 * against what it may be) and the preview out, and distances from points to a face's surface.
 *
 * Judged against OCCT on the face path's builds of 347 lab parts (test/faceJudge.mjs): the face path takes 294 with
 * it and 290 with OCCT, in about a third of the judging time. Every build only it refuses has a defect beyond the
 * file's own tolerance (an edge running past its corner and back, loops crossing, a loop gap); those only OCCT refuses
 * are its mesher failing or its mass integral wrong (its own mesh agrees with ours). Read back into OCCT
 * (test/faceCross.mjs), every file it took was closed and 276 of 294 passed all OCCT's checks (the rest: its mesher, or
 * a wire check inside the tolerance).
 *
 *   const brep = await loadBrep();
 *   const { report, preview } = brep.judge(brepDoc(fx.solids, diag), { mesh: true });
 *   const d = brep.distances(face, Float64Array.of(x, y, z, ...));     // after judge, its solids
 *   const text = brep.step({ name, stamp, ...brepDoc(fx.solids) });     // the STEP file, our own writer
 *
 * preview as knit/preview.js gives it: {positions, normals (9 a triangle), face (Int32Array, per triangle, counted
 * across the solids in order), types (per face), edges (6 a segment, seams left out), faces}.
 *
 * brep.wasm is rust/brep built for wasm32-unknown-unknown (cargo build --release --target wasm32-unknown-unknown
 * --lib in rust/brep; target/wasm32-unknown-unknown/release/brep.wasm), committed as built; the crates compiled into
 * it are in brep/NOTICE.
 */

let loading = null, ready = null;

/** The module, instantiated once. */
export function loadBrep() {
  loading ??= (async () => {
    const url = new URL('./brep/brep.wasm', import.meta.url);
    const bytes = url.protocol === 'file:'
      ? (await import('node:fs')).readFileSync(url)
      : new Uint8Array(await (await fetch(url)).arrayBuffer());
    const imports = { env: { brep_now: () => performance.now() } };
    const module = await WebAssembly.compile(bytes);
    const instance = await WebAssembly.instantiate(module, imports);
    // a panic in the module traps (a RuntimeError) and can leave its memory mid-change: the call reports it, and the
    // next call gets a fresh instance of the same module
    const cur = { x: instance.exports, reset: () => { cur.x = new WebAssembly.Instance(module, imports).exports; } };
    return (ready = wrap(cur));
  })();
  return loading;
}

/** The module once loaded, else null (the face path's builds are synchronous). */
export const brepNow = () => ready;

/** The judge's input: the solids faceExport built (faceStep's), with what the judge reads and nothing else. */
export function brepDoc(solids, diag = null) {
  return {
    diag,
    solids: solids.map((s) => ({
      name: s.name, tolerance: s.tolerance, points: s.points,
      faces: s.faces.map((f) => ({ params: f.params, sense: f.sense, bounds: f.bounds })),
      edges: s.edges.map((e) => ({ v0: e.v0, v1: e.v1, curve: e.curve ?? null, exact: e.exact ?? null,
        pcurves: (e.pcurves ?? []).map((p) => ({ face: p.face, pc: p.pc, rev: p.rev })), seam: e.seam ?? null })),
    })),
  };
}

const TYPE = { plane: 'plane', cylinder: 'cylinder', cone: 'cone', sphere: 'sphere', torus: 'torus' };

function wrap(cur) {
  const enc = new TextEncoder(), dec = new TextDecoder();
  const trapped = (err) => err instanceof WebAssembly.RuntimeError;
  const api = raw(cur, enc, dec);
  return {
    judge(doc, opts) {
      try { return api.judge(doc, opts); } catch (err) {
        if (!trapped(err)) throw err;
        cur.reset();
        globalThis.__brepTrap?.(doc, err);
        return { report: { error: `the checker stopped (${err.message})` }, preview: null };
      }
    },
    step(doc, opts) {
      try { return api.step(doc, opts); } catch (err) {
        if (!trapped(err)) throw err;
        cur.reset();
        globalThis.__brepTrap?.(doc, err);
        throw new Error(`STEP writer stopped (${err.message})`);
      }
    },
    distances(face, pts) {
      try { return api.distances(face, pts); } catch (err) {
        if (!trapped(err)) throw err;
        cur.reset();
        return null;
      }
    },
  };
}

function raw(cur, enc, dec) {
  return {
    /**
     * The verdict on doc (brepDoc's). deflection: the preview's, as a part of the diagonal; budgetMs: a deadline
     * (report.stopped 'deadline' past it); mesh: keep the preview.
     */
    judge(doc, { deflection = 1e-3, budgetMs = 0, mesh = true } = {}) {
      const x = cur.x;
      const bytes = enc.encode(JSON.stringify(doc));
      const p = x.brep_alloc(bytes.length);
      new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
      let n;
      try {
        n = x.brep_judge(p, bytes.length, deflection, budgetMs, mesh ? 1 : 0);
      } finally {
        x.brep_free(p, bytes.length);
      }
      const report = JSON.parse(dec.decode(new Uint8Array(x.memory.buffer, x.brep_report_ptr(), n)));
      if (!mesh) return { report, preview: null };
      const nt = x.brep_triangles();
      const preview = {
        positions: new Float32Array(x.memory.buffer, x.brep_positions_ptr(), nt * 9).slice(),
        normals: new Float32Array(x.memory.buffer, x.brep_normals_ptr(), nt * 9).slice(),
        face: Int32Array.from(new Uint32Array(x.memory.buffer, x.brep_faces_ptr(), nt)),
        edges: new Float32Array(x.memory.buffer, x.brep_edges_ptr(), x.brep_edges_len()).slice(),
        types: (report.types ?? []).map((t) => TYPE[t] ?? 'freeform'),
      };
      preview.faces = preview.types.length;
      return { report, preview };
    },
    /**
     * The STEP file of doc (brepDoc's, with name and stamp) from rust/brep's own writer (rust/brep/src/step.rs): an
     * exact edge its 3D curve alone and no seam a reader lays itself, as the Onshape originals every reader takes are
     * written; a fitted edge with its pcurves (pcurves: false leaves them out). Throws with the writer's reason when
     * the record can't be written.
     */
    step(doc, { pcurves = true } = {}) {
      const x = cur.x;
      const bytes = enc.encode(JSON.stringify(doc));
      const p = x.brep_alloc(bytes.length);
      new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
      let n;
      try {
        n = x.brep_step(p, bytes.length, pcurves ? 1 : 0);
      } finally {
        x.brep_free(p, bytes.length);
      }
      const text = dec.decode(new Uint8Array(x.memory.buffer, x.brep_report_ptr(), n));
      if (!text.startsWith('ISO-10303-21;')) { globalThis.__stepFail?.(doc, text); throw new Error(`STEP writer: ${JSON.parse(text).error}`); }
      return text;
    },
    /** How far each point (x, y, z in turn) is from face's surface (the last judged solids; faces counted across them). */
    distances(face, pts) {
      const x = cur.x;
      const n = pts.length / 3, bytes = pts.length * 8;
      const p = x.brep_alloc(bytes);
      new Float64Array(x.memory.buffer, p, pts.length).set(pts);
      let ok;
      try {
        ok = x.brep_distances(face, p, n);
      } finally {
        x.brep_free(p, bytes);
      }
      return ok ? new Float64Array(x.memory.buffer, x.brep_dist_ptr(), n).slice() : null;
    },
  };
}
