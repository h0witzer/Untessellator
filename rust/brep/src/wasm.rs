//! The judge as a plain wasm module (as rust/ssi-wasm: no wasm-bindgen glue), for js/knit: the caller writes the
//! solids' JSON into memory from `brep_alloc`, calls `brep_judge`, and reads the report (JSON) and, when asked, the
//! preview's triangles (f32 positions and normals, 9 a triangle; u32 face per triangle) from the pointers the
//! getters give. Its one import is `env.brep_now` (milliseconds, for the deadline).

use crate::{face_distances, judge, model::Doc, model::Solid, solids_of, watch::Watch, Options, Report};
use std::cell::RefCell;

thread_local! {
    static REPORT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static POS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static NRM: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static FACE: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static EDGES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static SOLIDS: RefCell<Vec<Solid>> = const { RefCell::new(Vec::new()) };
    static DIST: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn brep_alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// p and n from brep_alloc.
#[no_mangle]
pub unsafe extern "C" fn brep_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n.max(1)));
}

/// Judges the n bytes of JSON at p. deflection: as a part of the diagonal; budget_ms <= 0: none; mesh != 0: keep the
/// triangles. Returns the report's length (read it from brep_report_ptr).
///
/// # Safety
/// p..p+n is the caller's JSON, written into memory from brep_alloc.
#[no_mangle]
pub unsafe extern "C" fn brep_judge(p: *const u8, n: usize, deflection: f64, budget_ms: f64, mesh: u32) -> usize {
    let text = std::str::from_utf8(std::slice::from_raw_parts(p, n)).unwrap_or("");
    let mut opts = Options::default();
    if deflection > 0.0 {
        opts.deflection = deflection;
    }
    opts.mesh = mesh != 0;
    let watch = Watch::new(None, if budget_ms > 0.0 { Some(budget_ms) } else { None }, 1usize << 30);
    let mut r = match serde_json::from_str::<Doc>(text) {
        Ok(doc) => {
            SOLIDS.with(|b| *b.borrow_mut() = solids_of(&doc).unwrap_or_default());
            if let Some(m) = doc.max_problems {
                opts.max_problems = m;
            }
            judge(&doc, &opts, &watch)
        }
        Err(e) => Report { error: Some(format!("unreadable: {e}")), ..Default::default() },
    };
    let m = r.mesh.take().unwrap_or_default();
    EDGES.with(|b| *b.borrow_mut() = m.edges);
    POS.with(|b| *b.borrow_mut() = m.positions);
    NRM.with(|b| *b.borrow_mut() = m.normals);
    FACE.with(|b| *b.borrow_mut() = m.face);
    let json = serde_json::to_vec(&r).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}").into_bytes());
    let len = json.len();
    REPORT.with(|b| *b.borrow_mut() = json);
    len
}

#[no_mangle]
pub extern "C" fn brep_report_ptr() -> *const u8 {
    REPORT.with(|b| b.borrow().as_ptr())
}
#[no_mangle]
pub extern "C" fn brep_positions_ptr() -> *const f32 {
    POS.with(|b| b.borrow().as_ptr())
}
#[no_mangle]
pub extern "C" fn brep_normals_ptr() -> *const f32 {
    NRM.with(|b| b.borrow().as_ptr())
}
#[no_mangle]
pub extern "C" fn brep_faces_ptr() -> *const u32 {
    FACE.with(|b| b.borrow().as_ptr())
}
/// Triangles in the last preview.
#[no_mangle]
pub extern "C" fn brep_triangles() -> usize {
    FACE.with(|b| b.borrow().len())
}
#[no_mangle]
pub extern "C" fn brep_edges_ptr() -> *const f32 {
    EDGES.with(|b| b.borrow().as_ptr())
}
/// Floats in the last preview's edges (6 a segment).
#[no_mangle]
pub extern "C" fn brep_edges_len() -> usize {
    EDGES.with(|b| b.borrow().len())
}

/// How far each of the n points (x, y, z, f64, written from brep_alloc) is from the surface of face `face` of the
/// last judged solids (counted across them in order); read n distances from brep_dist_ptr. Returns 0 when there is no
/// such face.
///
/// # Safety
/// p..p+24n written by the caller into memory from brep_alloc.
#[no_mangle]
pub unsafe extern "C" fn brep_distances(face: usize, p: *const f64, n: usize) -> u32 {
    let pts = std::slice::from_raw_parts(p, 3 * n);
    match SOLIDS.with(|s| face_distances(&s.borrow(), face, pts)) {
        Some(d) => {
            DIST.with(|b| *b.borrow_mut() = d);
            1
        }
        None => 0,
    }
}
#[no_mangle]
pub extern "C" fn brep_dist_ptr() -> *const f64 {
    DIST.with(|b| b.borrow().as_ptr())
}

/// Writes the STEP file of the n bytes of JSON at p (a record, model.rs) with rust/brep's own writer (step.rs);
/// pcurves != 0: each fitted edge's pcurves too (as the writer's default). Returns the length of the result, read from brep_report_ptr: the
/// file, or (when it cannot be written) JSON {"error": why}.
///
/// # Safety
/// p..p+n is the caller's JSON, written into memory from brep_alloc.
#[no_mangle]
pub unsafe extern "C" fn brep_step(p: *const u8, n: usize, pcurves: u32) -> usize {
    let text = std::str::from_utf8(std::slice::from_raw_parts(p, n)).unwrap_or("");
    let opts = crate::step::Options { pcurves: pcurves != 0, ..Default::default() };
    let out = serde_json::from_str::<Doc>(text)
        .map_err(|e| format!("unreadable: {e}"))
        .and_then(|doc| crate::step::write(&doc, &opts))
        .unwrap_or_else(|e| serde_json::json!({ "error": e }).to_string())
        .into_bytes();
    let len = out.len();
    REPORT.with(|b| *b.borrow_mut() = out);
    len
}
