//! brepcheck: the judge on face-path solids saved as JSON (test/kernelDump.mjs), one JSON line per file.
//!   brepcheck [--deflection 1e-3] [--budget-ms N] [--threads N] [--problems N] <file.brep.json>...

use brep::{judge_json, watch::Watch, Options};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |k: &str| -> Option<String> {
        let i = args.iter().position(|a| a == k)?;
        let v = args.get(i + 1).cloned();
        args.drain(i..(i + 2).min(args.len()));
        v
    };
    let mut opts = Options::default();
    if let Some(d) = take("--deflection").and_then(|x| x.parse().ok()) {
        opts.deflection = d;
    }
    if let Some(n) = take("--problems").and_then(|x| x.parse().ok()) {
        opts.max_problems = n;
    }
    let budget: Option<f64> = take("--budget-ms").and_then(|x| x.parse().ok());
    if let Some(sf) = take("--dump-face") {
        let (s, f) = sf.split_once(':').map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0))).unwrap_or((0, 0));
        for path in &args {
            let doc: brep::model::Doc = serde_json::from_str(&std::fs::read_to_string(path).expect("read")).expect("json");
            println!("{}", brep::face_loops(&doc, s, f, opts.deflection).unwrap_or_else(|e| serde_json::json!({ "error": e })));
        }
        return;
    }
    let threads: usize = take("--threads").and_then(|x| x.parse().ok()).unwrap_or(1).max(1);
    let files = args;
    let next = AtomicUsize::new(0);
    let out = Mutex::new(());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = files.get(i) else { break };
                let line = match std::fs::read_to_string(path) {
                    Err(e) => serde_json::json!({ "file": path, "error": format!("read: {e}") }).to_string(),
                    Ok(text) => {
                        let watch = Watch::new(None, budget, 4usize << 30);
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| judge_json(&text, &opts, &watch)));
                        match r {
                            Ok(rep) => {
                                let mut v = serde_json::to_value(&rep).unwrap_or_default();
                                v["file"] = serde_json::Value::String(path.clone());
                                v.to_string()
                            }
                            Err(_) => serde_json::json!({ "file": path, "error": "panicked" }).to_string(),
                        }
                    }
                };
                let _g = out.lock();
                println!("{line}");
            });
        }
    });
}
