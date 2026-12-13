//! brepstep: B-rep records (JSON, rust/brep/src/model.rs) written as STEP by rust/brep's own writer, one JSON line
//! per file (bytes, time, or why not).
//!   brepstep [--bare] --out <dir> <file.brep.json>...

use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = brep::step::Options::default();
    if let Some(i) = args.iter().position(|a| a == "--bare") {
        opts.pcurves = false;
        args.remove(i);
    }
    let out = match args.iter().position(|a| a == "--out") {
        Some(i) if i + 1 < args.len() => {
            let d = args[i + 1].clone();
            args.drain(i..i + 2);
            d
        }
        _ => {
            eprintln!("usage: brepstep [--bare] --out <dir> <file.brep.json>...");
            std::process::exit(2);
        }
    };
    std::fs::create_dir_all(&out).expect("make the out dir");
    for path in &args {
        let t0 = Instant::now();
        let stem = std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("part").trim_end_matches(".json").trim_end_matches(".brep").to_string();
        let res = std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|t| serde_json::from_str::<brep::model::Doc>(&t).map_err(|e| e.to_string()))
            .and_then(|d| brep::step::write(&d, &opts));
        let row = match res {
            Ok(text) => {
                let file = format!("{out}/{stem}.step");
                std::fs::write(&file, &text).expect("write the step file");
                serde_json::json!({ "stem": stem, "file": file, "bytes": text.len(), "ms": t0.elapsed().as_secs_f64() * 1e3 })
            }
            Err(e) => serde_json::json!({ "stem": stem, "error": e }),
        };
        println!("{row}");
    }
}
