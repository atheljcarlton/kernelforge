//! Offline, read-only reporting for KernelForge CUDA experiments.
//! Supports standard benchmark runs, optimization search traces, and holdout evaluations.
use serde_json::Value;
use std::{env, fs, path::PathBuf, process};

fn format_ci(ci: &Value) -> Option<String> {
    let pt = ci.get("point")?.as_f64()?;
    let lo = ci.get("ci95_low")?.as_f64()?;
    let hi = ci.get("ci95_high")?.as_f64()?;
    if pt.is_finite() && lo.is_finite() && hi.is_finite() {
        Some(format!("{pt:.3}x [{lo:.3}x, {hi:.3}x]"))
    } else {
        None
    }
}

fn summarize_benchmark(data: &Value) -> Result<String, String> {
    let runs = data["measurements"].as_array().ok_or("No measurements array")?;
    if runs.is_empty() {
        return Err("No experiments in file".into());
    }
    let mut log_speedups = Vec::new();
    let mut lines = Vec::new();
    lines.push(format!(
        "KernelForge Benchmark Report | run {}",
        data["id"].as_str().unwrap_or("unknown")
    ));
    if let Some(gpu) = runs[0]["gpu"].as_str() {
        lines.push(format!(
            "GPU: {gpu} (CC {}) | dist: {}",
            runs[0]["compute_capability"].as_str().unwrap_or("?"),
            data["dist"].as_str().unwrap_or("deterministic")
        ));
    }
    lines.push(format!(
        "{:<8} {:>12} {:>12} {:>12} {:>10}",
        "N", "naive ms", "tiled ms", "cuBLAS ms", "speedup"
    ));
    for run in runs {
        let items = run["results"].as_array().ok_or("Missing kernel results")?;
        let get = |name: &str| -> Result<f64, String> {
            let kernel = items
                .iter()
                .find(|v| v["kernel"].as_str() == Some(name))
                .ok_or_else(|| format!("Missing {name} kernel"))?;
            if kernel["correct"] != true {
                return Err(format!("{name} failed correctness check"));
            }
            let ms = kernel["ms"].as_f64().ok_or("Missing elapsed time")?;
            if !ms.is_finite() || ms <= 0.0 {
                return Err("Invalid timing".into());
            }
            Ok(ms)
        };
        let naive = get("naive")?;
        let tiled = get("tiled")?;
        let blas = get("cublas")?;
        let speedup = naive / tiled;
        log_speedups.push(speedup.ln());
        lines.push(format!(
            "{:<8} {:>12.4} {:>12.4} {:>12.4} {:>9.2}x",
            run["size"].as_u64().ok_or("Missing matrix dimension")?,
            naive,
            tiled,
            blas,
            speedup
        ));
    }
    let geo = (log_speedups.iter().sum::<f64>() / log_speedups.len() as f64).exp();
    lines.push(format!("Geometric mean tiled/naive speedup: {geo:.3}x"));
    lines.push("Note: point estimates only unless paired interleaved CIs are present.".into());
    Ok(lines.join("\n"))
}

fn summarize_optimization(data: &Value) -> Result<String, String> {
    let trials = data["trials"].as_array().ok_or("Missing trials array")?;
    let mut lines = Vec::new();
    lines.push(format!(
        "KernelForge Optimization Report | run {} | N={} | family={} | policy={}",
        data["id"].as_str().unwrap_or("unknown"),
        data["size"].as_u64().unwrap_or(0),
        data["family"].as_str().unwrap_or("shared"),
        data["policy"].as_str().unwrap_or("surrogate")
    ));
    lines.push(format!(
        "GPU: {} (CC {}) | valid: {}/{} | dist: {}",
        data["gpu"].as_str().unwrap_or("unknown"),
        data["compute_capability"].as_str().unwrap_or("?"),
        data["valid_count"].as_u64().unwrap_or(0),
        trials.len(),
        data["dist"].as_str().unwrap_or("deterministic")
    ));
    if let Some(winner) = data.get("winner").filter(|w| !w.is_null()) {
        let key = winner["candidate"]["key"].as_str().unwrap_or("?");
        let med = winner["median_ms"].as_f64().unwrap_or(0.0);
        let gf = winner["gflops"].as_f64().unwrap_or(0.0);
        lines.push(format!("Winner: {key} | median={med:.5} ms ({gf:.1} GF/s)"));
        if let Some(ci) = format_ci(&winner["speedup_vs_tiled_ci95"]) {
            lines.push(format!("Speedup vs fixed tiled (95% bootstrap CI): {ci}"));
        } else if let Some(sp) = data["speedup_vs_tiled"].as_f64() {
            lines.push(format!("Speedup vs fixed tiled: {sp:.3}x"));
        }
        if let Some(ci) = format_ci(&winner["speedup_vs_cublas_ci95"]) {
            lines.push(format!("Speedup vs cuBLAS (95% bootstrap CI):      {ci}"));
        } else if let Some(sp) = data["speedup_vs_cublas"].as_f64() {
            lines.push(format!("Speedup vs cuBLAS: {sp:.3}x"));
        }
    } else {
        lines.push("Winner: NONE (no candidate passed numerical validation)".into());
    }
    if let Some(finalists) = data["finalists"].as_array() {
        lines.push(format!(
            "{:<22} {:>10} {:>10} {:>6} {:>7}",
            "Finalist", "med ms", "GF/s", "regs", "occ%"
        ));
        for f in finalists {
            let key = f["candidate"]["key"].as_str().unwrap_or("?");
            let med = f["median_ms"].as_f64().unwrap_or(0.0);
            let gf = f["gflops"].as_f64().unwrap_or(0.0);
            let regs = f["num_regs"]
                .as_u64()
                .map(|r| r.to_string())
                .unwrap_or_else(|| "-".into());
            let occ = f["theoretical_occupancy"]
                .as_f64()
                .map(|o| format!("{:.0}%", o * 100.0))
                .unwrap_or_else(|| "-".into());
            lines.push(format!("{key:<22} {med:>10.5} {gf:>10.1} {regs:>6} {occ:>7}"));
        }
    }
    Ok(lines.join("\n"))
}

fn summarize_evaluation(data: &Value) -> Result<String, String> {
    let evals = data["evaluations"].as_array().ok_or("Missing evaluations array")?;
    if evals.is_empty() {
        return Err("No evaluations in file".into());
    }
    let mut lines = Vec::new();
    let cand = data["frozen_candidate"]["key"].as_str().unwrap_or("unknown");
    lines.push(format!(
        "KernelForge Holdout Evaluation | search {} | frozen={cand} | dist={}",
        data["search_id"].as_str().unwrap_or("unknown"),
        data["dist"].as_str().unwrap_or("deterministic")
    ));
    lines.push(format!(
        "{:<6} {:>10} {:>10} {:>24} {:>24}",
        "N", "med ms", "GF/s", "vs tiled (95% CI)", "vs cuBLAS (95% CI)"
    ));
    let mut log_tiled = Vec::new();
    let mut log_blas = Vec::new();
    for item in evals {
        let n = item["size"].as_u64().ok_or("Missing size")?;
        let med = item["median_ms"].as_f64().ok_or("Missing median_ms")?;
        if !med.is_finite() || med <= 0.0 {
            return Err("Invalid median_ms".into());
        }
        let gf = item["gflops"]
            .as_f64()
            .unwrap_or_else(|| 2.0 * (n as f64).powi(3) / (med * 1e6));
        let sp_t = item["speedup_vs_tiled"].as_f64().ok_or("Missing speedup_vs_tiled")?;
        let sp_b = item["speedup_vs_cublas"].as_f64().ok_or("Missing speedup_vs_cublas")?;
        log_tiled.push(sp_t.ln());
        log_blas.push(sp_b.ln());
        let s_t = format_ci(&item["speedup_vs_tiled_ci95"]).unwrap_or_else(|| format!("{sp_t:.3}x"));
        let s_b = format_ci(&item["speedup_vs_cublas_ci95"]).unwrap_or_else(|| format!("{sp_b:.3}x"));
        lines.push(format!("{n:<6} {med:>10.4} {gf:>10.1} {s_t:>24} {s_b:>24}"));
    }
    let geo_t = (log_tiled.iter().sum::<f64>() / log_tiled.len() as f64).exp();
    let geo_b = (log_blas.iter().sum::<f64>() / log_blas.len() as f64).exp();
    lines.push(format!(
        "Geometric mean across {} sizes: vs tiled = {geo_t:.3}x | vs cuBLAS = {geo_b:.3}x",
        evals.len()
    ));
    Ok(lines.join("\n"))
}

fn summarize(s: &str) -> Result<String, String> {
    let data: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
    if data.get("measurements").and_then(|v| v.as_array()).is_some() {
        return summarize_benchmark(&data);
    }
    if data.get("type").and_then(|v| v.as_str()) == Some("optimization") {
        return summarize_optimization(&data);
    }
    if data.get("evaluations").and_then(|v| v.as_array()).is_some() {
        return summarize_evaluation(&data);
    }
    Err("Unrecognized KernelForge artifact schema".into())
}

fn main() {
    let mut args = env::args();
    let bin = args.next().unwrap_or_default();
    let path = match (args.next(), args.next()) {
        (Some(path), None) => PathBuf::from(path),
        _ => {
            eprintln!("Usage: {bin} results/<artifact>.json");
            process::exit(2);
        }
    };
    let result = fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|s| summarize(&s));
    match result {
        Ok(report) => println!("{report}"),
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speedup_works() {
        let json = r#"{"id":"test","measurements":[{"size":128,"results":[{"kernel":"naive","ms":4.0,"correct":true},{"kernel":"tiled","ms":2.0,"correct":true},{"kernel":"cublas","ms":1.0,"correct":true}]}]}"#;
        assert!(summarize(json).unwrap().contains("2.000x"));
    }

    #[test]
    fn optimization_summary_works() {
        let json = r#"{"type":"optimization","id":"opt1","size":1024,"family":"regtile","policy":"surrogate","gpu":"RTX","compute_capability":"12.0","valid_count":2,"trials":[{},{}],"winner":{"candidate":{"key":"rt-128x128-k16-v1-d1"},"median_ms":0.7,"gflops":3067.8,"speedup_vs_tiled_ci95":{"point":5.2,"ci95_low":5.0,"ci95_high":5.4},"speedup_vs_cublas_ci95":{"point":0.72,"ci95_low":0.69,"ci95_high":0.75}},"finalists":[{"candidate":{"key":"rt-128x128-k16-v1-d1"},"median_ms":0.7,"gflops":3067.8,"num_regs":130,"theoretical_occupancy":0.167}]}"#;
        let out = summarize(json).unwrap();
        assert!(out.contains("rt-128x128-k16-v1-d1"));
        assert!(out.contains("5.200x"));
    }

    #[test]
    fn evaluation_summary_works() {
        let json = r#"{"search_id":"opt1","frozen_candidate":{"key":"rt-128x128-k16-v1-d1"},"evaluations":[{"size":1024,"median_ms":0.7,"gflops":3067.8,"speedup_vs_tiled":5.0,"speedup_vs_cublas":0.7}]}"#;
        let out = summarize(json).unwrap();
        assert!(out.contains("vs tiled = 5.000x"));
    }

    #[test]
    fn reject_invalid_measurements() {
        assert!(summarize("{}").is_err());
    }
}
