//! Usage: bench_core <bench_dir> [warmup] [repeats]
//! Reads <bench_dir>/inputs.tsv and <name>.u8 written by tools/phase5/bench_core.py.
use lt_core::leaf_seg::LeafMethod;
use lt_core::{default_profile, default_tables, int_area, now_ms, run_stages};

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    lt_core::npy::percentile(v, q)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let warm: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(3);
    let reps: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(20);
    let p = default_profile();
    let t = default_tables();
    let tsv = std::fs::read_to_string(dir.join("inputs.tsv")).unwrap();
    let mut rows = Vec::new();
    for line in tsv.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let (name, h, w) = (
            f[0],
            f[1].parse::<usize>().unwrap(),
            f[2].parse::<usize>().unwrap(),
        );
        let rgb = std::fs::read(dir.join(format!("{name}.u8"))).unwrap();
        let (tw, th) = int_area::work_size(w, h, int_area::WORK_LONG_SIDE_PX);
        if (tw, th) != (w, h) {
            let mut ts = Vec::new();
            let mut out = Vec::new();
            for i in 0..warm + reps {
                let t0 = now_ms();
                out = int_area::resize_area_int(&rgb, w, h, tw, th);
                let dt = now_ms() - t0;
                if i >= warm {
                    ts.push(dt);
                }
            }
            let mean = ts.iter().sum::<f64>() / ts.len() as f64;
            rows.push(format!(
                "{{\"input\":\"{name}\",\"op\":\"int_area\",\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"mean_ms\":{:.3},\"n\":{},\"out_sha256\":\"{}\"}}",
                pct(&mut ts.clone(), 50.0), pct(&mut ts, 95.0), mean, reps, lt_core::sha256::sha256_hex(&out)
            ));
        }
        let mut ts = Vec::new();
        let mut last = None;
        for i in 0..warm + reps {
            let st = run_stages(&rgb, w, h, &p, &t, LeafMethod::BorderMad16);
            if i >= warm {
                ts.push(st.analyze_ms);
            }
            last = Some(st);
        }
        let st = last.unwrap();
        let mean = ts.iter().sum::<f64>() / ts.len() as f64;
        rows.push(format!(
            "{{\"input\":\"{name}\",\"op\":\"analyze\",\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"mean_ms\":{:.3},\"n\":{},\"leaf_px\":{},\"lesion_px\":{},\"ratio_pct\":{},\"qc_flags\":\"{}\"}}",
            pct(&mut ts.clone(), 50.0), pct(&mut ts, 95.0), mean, reps, st.quant.leaf_px, st.quant.lesion_px, st.quant.ratio_pct.map(|r| r.to_string()).unwrap_or_else(|| "null".into()), st.qc_flags.join(",")
        ));
    }
    println!(
        "{{\"engine\":\"rust_native\",\"arch\":\"{}\",\"rows\":[\n{}\n]}}",
        std::env::consts::ARCH,
        rows.join(",\n")
    );
}
