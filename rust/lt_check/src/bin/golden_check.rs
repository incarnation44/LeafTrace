//! Compare the Rust core with a Python golden dump, stage by stage.
//!
//! Usage: golden_check <golden_dir> [--split dev|holdout|all] [--json <out.json>]
//! Golden layout: see tools/phase5/dump_golden.py. Exit code 0 only if every compared
//! stage of every selected case matches exactly.

use lt_core::leaf_seg::LeafMethod;
use lt_core::record::dumps_pretty_sorted;
use lt_core::{
    build_record, default_profile, default_tables, qc_json, quantify_json, run_stages, RecordMeta,
};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn read(p: &Path) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

fn mask_diff(a: &[u8], b: &[u8], w: usize) -> (usize, Option<(usize, usize)>) {
    if a.len() != b.len() {
        return (usize::MAX, None);
    }
    let mut n = 0;
    let mut first = None;
    for i in 0..a.len() {
        if (a[i] != 0) != (b[i] != 0) {
            n += 1;
            if first.is_none() {
                first = Some((i / w, i % w));
            }
        }
    }
    (n, first)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(
        args.get(1)
            .expect("usage: golden_check <golden_dir> [--split dev|holdout|all] [--json out]"),
    );
    let mut split = "all".to_string();
    let mut json_out: Option<PathBuf> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--split" => {
                split = args[i + 1].clone();
                i += 2;
            }
            "--json" => {
                json_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => panic!("unknown arg {other}"),
        }
    }
    let p = default_profile();
    let t = default_tables();
    let tsv = String::from_utf8(read(&dir.join("cases.tsv"))).unwrap();
    let stages = [
        "1_int_area",
        "2_det_lab",
        "3_leaf_seg",
        "4_lesion",
        "5_quantify",
        "6_qc",
        "7_record",
    ];
    let mut total_fail = 0usize;
    let mut n_cases = 0usize;
    let mut rows_json = String::new();
    println!("case\t{}\tdetail", stages.join("\t"));
    for (idx, line) in tsv.lines().skip(1).enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            continue;
        }
        let holdout = idx % 5 == 4;
        if (split == "dev" && holdout) || (split == "holdout" && !holdout) {
            continue;
        }
        n_cases += 1;
        let cid = f[0];
        let (src_h, src_w): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        let cdir = dir.join(cid);
        let rgb = read(&cdir.join("00_input_rgb.u8"));
        let method = f
            .get(5)
            .map(|m| LeafMethod::from_name(m).expect("leaf_method"))
            .unwrap_or(LeafMethod::BorderMad16);
        let prof = match f.get(6).copied().unwrap_or("tomato_v1") {
            "tomato_v1" => p.clone(),
            "maha" => {
                let mut q = p.clone();
                q.lesion_mode = "mahalanobis".into();
                q
            }
            other => panic!("unknown profile variant {other}"),
        };
        let st = run_stages(&rgb, src_w, src_h, &prof, &t, method);
        let w = st.work_w;
        let mut ok = [true; 7];
        let mut detail = String::new();

        ok[0] = st.work_rgb == read(&cdir.join("01_int_area_rgb.u8"));
        let lab_g = read(&cdir.join("02_lab.f64le"));
        let lab_r: Vec<u8> = st.lab.iter().flat_map(|x| x.to_le_bytes()).collect();
        if lab_g != lab_r {
            ok[1] = false;
            let nbad = lab_g
                .chunks(8)
                .zip(lab_r.chunks(8))
                .filter(|(a, b)| a != b)
                .count();
            let _ = write!(detail, "lab_bits_diff={nbad};");
        }
        let (d, first) = mask_diff(&st.leaf.mask, &read(&cdir.join("03_leaf_mask.u8")), w);
        if d != 0 {
            ok[2] = false;
            let _ = write!(detail, "leaf_px_diff={d} first={first:?};");
        }
        // case.json scalars, compared as exact float bits through their hex form
        let cj = String::from_utf8(read(&cdir.join("case.json"))).unwrap();
        let cjv = lt_core::json::Json::parse(&cj).unwrap();
        let leaf_meta = cjv.get("leaf").unwrap();
        let multi = leaf_meta
            .get("multi_leaf_count")
            .and_then(|v| v.as_f64())
            .unwrap() as usize;
        let fb = matches!(
            leaf_meta.get("fallback_used"),
            Some(lt_core::json::Json::Bool(true))
        );
        if multi != st.leaf.multi_leaf_count || fb != st.leaf.fallback_used {
            ok[2] = false;
            let _ = write!(
                detail,
                "leaf_meta multi {}/{} fallback {}/{};",
                multi, st.leaf.multi_leaf_count, fb, st.leaf.fallback_used
            );
        }
        for (k, tier) in ["lo", "mid", "hi"].iter().enumerate() {
            let m = match k {
                0 => &st.lesion.mask_lo,
                1 => &st.lesion.mask_mid,
                _ => &st.lesion.mask_hi,
            };
            let (d, first) = mask_diff(m, &read(&cdir.join(format!("04_mask_{tier}.u8"))), w);
            if d != 0 {
                ok[3] = false;
                let _ = write!(detail, "{tier}_px_diff={d} first={first:?};");
            }
        }
        let les = cjv.get("lesion").unwrap();
        let hexv = |k: &str| {
            lt_core::json::parse_hex_f64(les.get(k).and_then(|v| v.as_str()).unwrap()).unwrap()
        };
        let (eta_g, sr_g) = (hexv("otsu_eta_hex"), hexv("specular_ratio_hex"));
        let gz = matches!(
            les.get("gate_zeroed"),
            Some(lt_core::json::Json::Bool(true))
        );
        if eta_g.to_bits() != st.lesion.otsu_eta.to_bits()
            || sr_g.to_bits() != st.lesion.specular_ratio.to_bits()
            || gz != st.lesion.gate_zeroed
        {
            ok[3] = false;
            let _ = write!(
                detail,
                "lesion_scalars eta {:e}/{:e} spec {:e}/{:e} gate {}/{};",
                eta_g,
                st.lesion.otsu_eta,
                sr_g,
                st.lesion.specular_ratio,
                gz,
                st.lesion.gate_zeroed
            );
        }
        ok[4] = dumps_pretty_sorted(&quantify_json(&st.quant)).as_bytes()
            == read(&cdir.join("05_quantify.json"));
        ok[5] = dumps_pretty_sorted(&qc_json(&st.qc_flags)).as_bytes()
            == read(&cdir.join("06_qc_flags.json"));
        let meta = RecordMeta {
            file_path: format!("synth://{cid}.png"),
            sample_id: cid.to_string(),
            run_id: Some("golden".into()),
            engine: "python_rule".into(),
            ..Default::default()
        };
        let rec = dumps_pretty_sorted(&build_record(&st, &prof, &meta, true));
        let rec_g = read(&cdir.join("07_record.json"));
        if rec.as_bytes() != rec_g {
            ok[6] = false;
            let g = String::from_utf8_lossy(&rec_g);
            for (a, b) in rec.lines().zip(g.lines()) {
                if a != b {
                    let _ = write!(
                        detail,
                        "record rust `{}` vs python `{}`;",
                        a.trim(),
                        b.trim()
                    );
                    break;
                }
            }
        }
        if !ok[4] {
            detail.push_str("quantify_json_diff;");
        }
        if !ok[5] {
            let _ = write!(detail, "qc rust={:?};", st.qc_flags);
        }
        let fails = ok.iter().filter(|b| !**b).count();
        total_fail += fails;
        let cells: Vec<&str> = ok
            .iter()
            .map(|b| if *b { "PASS" } else { "FAIL" })
            .collect();
        println!("{cid}\t{}\t{}", cells.join("\t"), detail);
        let _ = write!(
            rows_json,
            "{}{{\"case_id\":\"{}\",\"holdout\":{},\"stages\":[{}],\"detail\":{:?}}}",
            if rows_json.is_empty() { "" } else { ",\n" },
            cid,
            holdout,
            ok.iter()
                .map(|b| if *b { "\"PASS\"" } else { "\"FAIL\"" })
                .collect::<Vec<_>>()
                .join(","),
            detail
        );
    }
    let summary = format!(
        "{{\"golden_dir\":{:?},\"split\":\"{}\",\"n_cases\":{},\"n_stage_checks\":{},\"n_fail\":{},\"target\":\"{}\",\"cases\":[\n{}\n]}}\n",
        dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        split,
        n_cases,
        n_cases * 7,
        total_fail,
        std::env::consts::ARCH,
        rows_json
    );
    if let Some(o) = json_out {
        std::fs::write(&o, &summary).unwrap();
    }
    println!(
        "SUMMARY split={split} cases={n_cases} stage_checks={} fail={total_fail}",
        n_cases * 7
    );
    std::process::exit(if total_fail == 0 { 0 } else { 1 });
}
