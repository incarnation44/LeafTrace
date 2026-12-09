//! LeafTrace rule core, ported stage by stage from the Python reference
//! (`src/leaftrace/core`). No external crates: the same source builds natively and for
//! `wasm32-unknown-unknown`, and both builds must reproduce the Python outputs exactly.
//!
//! Stages: 1 int_area, 2 det_lab, 3 leaf_seg, 4 lesion_rule, 5 quantify, 6 qc, 7 record.
//! `unet_post` runs stages 2, 5, 6 and 7 on U-Net logits instead of the rule stages 3-4.

pub mod cvlite;
pub mod det_lab;
pub mod detmath;
pub mod int_area;
pub mod json;
pub mod leaf_seg;
pub mod lesion_rule;
pub mod npy;
pub mod profile;
pub mod qc;
pub mod quantify;
pub mod record;
pub mod selfcheck;
pub mod sha256;
pub mod unet_post;
#[cfg(target_arch = "wasm32")]
pub mod wasm_api;

use det_lab::LabTables;
use leaf_seg::{LeafMethod, LeafSeg};
use lesion_rule::Lesion;
use profile::RuleProfile;
use quantify::Quantify;
use record::{opt_f, opt_s, s, V};

/// Bundled reference tables (same files the Python core reads).
pub const LAB_TABLES_JSON: &str = include_str!("../../../profiles/lab_tables.json");
pub const TOMATO_V1_JSON: &str = include_str!("../../../profiles/tomato_v1.json");

pub fn default_tables() -> LabTables {
    LabTables::from_json_text(LAB_TABLES_JSON).expect("bundled lab_tables.json")
}

pub fn default_profile() -> RuleProfile {
    RuleProfile::from_json_text(TOMATO_V1_JSON).expect("bundled tomato_v1.json")
}

/// Every intermediate output, for stage-by-stage comparison.
pub struct Stages {
    pub src_w: usize,
    pub src_h: usize,
    pub work_w: usize,
    pub work_h: usize,
    pub work_rgb: Vec<u8>,
    pub lab: Vec<f64>,
    pub leaf: LeafSeg,
    pub lesion: Lesion,
    pub quant: Quantify,
    pub qc_flags: Vec<&'static str>,
    pub resize_ms: f64,
    pub analyze_ms: f64,
}

/// Wall clock in milliseconds (host `performance.now()` on wasm32).
pub fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        wasm_api::host_now_ms()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }
}

/// `analyze_rgb_array` stages 1..6 (record assembly is separate).
pub fn run_stages(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    p: &RuleProfile,
    t: &LabTables,
    method: LeafMethod,
) -> Stages {
    let (tw, th) = int_area::work_size(src_w, src_h, int_area::WORK_LONG_SIDE_PX);
    let t_r = now_ms();
    let work = if (tw, th) != (src_w, src_h) {
        int_area::resize_area_int(rgb, src_w, src_h, tw, th)
    } else {
        rgb.to_vec()
    };
    let resize_ms = now_ms() - t_r;
    let t0 = now_ms();
    let lab = det_lab::rgb_to_lab(&work, t);
    let leaf = leaf_seg::segment_leaf(&work, &lab, th, tw, method);
    let lesion = lesion_rule::detect_lesions(&lab, &leaf.mask, th, tw, p);
    let quant = quantify::quantify_masks(
        &leaf.mask,
        &lesion.mask_lo,
        &lesion.mask_mid,
        &lesion.mask_hi,
        th,
        tw,
    );
    let qc_flags = qc::compute_qc_flags(&work, &lab, th, tw, &leaf, &lesion, &quant, p);
    let analyze_ms = now_ms() - t0;
    Stages {
        src_w,
        src_h,
        work_w: tw,
        work_h: th,
        work_rgb: work,
        lab,
        leaf,
        lesion,
        quant,
        qc_flags,
        resize_ms,
        analyze_ms,
    }
}

/// Caller-supplied record fields (ids, time and source metadata are not computed here).
#[derive(Clone, Debug)]
pub struct RecordMeta {
    pub result_id: Option<String>,
    pub run_id: Option<String>,
    pub ts_utc: Option<String>,
    pub file_path: String,
    pub file_sha256: String,
    pub sample_id: String,
    pub leaf_id: String,
    pub condition: String,
    pub image_w: Option<usize>,
    pub image_h: Option<usize>,
    pub decode_ms: f64,
    pub engine: String,
}

impl Default for RecordMeta {
    fn default() -> Self {
        RecordMeta {
            result_id: None,
            run_id: None,
            ts_utc: None,
            file_path: "memory://image.png".into(),
            file_sha256: String::new(),
            sample_id: String::new(),
            leaf_id: String::new(),
            condition: "default".into(),
            image_w: None,
            image_h: None,
            decode_ms: 0.0,
            engine: "wasm_rule".into(),
        }
    }
}

/// The 32 columns in `COLS` order. `stable = true` gives the golden-dump form
/// (volatile columns null, `extra_json` as an object without `decode_resize_ms`).
pub fn build_record(st: &Stages, p: &RuleProfile, m: &RecordMeta, stable: bool) -> V {
    let q = &st.quant;
    let file_sha = if m.file_sha256.is_empty() {
        sha256::sha256_hex(&st.work_rgb)
    } else {
        m.file_sha256.clone()
    };
    let mut extra: Vec<(String, V)> = Vec::new();
    if !stable {
        extra.push((
            "decode_resize_ms".into(),
            V::F(npy::round_ndigits(m.decode_ms + st.resize_ms, 3)),
        ));
    }
    extra.push(("border_fallback".into(), V::Bool(st.leaf.fallback_used)));
    extra.push((
        "otsu_eta".into(),
        V::F(npy::round_ndigits(st.lesion.otsu_eta, 4)),
    ));
    extra.push((
        "specular_ratio".into(),
        V::F(npy::round_ndigits(st.lesion.specular_ratio, 4)),
    ));
    extra.push(("profile_version".into(), s(&p.version)));
    let extra_v = V::Obj(extra);
    let vol = |x: &Option<String>| {
        if stable {
            V::Null
        } else {
            x.as_deref().map(s).unwrap_or(V::S(String::new()))
        }
    };
    let row: Vec<(&str, V)> = vec![
        ("schema_version", V::Int(record::SCHEMA_VERSION)),
        ("result_id", vol(&m.result_id)),
        ("run_id", vol(&m.run_id)),
        ("ts_utc", vol(&m.ts_utc)),
        (
            "file_path",
            V::S(record::sanitize_display_path(&m.file_path)),
        ),
        ("file_sha256", V::S(file_sha)),
        ("sample_id", s(&m.sample_id)),
        ("leaf_id", s(&m.leaf_id)),
        ("condition", s(&m.condition)),
        ("leaf_method", s(st.leaf.method_used.name())),
        (
            "lesion_method",
            V::S(format!("{}_q{}", p.lesion_mode, p.q_index)),
        ),
        ("params_hash", s(&p.params_hash)),
        ("image_w", V::Int(m.image_w.unwrap_or(st.src_w) as i64)),
        ("work_w", V::Int(st.work_w as i64)),
        ("status", s(q.status)),
        ("error_code", s("")),
        ("leaf_px", V::Int(q.leaf_px as i64)),
        ("lesion_px", V::Int(q.lesion_px as i64)),
        ("ratio_pct", opt_f(q.ratio_pct)),
        ("ratio_lo", opt_f(q.ratio_lo)),
        ("ratio_hi", opt_f(q.ratio_hi)),
        ("lesion_count", V::Int(q.lesion_count as i64)),
        ("grade", opt_s(q.grade)),
        ("qc_flags", V::S(st.qc_flags.join(","))),
        (
            "analyze_ms",
            if stable {
                V::Null
            } else {
                V::F(npy::round_ndigits(st.analyze_ms, 3))
            },
        ),
        ("px_per_cm", V::Null),
        ("disclaimer_code", s(record::DISCLAIMER_CODE)),
        (
            "extra_json",
            if stable {
                extra_v
            } else {
                V::S(record::dumps_compact(&extra_v))
            },
        ),
        ("image_h", V::Int(m.image_h.unwrap_or(st.src_h) as i64)),
        ("work_h", V::Int(st.work_h as i64)),
        ("engine", s(&m.engine)),
        ("model_sha", V::Null),
    ];
    debug_assert!(row.iter().map(|r| r.0).eq(record::COLS.iter().copied()));
    V::Obj(row.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// `05_quantify.json` object.
pub fn quantify_json(q: &Quantify) -> V {
    V::Obj(vec![
        ("status".into(), s(q.status)),
        ("leaf_px".into(), V::Int(q.leaf_px as i64)),
        ("lesion_px".into(), V::Int(q.lesion_px as i64)),
        ("ratio_pct".into(), opt_f(q.ratio_pct)),
        ("ratio_lo".into(), opt_f(q.ratio_lo)),
        ("ratio_hi".into(), opt_f(q.ratio_hi)),
        ("lesion_count".into(), V::Int(q.lesion_count as i64)),
        ("grade".into(), opt_s(q.grade)),
        ("grade_ambig".into(), V::Bool(q.grade_ambig)),
    ])
}

/// `06_qc_flags.json` array.
pub fn qc_json(flags: &[&str]) -> V {
    V::Arr(flags.iter().map(|f| s(f)).collect())
}
