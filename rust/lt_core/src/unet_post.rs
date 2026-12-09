//! U-Net post-processing: everything `leaftrace.unet.ort_runner` does after the ONNX forward
//! pass (`softmax_logits` -> `decode_unet_masks` -> Lab -> `quantify_masks` ->
//! `compute_qc_flags`) plus the 32-column record (`engine = wasm_unet`).
//!
//! Float32 steps follow `web/src/pipeline.js` operation by operation (cv2 INTER_LINEAR float
//! taps, letterbox crop from `docs/DECISIONS/SPEC-unet-preprocess.md`). cv2 and this code can
//! differ by a few ulp in the upsampled probabilities, so a handful of boundary pixels may
//! flip; `tests/test_web_parity.py` fixes the allowed range.

use crate::cvlite::connected_components;
use crate::det_lab::{rgb_to_lab, LabTables};
use crate::leaf_seg::{hypot, LeafMethod, LeafSeg};
use crate::lesion_rule::Lesion;
use crate::npy::round_ndigits;
use crate::profile::RuleProfile;
use crate::qc::compute_qc_flags;
use crate::quantify::{quantify_masks, Quantify};
use crate::record::{self, dumps_compact, opt_f, opt_s, s, V};

pub const NUM_CLASSES: usize = 3;
pub const LESION_LO_THR: f32 = 0.65;
pub const LESION_HI_THR: f32 = 0.35;
pub const MULTI_LEAF_MIN_RATIO: f64 = 0.05;
pub const SPECULAR_L_MIN: f64 = 90.0;
pub const SPECULAR_CHROMA_MAX: f64 = 10.0;
pub const UNET_METHOD: &str = "unet_3class";

/// Channel softmax of (C, H, W) float32 logits (`ort_runner.softmax_logits`).
pub fn softmax(logits: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0f32; NUM_CLASSES * hw];
    let mut e = [0f32; NUM_CLASSES];
    for i in 0..hw {
        let mut m = logits[i];
        for c in 1..NUM_CLASSES {
            m = m.max(logits[c * hw + i]);
        }
        let mut sum = 0f32;
        for c in 0..NUM_CLASSES {
            e[c] = ((logits[c * hw + i] - m) as f64).exp() as f32;
            sum = if c == 0 { e[c] } else { sum + e[c] };
        }
        for c in 0..NUM_CLASSES {
            out[c * hw + i] = e[c] / sum;
        }
    }
    out
}

/// Padded canvas and placement (`core.letterbox.letterbox_box`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LetterboxBox {
    pub pad_h: usize,
    pub pad_w: usize,
    pub top: usize,
    pub left: usize,
}

pub fn letterbox_box(height: usize, width: usize, out_h: usize, out_w: usize) -> LetterboxBox {
    let (pad_h, pad_w) = if width * out_h > height * out_w {
        ((width * out_h).div_ceil(out_w), width)
    } else {
        (height, (height * out_w).div_ceil(out_h))
    };
    LetterboxBox {
        pad_h,
        pad_w,
        top: (pad_h - height) / 2,
        left: (pad_w - width) / 2,
    }
}

/// cv2 INTER_LINEAR sample index and weight per destination pixel (edges clamped).
fn linear_taps(src_len: usize, dst_len: usize) -> (Vec<usize>, Vec<f32>) {
    let scale = 1.0 / (dst_len as f64 / src_len as f64);
    let mut idx = vec![0usize; dst_len];
    let mut frac = vec![0f32; dst_len];
    for d in 0..dst_len {
        let mut fx = ((d as f64 + 0.5) * scale - 0.5) as f32;
        let sx = fx.floor();
        fx -= sx;
        let mut sx = sx as i64;
        if sx < 0 {
            fx = 0.0;
            sx = 0;
        }
        if sx >= src_len as i64 - 1 {
            fx = 0.0;
            sx = src_len as i64 - 1;
        }
        idx[d] = sx as usize;
        frac[d] = fx;
    }
    (idx, frac)
}

/// One float32 channel resized to a `width x height` canvas, returning only the crop
/// (`top`, `left`, `crop_h`, `crop_w`).
#[allow(clippy::too_many_arguments)] // canvas size and crop box are separate on purpose
pub fn resize_bilinear_f32_crop(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    width: usize,
    height: usize,
    top: usize,
    left: usize,
    crop_h: usize,
    crop_w: usize,
) -> Vec<f32> {
    let (cx_idx, cx_frac) = linear_taps(src_w, width);
    let (cy_idx, cy_frac) = linear_taps(src_h, height);
    let tx_idx = &cx_idx[left..left + crop_w];
    let tx_frac = &cx_frac[left..left + crop_w];
    let a0: Vec<f32> = tx_frac.iter().map(|f| 1.0 - f).collect();
    let hrow = |y: usize| -> Vec<f32> {
        let off = y * src_w;
        (0..crop_w)
            .map(|x| {
                let s0 = tx_idx[x];
                let s1 = (s0 + 1).min(src_w - 1);
                src[off + s0] * a0[x] + src[off + s1] * tx_frac[x]
            })
            .collect()
    };
    let mut out = vec![0f32; crop_w * crop_h];
    let mut cache: Option<(usize, Vec<f32>, usize, Vec<f32>)> = None;
    for y in 0..crop_h {
        let s0 = cy_idx[top + y];
        let s1 = (s0 + 1).min(src_h - 1);
        let b1 = cy_frac[top + y];
        let b0 = 1.0 - b1;
        let (r0, r1) = match cache.take() {
            Some((k0, v0, k1, v1)) if k0 == s0 && k1 == s1 => (v0, v1),
            Some((_, _, k1, v1)) if k1 == s0 => (v1, hrow(s1)),
            _ => (hrow(s0), hrow(s1)),
        };
        let row = &mut out[y * crop_w..(y + 1) * crop_w];
        for x in 0..crop_w {
            row[x] = b0 * r0[x] + b1 * r1[x];
        }
        cache = Some((s0, r0, s1, r1));
    }
    out
}

/// Nested masks and per-pixel maps on the work image (`ort_runner.decode_unet_masks`).
pub struct UnetMasks {
    pub leaf: Vec<u8>,
    pub lo: Vec<u8>,
    pub mid: Vec<u8>,
    pub hi: Vec<u8>,
    /// max class probability, clipped to [0, 1]
    pub confidence: Vec<f32>,
    /// lesion class probability, clipped to [0, 1]
    pub lesion_prob: Vec<f32>,
}

pub fn decode_masks(
    probs: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> UnetMasks {
    let in_hw = in_h * in_w;
    let n = out_h * out_w;
    let same = in_h == out_h && in_w == out_w;
    let ch: Vec<Vec<f32>> = (0..NUM_CLASSES)
        .map(|c| {
            let plane = &probs[c * in_hw..(c + 1) * in_hw];
            if same {
                plane.to_vec()
            } else {
                let b = letterbox_box(out_h, out_w, in_h, in_w);
                resize_bilinear_f32_crop(
                    plane, in_w, in_h, b.pad_w, b.pad_h, b.top, b.left, out_h, out_w,
                )
            }
        })
        .collect();
    let mut m = UnetMasks {
        leaf: vec![0; n],
        lo: vec![0; n],
        mid: vec![0; n],
        hi: vec![0; n],
        confidence: vec![0.0; n],
        lesion_prob: vec![0.0; n],
    };
    let (c0, c1, c2) = (&ch[0], &ch[1], &ch[2]);
    for i in 0..n {
        let (p0, p1, p2) = (c0[i], c1[i], c2[i]);
        let mut pred = 0;
        let mut best = p0;
        if p1 > best {
            pred = 1;
            best = p1;
        }
        if p2 > best {
            pred = 2;
            best = p2;
        }
        let is_leaf = pred != 0;
        m.leaf[i] = is_leaf as u8;
        m.mid[i] = (pred == 2) as u8;
        m.lo[i] = (pred == 2 && p2 >= LESION_LO_THR) as u8;
        m.hi[i] = (is_leaf && (pred == 2 || p2 >= LESION_HI_THR)) as u8;
        m.confidence[i] = best.clamp(0.0, 1.0);
        m.lesion_prob[i] = p2.clamp(0.0, 1.0);
    }
    m
}

/// 8-connected leaf components covering at least 5% of the leaf area.
pub fn multi_leaf_count(leaf: &[u8], h: usize, w: usize) -> usize {
    let leaf_px = leaf.iter().filter(|&&v| v != 0).count();
    if leaf_px == 0 {
        return 0;
    }
    let cc = connected_components(leaf, h, w);
    cc.areas
        .iter()
        .filter(|&&a| a as f64 >= MULTI_LEAF_MIN_RATIO * leaf_px as f64)
        .count()
}

/// Leaf fraction that is bright and near neutral.
pub fn specular_ratio(lab: &[f64], leaf: &[u8]) -> f64 {
    let leaf_px = leaf.iter().filter(|&&v| v != 0).count();
    if leaf_px == 0 {
        return 0.0;
    }
    let spec = (0..leaf.len())
        .filter(|&i| {
            leaf[i] != 0
                && lab[3 * i] > SPECULAR_L_MIN
                && hypot(lab[3 * i + 1], lab[3 * i + 2]) < SPECULAR_CHROMA_MAX
        })
        .count();
    spec as f64 / leaf_px as f64
}

pub struct UnetStages {
    pub in_h: usize,
    pub in_w: usize,
    pub work_w: usize,
    pub work_h: usize,
    pub masks: UnetMasks,
    pub quant: Quantify,
    pub qc_flags: Vec<&'static str>,
    pub specular_ratio: f64,
    pub multi_leaf_count: usize,
    pub mean_confidence: f64,
    pub post_ms: f64,
}

#[allow(clippy::too_many_arguments)] // mirrors the wasm export
pub fn run_unet_post(
    logits: &[f32],
    in_h: usize,
    in_w: usize,
    work_rgb: &[u8],
    w: usize,
    h: usize,
    p: &RuleProfile,
    t: &LabTables,
) -> Result<UnetStages, String> {
    if in_h == 0 || in_w == 0 || logits.len() != NUM_CLASSES * in_h * in_w {
        return Err("logits length does not match 3*in_h*in_w".into());
    }
    if w == 0 || h == 0 || work_rgb.len() != w * h * 3 {
        return Err("rgb length does not match width*height*3".into());
    }
    let t0 = crate::now_ms();
    let probs = softmax(logits, in_h, in_w);
    let masks = decode_masks(&probs, in_h, in_w, h, w);
    let lab = rgb_to_lab(work_rgb, t);
    let multi = multi_leaf_count(&masks.leaf, h, w);
    let spec = specular_ratio(&lab, &masks.leaf);
    let quant = quantify_masks(&masks.leaf, &masks.lo, &masks.mid, &masks.hi, h, w);
    // compute_qc_flags reads only the masks, multi_leaf_count and specular_ratio from these;
    // method_used is a placeholder (the record carries "unet_3class").
    let seg = LeafSeg {
        mask: masks.leaf,
        method_used: LeafMethod::BorderMad16,
        multi_leaf_count: multi,
        fallback_used: false,
    };
    let les = Lesion {
        mask_lo: masks.lo,
        mask_mid: masks.mid,
        mask_hi: masks.hi,
        specular_ratio: spec,
        otsu_eta: 0.0,
        gate_zeroed: false,
    };
    let qc_flags = compute_qc_flags(work_rgb, &lab, h, w, &seg, &les, &quant, p);
    let masks = UnetMasks {
        leaf: seg.mask,
        lo: les.mask_lo,
        mid: les.mask_mid,
        hi: les.mask_hi,
        confidence: masks.confidence,
        lesion_prob: masks.lesion_prob,
    };
    let (mut sum_leaf, mut n_leaf, mut sum_all) = (0f64, 0usize, 0f64);
    for (c, &l) in masks.confidence.iter().zip(&masks.leaf) {
        sum_all += *c as f64;
        if l != 0 {
            sum_leaf += *c as f64;
            n_leaf += 1;
        }
    }
    let mean_confidence = if n_leaf > 0 {
        sum_leaf / n_leaf as f64
    } else {
        sum_all / masks.confidence.len() as f64
    };
    Ok(UnetStages {
        in_h,
        in_w,
        work_w: w,
        work_h: h,
        masks,
        quant,
        qc_flags,
        specular_ratio: spec,
        multi_leaf_count: multi,
        mean_confidence,
        post_ms: crate::now_ms() - t0,
    })
}

/// Host-supplied record fields and runtime facts (meta JSON of `lt_unet_post`).
#[derive(Clone, Debug, Default)]
pub struct UnetMeta {
    pub result_id: String,
    pub run_id: String,
    pub ts_utc: String,
    pub file_path: String,
    pub file_sha256: String,
    pub sample_id: String,
    pub leaf_id: String,
    pub condition: String,
    pub image_w: Option<usize>,
    pub image_h: Option<usize>,
    pub model_sha: Option<String>,
    pub preprocess_ms: f64,
    pub ort_infer_ms: f64,
    pub decode_resize_ms: f64,
    pub wasm_threads: Option<i64>,
    pub cross_origin_isolated: Option<bool>,
    pub ort_web_version: Option<String>,
    pub postprocess: String,
}

impl UnetMeta {
    pub fn from_json(j: &crate::json::Json) -> UnetMeta {
        use crate::json::Json;
        let st = |k: &str| j.get(k).and_then(|v| v.as_str()).map(|x| x.to_string());
        let num = |k: &str| j.get(k).and_then(|v| v.as_f64());
        UnetMeta {
            result_id: st("result_id").unwrap_or_default(),
            run_id: st("run_id").unwrap_or_default(),
            ts_utc: st("ts_utc").unwrap_or_default(),
            file_path: st("file_path").unwrap_or_else(|| "memory://image.png".into()),
            file_sha256: st("file_sha256").unwrap_or_default(),
            sample_id: st("sample_id").unwrap_or_default(),
            leaf_id: st("leaf_id").unwrap_or_default(),
            condition: st("condition").unwrap_or_else(|| "default".into()),
            image_w: num("image_w").map(|x| x as usize),
            image_h: num("image_h").map(|x| x as usize),
            model_sha: st("model_sha"),
            preprocess_ms: num("preprocess_ms").unwrap_or(0.0),
            ort_infer_ms: num("ort_infer_ms").unwrap_or(0.0),
            decode_resize_ms: num("decode_resize_ms").unwrap_or(0.0),
            wasm_threads: num("wasm_threads").map(|x| x as i64),
            cross_origin_isolated: match j.get("cross_origin_isolated") {
                Some(Json::Bool(b)) => Some(*b),
                _ => None,
            },
            ort_web_version: st("ort_web_version"),
            postprocess: st("postprocess").unwrap_or_else(|| "rust_wasm".into()),
        }
    }
}

/// `extra_json` object: the existing web keys first, then the keys Python U-Net records add.
pub fn unet_extra(st: &UnetStages, p: &RuleProfile, m: &UnetMeta) -> V {
    let opt_i = |x: Option<i64>| x.map(V::Int).unwrap_or(V::Null);
    let model_sha16 = m
        .model_sha
        .as_deref()
        .map(|x| s(&x[..x.len().min(16)]))
        .unwrap_or(V::Null);
    V::Obj(vec![
        ("grade_ambig".into(), V::Bool(st.quant.grade_ambig)),
        (
            "ort_infer_ms".into(),
            V::F(round_ndigits(m.ort_infer_ms, 3)),
        ),
        (
            "decode_resize_ms".into(),
            V::F(round_ndigits(m.decode_resize_ms, 3)),
        ),
        (
            "mean_confidence".into(),
            V::F(round_ndigits(st.mean_confidence, 4)),
        ),
        ("model_sha16".into(), model_sha16),
        ("postprocess".into(), s(&m.postprocess)),
        ("wasm_threads".into(), opt_i(m.wasm_threads)),
        (
            "cross_origin_isolated".into(),
            m.cross_origin_isolated.map(V::Bool).unwrap_or(V::Null),
        ),
        (
            "ort_web_version".into(),
            opt_s(m.ort_web_version.as_deref()),
        ),
        (
            "unet_input_hw".into(),
            V::Arr(vec![V::Int(st.in_h as i64), V::Int(st.in_w as i64)]),
        ),
        ("qc_flags_available".into(), V::Bool(true)),
        ("profile_version".into(), s(&p.version)),
        (
            "specular_ratio".into(),
            V::F(round_ndigits(st.specular_ratio, 4)),
        ),
        (
            "multi_leaf_count".into(),
            V::Int(st.multi_leaf_count as i64),
        ),
    ])
}

/// The 32 columns in `COLS` order for a U-Net result.
pub fn build_unet_record(st: &UnetStages, work_rgb: &[u8], p: &RuleProfile, m: &UnetMeta) -> V {
    let q = &st.quant;
    let file_sha = if m.file_sha256.is_empty() {
        crate::sha256::sha256_hex(work_rgb)
    } else {
        m.file_sha256.clone()
    };
    let analyze_ms = round_ndigits(m.preprocess_ms + m.ort_infer_ms + st.post_ms, 3);
    let row: Vec<(&str, V)> = vec![
        ("schema_version", V::Int(record::SCHEMA_VERSION)),
        ("result_id", s(&m.result_id)),
        ("run_id", s(&m.run_id)),
        ("ts_utc", s(&m.ts_utc)),
        (
            "file_path",
            V::S(record::sanitize_display_path(&m.file_path)),
        ),
        ("file_sha256", V::S(file_sha)),
        ("sample_id", s(&m.sample_id)),
        ("leaf_id", s(&m.leaf_id)),
        ("condition", s(&m.condition)),
        ("leaf_method", s(UNET_METHOD)),
        ("lesion_method", s(UNET_METHOD)),
        ("params_hash", s(&p.params_hash)),
        ("image_w", V::Int(m.image_w.unwrap_or(st.work_w) as i64)),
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
        ("analyze_ms", V::F(analyze_ms)),
        ("px_per_cm", V::Null),
        ("disclaimer_code", s(record::DISCLAIMER_CODE)),
        ("extra_json", V::S(dumps_compact(&unet_extra(st, p, m)))),
        ("image_h", V::Int(m.image_h.unwrap_or(st.work_h) as i64)),
        ("work_h", V::Int(st.work_h as i64)),
        ("engine", s("wasm_unet")),
        ("model_sha", opt_s(m.model_sha.as_deref())),
    ];
    debug_assert!(row.iter().map(|r| r.0).eq(record::COLS.iter().copied()));
    V::Obj(row.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{default_profile, default_tables};

    /// Smooth leaf-like logits: background outside an ellipse, leaf inside, lesion spots.
    fn ellipse_logits(
        h: usize,
        w: usize,
        cy: f32,
        cx: f32,
        ry: f32,
        rx: f32,
        spots: &[(f32, f32, f32)],
    ) -> Vec<f32> {
        let hw = h * w;
        let mut out = vec![0f32; 3 * hw];
        for y in 0..h {
            for x in 0..w {
                let r = (((y as f32 - cy) / ry).powi(2) + ((x as f32 - cx) / rx).powi(2)).sqrt();
                let i = y * w + x;
                out[i] = 4.0 * (r - 1.0);
                out[hw + i] = 4.0 * (1.0 - r);
                let mut les = -6.0f32;
                for &(sy, sx, rad) in spots {
                    let d = ((y as f32 - sy).powi(2) + (x as f32 - sx).powi(2)).sqrt() / rad;
                    les = les.max(6.0 * (1.0 - d) + 2.0 * (1.0 - r));
                }
                out[2 * hw + i] = les;
            }
        }
        out
    }

    fn textured_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        let mut seed = 12345u32;
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let n = ((seed >> 16) & 63) as i32;
                v.push((40 + n + (x % 7) as i32) as u8);
                v.push((120 + n - (y % 5) as i32) as u8);
                v.push((50 + n / 2) as u8);
            }
        }
        v
    }

    #[test]
    fn letterbox_matches_python_cases() {
        // core.letterbox.letterbox_box(h, w, out_h, out_w) for a few recorded cases
        assert_eq!(
            letterbox_box(300, 400, 256, 256),
            LetterboxBox {
                pad_h: 400,
                pad_w: 400,
                top: 50,
                left: 0
            }
        );
        assert_eq!(
            letterbox_box(400, 300, 256, 256),
            LetterboxBox {
                pad_h: 400,
                pad_w: 400,
                top: 0,
                left: 50
            }
        );
        assert_eq!(
            letterbox_box(256, 256, 256, 256),
            LetterboxBox {
                pad_h: 256,
                pad_w: 256,
                top: 0,
                left: 0
            }
        );
        assert_eq!(
            letterbox_box(500, 333, 384, 256),
            LetterboxBox {
                pad_h: 500,
                pad_w: 334,
                top: 0,
                left: 0
            }
        );
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let logits = vec![0.0, 10.0, -3.0, 1.0, -10.0, 2.0];
        let p = softmax(&logits, 1, 2);
        for i in 0..2 {
            let s: f32 = (0..3).map(|c| p[c * 2 + i]).sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
        assert!(p[0] > 0.95); // pixel 0: logits (0, -3, -10) -> class 0 about 0.9525
    }

    #[test]
    fn decode_masks_are_nested() {
        let (h, w) = (64, 64);
        let lg = ellipse_logits(h, w, 32.0, 32.0, 20.0, 24.0, &[(30.0, 30.0, 6.0)]);
        let m = decode_masks(&softmax(&lg, h, w), h, w, 150, 200);
        for i in 0..150 * 200 {
            assert!(m.lo[i] <= m.mid[i] && m.mid[i] <= m.hi[i] && m.hi[i] <= m.leaf[i]);
            assert!((0.0..=1.0).contains(&m.confidence[i]));
        }
        assert!(m.mid.iter().any(|&v| v != 0));
    }

    #[test]
    fn no_leaf_gives_null_ratio() {
        let (h, w) = (32, 32);
        let mut lg = vec![-5f32; 3 * h * w];
        lg[..h * w].fill(5.0);
        let rgb = textured_rgb(100, 80);
        let st = run_unet_post(
            &lg,
            h,
            w,
            &rgb,
            100,
            80,
            &default_profile(),
            &default_tables(),
        )
        .unwrap();
        assert_eq!(st.quant.status, "no_leaf");
        assert_eq!(st.quant.ratio_pct, None);
        let rec = build_unet_record(&st, &rgb, &default_profile(), &UnetMeta::default());
        let V::Obj(cols) = rec else {
            panic!("record is an object")
        };
        assert!(cols
            .iter()
            .map(|c| c.0.as_str())
            .eq(record::COLS.iter().copied()));
        let get = |k: &str| cols.iter().find(|c| c.0 == k).unwrap().1.clone();
        assert_eq!(get("ratio_pct"), V::Null);
        assert_eq!(get("grade"), V::Null);
        assert_eq!(get("engine"), s("wasm_unet"));
    }

    #[test]
    fn record_carries_meta_and_qc() {
        let (h, w) = (64, 64);
        // leaf ellipse larger than the frame -> touches the border
        let lg = ellipse_logits(h, w, 32.0, 32.0, 40.0, 40.0, &[(32.0, 32.0, 8.0)]);
        let rgb = textured_rgb(120, 90);
        let p = default_profile();
        let st = run_unet_post(&lg, h, w, &rgb, 120, 90, &p, &default_tables()).unwrap();
        assert!(st.qc_flags.contains(&"LEAF_TOUCHES_BORDER"));
        let j = crate::json::Json::parse(
            r#"{"model_sha":"204221627ed41092c3ddc05d6b8c7dbfc7d653dc7c3d535a92b4f0bf0d5531e5",
                "ort_infer_ms":12.3456,"preprocess_ms":1.5,"decode_resize_ms":2.25,"wasm_threads":4,
                "cross_origin_isolated":true,"ort_web_version":"1.31.1","postprocess":"rust_wasm 0.1.0",
                "file_path":"leaf.jpg","image_w":1200,"image_h":900,"result_id":"abc","run_id":"r1"}"#,
        )
        .unwrap();
        let m = UnetMeta::from_json(&j);
        let rec = build_unet_record(&st, &rgb, &p, &m);
        let text = dumps_compact(&rec);
        assert!(text.contains(
            r#""model_sha":"204221627ed41092c3ddc05d6b8c7dbfc7d653dc7c3d535a92b4f0bf0d5531e5""#
        ));
        assert!(text.contains(r#""image_w":1200"#));
        let V::Obj(cols) = rec else { panic!() };
        let V::S(extra) = cols.iter().find(|c| c.0 == "extra_json").unwrap().1.clone() else {
            panic!()
        };
        for key in [
            "\"grade_ambig\":",
            "\"ort_infer_ms\":12.346",
            "\"decode_resize_ms\":2.25",
            "\"mean_confidence\":",
            "\"model_sha16\":\"204221627ed41092\"",
            "\"postprocess\":\"rust_wasm 0.1.0\"",
            "\"wasm_threads\":4",
            "\"cross_origin_isolated\":true",
            "\"ort_web_version\":\"1.31.1\"",
            "\"unet_input_hw\":[64,64]",
            "\"qc_flags_available\":true",
            "\"profile_version\":",
            "\"specular_ratio\":",
            "\"multi_leaf_count\":1",
        ] {
            assert!(extra.contains(key), "{key} missing in {extra}");
        }
    }

    #[test]
    fn two_leaves_set_multi_leaf() {
        let (h, w) = (64, 64);
        let a = ellipse_logits(h, w, 32.0, 16.0, 12.0, 10.0, &[]);
        let b = ellipse_logits(h, w, 32.0, 48.0, 12.0, 10.0, &[]);
        let hw = h * w;
        let lg: Vec<f32> = (0..3 * hw)
            .map(|i| {
                if i < hw {
                    a[i].min(b[i])
                } else {
                    a[i].max(b[i])
                }
            })
            .collect();
        let rgb = textured_rgb(128, 128);
        let st = run_unet_post(
            &lg,
            h,
            w,
            &rgb,
            128,
            128,
            &default_profile(),
            &default_tables(),
        )
        .unwrap();
        assert_eq!(st.multi_leaf_count, 2);
        assert!(st.qc_flags.contains(&"MULTI_LEAF"));
    }

    #[test]
    fn bad_lengths_are_errors() {
        let p = default_profile();
        let t = default_tables();
        assert!(run_unet_post(&[0.0; 5], 1, 2, &[0; 3], 1, 1, &p, &t).is_err());
        assert!(run_unet_post(&[0.0; 6], 1, 2, &[0; 4], 1, 1, &p, &t).is_err());
    }
}
