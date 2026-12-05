//! Stage 4: rule-based lesion masks (`leaftrace.core.lesion_rule`).

use crate::cvlite::{connected_components, erode, open_close};
use crate::detmath::atan2;
use crate::leaf_seg::hypot;
use crate::npy::{percentile_inplace, reduce_sum, round_half_even, var};
use crate::profile::RuleProfile;

pub const MIN_LESION_PX_256: i64 = 9;

pub struct Lesion {
    pub mask_lo: Vec<u8>,
    pub mask_mid: Vec<u8>,
    pub mask_hi: Vec<u8>,
    pub specular_ratio: f64,
    pub otsu_eta: f64,
    pub gate_zeroed: bool,
}

fn and(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x != 0 && y != 0) as u8)
        .collect()
}

/// `_clean_mask`: optional open + close, then drop components smaller than `min_px`.
pub fn clean_mask(mask: &[u8], h: usize, w: usize, kernel: usize, min_px: i64) -> Vec<u8> {
    let work = if kernel > 0 {
        open_close(mask, h, w, kernel)
    } else {
        mask.iter().map(|&v| (v != 0) as u8).collect()
    };
    if !work.iter().any(|&v| v != 0) {
        return vec![0; h * w];
    }
    let cc = connected_components(&work, h, w);
    let keep: Vec<bool> = std::iter::once(false)
        .chain(cc.areas.iter().map(|&a| a as i64 >= min_px))
        .collect();
    cc.labels.iter().map(|&l| keep[l as usize] as u8).collect()
}

/// `np.degrees(x)`: numpy multiplies by the constant `180.0 / pi`.
#[inline]
pub fn rad2deg(x: f64) -> f64 {
    x * (180.0 / std::f64::consts::PI)
}

/// `np.degrees(np.arctan2(a, np.maximum(b, 2.0)))` for one pixel.
#[inline]
pub fn hue_deg(a: f64, b: f64) -> f64 {
    rad2deg(atan2(a, b.max(2.0)))
}

/// `_otsu_separability_eta`
pub fn otsu_eta(values: &[f64]) -> f64 {
    if values.len() < 4 {
        return 0.0;
    }
    let total_var = var(values);
    if total_var <= 1e-12 {
        return 0.0;
    }
    let vmin = values.iter().copied().fold(f64::INFINITY, f64::min);
    let vmax = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if vmax <= vmin {
        return 0.0;
    }
    let mut hist = [0u64; 256];
    let range = vmax - vmin;
    for &v in values {
        let b = ((v - vmin) / range * 255.0) as i32;
        hist[b.clamp(0, 255) as usize] += 1;
    }
    let size = values.len() as f64;
    let prob: Vec<f64> = hist.iter().map(|&c| c as f64 / size).collect();
    let mut omega = [0.0f64; 256];
    let mut mu = [0.0f64; 256];
    let (mut so, mut sm) = (0.0f64, 0.0f64);
    for i in 0..256 {
        // np.cumsum: running sum starting from the first element
        so = if i == 0 { prob[0] } else { so + prob[i] };
        let pm = prob[i] * i as f64;
        sm = if i == 0 { pm } else { sm + pm };
        omega[i] = so;
        mu[i] = sm;
    }
    let mu_total = mu[255];
    let mut sigma_max = f64::NEG_INFINITY;
    for i in 0..256 {
        let denom = omega[i] * (1.0 - omega[i]);
        let s = if denom > 1e-12 {
            let d = mu_total * omega[i] - mu[i];
            (d * d) / denom
        } else {
            0.0
        };
        if s > sigma_max || sigma_max.is_nan() {
            sigma_max = s;
        }
    }
    let terms: Vec<f64> = (0..256)
        .map(|i| {
            let d = i as f64 - mu_total;
            (d * d) * prob[i]
        })
        .collect();
    let bin_var = reduce_sum(&terms);
    if bin_var <= 1e-12 {
        return 0.0;
    }
    sigma_max / bin_var
}

struct Ctx<'a> {
    lab: &'a [f64],
    leaf: &'a [u8],
    interior_seed: &'a [u8],
    interior_weak: &'a [u8],
    spec: &'a [u8],
    chroma: &'a [f64],
    d_hue: &'a [f64],
    h: usize,
    w: usize,
    morph_kernel: usize,
    seed_min_px: i64,
    min_px: i64,
}

fn hysteresis_tier(c: &Ctx, seed_thr: f64, weak_thr: f64) -> Vec<u8> {
    let n = c.h * c.w;
    let seed_raw: Vec<u8> = (0..n)
        .map(|i| {
            (c.interior_seed[i] != 0
                && c.spec[i] == 0
                && c.lab[3 * i] >= 18.0
                && c.chroma[i] >= 8.0
                && c.d_hue[i] >= seed_thr) as u8
        })
        .collect();
    let seed = and(
        &clean_mask(&seed_raw, c.h, c.w, c.morph_kernel, c.seed_min_px),
        c.leaf,
    );
    if !seed.iter().any(|&v| v != 0) {
        return vec![0; n];
    }
    let weak: Vec<u8> = (0..n)
        .map(|i| {
            let l = c.lab[3 * i];
            let wr = c.leaf[i] != 0
                && c.spec[i] == 0
                && ((l >= 14.0 && c.chroma[i] >= 6.0 && c.d_hue[i] >= weak_thr)
                    || (c.interior_weak[i] != 0
                        && (10.0..30.0).contains(&l)
                        && c.d_hue[i] >= weak_thr));
            (wr || seed[i] != 0) as u8
        })
        .collect();
    let cc = connected_components(&weak, c.h, c.w);
    let mut hit = vec![false; cc.areas.len() + 1];
    for i in 0..n {
        if seed[i] != 0 {
            hit[cc.labels[i] as usize] = true;
        }
    }
    hit[0] = false;
    if !hit.iter().any(|&b| b) {
        return vec![0; n];
    }
    let connected: Vec<u8> = cc.labels.iter().map(|&l| hit[l as usize] as u8).collect();
    and(
        &clean_mask(&connected, c.h, c.w, c.morph_kernel, c.min_px),
        c.leaf,
    )
}

fn mahalanobis_d2(lab: &[f64], p: &RuleProfile) -> Vec<f64> {
    let (mut aa, ab, mut bb) = (p.healthy_cov_aa, p.healthy_cov_ab, p.healthy_cov_bb);
    let mut det = aa * bb - ab * ab;
    if det <= 1e-9 {
        aa += 1e-3;
        bb += 1e-3;
        det = aa * bb - ab * ab;
    }
    let inv_aa = bb / det;
    let inv_ab = -ab / det;
    let inv_bb = aa / det;
    lab.as_chunks::<3>()
        .0
        .iter()
        .map(|px| {
            let da = px[1] - p.healthy_mu_a;
            let db = px[2] - p.healthy_mu_b;
            ((inv_aa * da * da) + (2.0 * inv_ab * da * db)) + (inv_bb * db * db)
        })
        .collect()
}

pub fn detect_lesions(lab: &[f64], leaf: &[u8], h: usize, w: usize, p: &RuleProfile) -> Lesion {
    let n = h * w;
    let leaf_px = leaf.iter().filter(|&&v| v != 0).count();
    if leaf_px == 0 {
        return Lesion {
            mask_lo: vec![0; n],
            mask_mid: vec![0; n],
            mask_hi: vec![0; n],
            specular_ratio: 0.0,
            otsu_eta: 0.0,
            gate_zeroed: false,
        };
    }
    let chroma: Vec<f64> = lab
        .as_chunks::<3>()
        .0
        .iter()
        .map(|px| hypot(px[1], px[2]))
        .collect();
    let spec: Vec<u8> = (0..n)
        .map(|i| (lab[3 * i] > 90.0 && chroma[i] < 10.0) as u8)
        .collect();
    let spec_leaf = (0..n).filter(|&i| spec[i] != 0 && leaf[i] != 0).count();
    let specular_ratio = spec_leaf as f64 / leaf_px as f64;

    let scale = h.max(w) as f64 / 256.0;
    let min_px = round_half_even(MIN_LESION_PX_256 as f64 * (scale * scale)).max(1);

    let (raw_lo, raw_mid, raw_hi, eta);
    if p.lesion_mode == "hue_hysteresis" {
        let lad = &p.hue_ladder;
        let last = lad.len() as i64 - 1;
        let q = p.q_index.clamp(0, last);
        let at = |i: i64| lad[i as usize];
        let seed_hi = at((q - 1).max(0));
        let weak_hi = if q >= 2 {
            at((q - 2).max(0))
        } else {
            seed_hi * 0.85
        };
        let seed_mid = at(q);
        let weak_mid = if q >= 1 {
            at((q - 1).max(0))
        } else {
            seed_mid * 0.85
        };
        let seed_lo = at((q + 1).min(last));
        let weak_lo = at(q);

        let er_seed = round_half_even(2.0 * scale).clamp(1, 6) as usize;
        let er_weak = round_half_even(1.0 * scale).clamp(1, 3) as usize;
        let interior_seed = erode(leaf, h, w, 2 * er_seed + 1);
        let interior_weak = erode(leaf, h, w, 2 * er_weak + 1);

        // Hue angle is only read at leaf pixels (percentile over the leaf; seed, weak and
        // eligible masks are all inside the leaf), so it is computed there only.
        let hue: Vec<f64> = (0..n)
            .map(|i| {
                if leaf[i] != 0 {
                    hue_deg(lab[3 * i + 1], lab[3 * i + 2])
                } else {
                    0.0
                }
            })
            .collect();
        let mut leaf_hue: Vec<f64> = (0..n).filter(|&i| leaf[i] != 0).map(|i| hue[i]).collect();
        let ref_hue = percentile_inplace(&mut leaf_hue, 25.0);
        let d_hue: Vec<f64> = hue.iter().map(|&x| x - ref_hue).collect();
        let seed_min_px = min_px.max(round_half_even(16.0 * (scale * scale)));
        let ctx = Ctx {
            lab,
            leaf,
            interior_seed: &interior_seed,
            interior_weak: &interior_weak,
            spec: &spec,
            chroma: &chroma,
            d_hue: &d_hue,
            h,
            w,
            morph_kernel: p.morph_kernel,
            seed_min_px,
            min_px,
        };
        let hi = hysteresis_tier(&ctx, seed_hi, weak_hi);
        let mid = and(&hysteresis_tier(&ctx, seed_mid, weak_mid), &hi);
        let lo = and(&hysteresis_tier(&ctx, seed_lo, weak_lo), &mid);
        let cap = lad[lad.len() - 1] * 2.0;
        let vals: Vec<f64> = (0..n)
            .filter(|&i| leaf[i] != 0 && spec[i] == 0 && d_hue[i] > 0.0)
            .map(|i| d_hue[i].min(cap))
            .collect();
        eta = otsu_eta(&vals);
        raw_lo = lo;
        raw_mid = mid;
        raw_hi = hi;
    } else {
        let d2 = mahalanobis_d2(lab, p);
        let eligible: Vec<u8> = (0..n)
            .map(|i| {
                let da = lab[3 * i + 1] - p.healthy_mu_a;
                let db = lab[3 * i + 2] - p.healthy_mu_b;
                (leaf[i] != 0 && spec[i] == 0 && (da > 0.0 || db > 0.0)) as u8
            })
            .collect();
        let lad = &p.d2_ladder;
        let last = lad.len() as i64 - 1;
        let q = p.q_index.clamp(0, last);
        let thr_hi = lad[(q - 1).max(0) as usize];
        let thr_mid = lad[q as usize];
        let thr_lo = lad[(q + 1).min(last) as usize];
        let tier = |thr: f64| -> Vec<u8> {
            let m: Vec<u8> = (0..n)
                .map(|i| (eligible[i] != 0 && d2[i] >= thr) as u8)
                .collect();
            clean_mask(&m, h, w, p.morph_kernel, min_px)
        };
        let hi = and(&tier(thr_hi), leaf);
        let mid = and(&tier(thr_mid), &hi);
        let lo = and(&tier(thr_lo), &mid);
        let cap = lad[lad.len() - 1] * 2.0;
        let vals: Vec<f64> = (0..n)
            .filter(|&i| eligible[i] != 0)
            .map(|i| d2[i].min(cap))
            .collect();
        eta = otsu_eta(&vals);
        raw_lo = lo;
        raw_mid = mid;
        raw_hi = hi;
    }

    let mid_px = raw_mid.iter().filter(|&&v| v != 0).count();
    let mid_ratio = mid_px as f64 / leaf_px as f64;
    if 0.0 < mid_ratio && mid_ratio < p.gate_ratio_max && eta < p.gate_eta_min {
        return Lesion {
            mask_lo: vec![0; n],
            mask_mid: vec![0; n],
            mask_hi: vec![0; n],
            specular_ratio,
            otsu_eta: eta,
            gate_zeroed: true,
        };
    }
    Lesion {
        mask_lo: raw_lo,
        mask_mid: raw_mid,
        mask_hi: raw_hi,
        specular_ratio,
        otsu_eta: eta,
        gate_zeroed: false,
    }
}
