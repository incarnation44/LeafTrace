//! Stage 5: area ratios, lesion count and grade (`leaftrace.core.quantify`).

use crate::cvlite::count_components;
use crate::npy::round_ndigits;

pub const MIN_LEAF_AREA_RATIO: f64 = 0.01;
const GRADE_EDGES: [f64; 4] = [1.0, 5.0, 15.0, 30.0];
const GRADE_LABELS: [&str; 5] = ["G0", "G1", "G2", "G3", "G4"];

pub fn grade_from_ratio(r: Option<f64>) -> Option<&'static str> {
    let r = r?;
    for (i, e) in GRADE_EDGES.iter().enumerate() {
        if r < *e {
            return Some(GRADE_LABELS[i]);
        }
    }
    Some(GRADE_LABELS[4])
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quantify {
    pub status: &'static str,
    pub leaf_px: u64,
    pub lesion_px: u64,
    pub ratio_pct: Option<f64>,
    pub ratio_lo: Option<f64>,
    pub ratio_hi: Option<f64>,
    pub lesion_count: u64,
    pub grade: Option<&'static str>,
    pub grade_ambig: bool,
}

pub fn quantify_masks(
    leaf: &[u8],
    lo: &[u8],
    mid: &[u8],
    hi: &[u8],
    h: usize,
    w: usize,
) -> Quantify {
    let n = h * w;
    let leaf_px = leaf.iter().filter(|&&v| v != 0).count() as u64;
    if leaf_px == 0 || (leaf_px as f64) < MIN_LEAF_AREA_RATIO * ((h * w) as f64) {
        return Quantify {
            status: "no_leaf",
            leaf_px,
            lesion_px: 0,
            ratio_pct: None,
            ratio_lo: None,
            ratio_hi: None,
            lesion_count: 0,
            grade: None,
            grade_ambig: false,
        };
    }
    let mut eff_mid = vec![0u8; n];
    let (mut px_lo, mut px_mid, mut px_hi) = (0u64, 0u64, 0u64);
    for i in 0..n {
        let e_hi = hi[i] != 0 && leaf[i] != 0;
        let e_mid = mid[i] != 0 && e_hi;
        let e_lo = lo[i] != 0 && e_mid;
        px_hi += e_hi as u64;
        px_mid += e_mid as u64;
        px_lo += e_lo as u64;
        eff_mid[i] = e_mid as u8;
    }
    let ratio = |px: u64| round_ndigits(100.0 * px as f64 / leaf_px as f64, 6);
    let (r_lo, r_mid, r_hi) = (ratio(px_lo), ratio(px_mid), ratio(px_hi));
    let lesion_count = count_components(&eff_mid, h, w) as u64;
    let g_mid = grade_from_ratio(Some(r_mid));
    let g_lo = grade_from_ratio(Some(r_lo));
    let g_hi = grade_from_ratio(Some(r_hi));
    Quantify {
        status: "ok",
        leaf_px,
        lesion_px: px_mid,
        ratio_pct: Some(r_mid),
        ratio_lo: Some(r_lo),
        ratio_hi: Some(r_hi),
        lesion_count,
        grade: g_mid,
        grade_ambig: g_lo != g_hi,
    }
}
