//! Stage 6: nine QC flags (`leaftrace.core.qc`).

use crate::cvlite::{dilate, laplacian_f64, rgb_to_gray};
use crate::int_area::{resize_area_int, work_size};
use crate::leaf_seg::{hypot, LeafSeg};
use crate::lesion_rule::Lesion;
use crate::npy::{median_inplace, small_sum, std_cols_rows, var};
use crate::profile::RuleProfile;
use crate::quantify::Quantify;

pub fn laplacian_variance_256(rgb: &[u8], h: usize, w: usize) -> f64 {
    let (tw, th) = work_size(w, h, 256);
    let small = resize_area_int(rgb, w, h, tw, th);
    let gray = rgb_to_gray(&small);
    var(&laplacian_f64(&gray, th, tw))
}

pub fn background_lab_std_sum(lab: &[f64], leaf: &[u8], h: usize, w: usize) -> f64 {
    let to_rows = |sel: &dyn Fn(usize) -> bool| -> Vec<[f64; 3]> {
        (0..h * w)
            .filter(|&i| sel(i))
            .map(|i| [lab[3 * i], lab[3 * i + 1], lab[3 * i + 2]])
            .collect()
    };
    if !leaf.iter().any(|&v| v != 0) {
        let rows = to_rows(&|_| true);
        return small_sum(&std_cols_rows(&rows));
    }
    let dil = dilate(leaf, h, w, 11);
    let rows = to_rows(&|i| dil[i] == 0);
    if rows.len() < 16 {
        return 0.0;
    }
    small_sum(&std_cols_rows(&rows))
}

#[allow(clippy::too_many_arguments)] // mirrors the Python signature plus explicit image size
pub fn compute_qc_flags(
    rgb: &[u8],
    lab: &[f64],
    h: usize,
    w: usize,
    seg: &LeafSeg,
    les: &Lesion,
    q: &Quantify,
    p: &RuleProfile,
) -> Vec<&'static str> {
    let mut flags = Vec::new();
    let leaf = &seg.mask;
    let n = h * w;
    let leaf_px = leaf.iter().filter(|&&v| v != 0).count();
    if laplacian_variance_256(rgb, h, w) < p.blur_laplacian_p01 {
        flags.push("BLUR");
    }
    if leaf_px > 0 {
        let over = (0..n)
            .filter(|&i| leaf[i] != 0 && rgb[3 * i].max(rgb[3 * i + 1]).max(rgb[3 * i + 2]) >= 250)
            .count();
        if over as f64 / leaf_px as f64 > 0.02 {
            flags.push("OVEREXP");
        }
        let mut cl: Vec<f64> = (0..n)
            .filter(|&i| leaf[i] != 0)
            .map(|i| hypot(lab[3 * i + 1], lab[3 * i + 2]))
            .collect();
        if median_inplace(&mut cl) < 3.0 {
            flags.push("LOW_CHROMA");
        }
        if les.specular_ratio > 0.02 {
            flags.push("SPECULAR");
        }
    }
    if seg.multi_leaf_count >= 2 {
        flags.push("MULTI_LEAF");
    }
    if background_lab_std_sum(lab, leaf, h, w) > p.bg_lab_std_p99 {
        flags.push("BG_NONUNIFORM");
    }
    if leaf_px > 0 {
        let touches = (0..w).any(|x| leaf[x] != 0 || leaf[(h - 1) * w + x] != 0)
            || (0..h).any(|y| leaf[y * w] != 0 || leaf[y * w + w - 1] != 0);
        if touches {
            flags.push("LEAF_TOUCHES_BORDER");
        }
    }
    if q.grade_ambig {
        flags.push("GRADE_AMBIG");
    }
    if les.gate_zeroed {
        flags.push("GATE_ZEROED");
    }
    flags
}
