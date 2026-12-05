//! Stage 3: leaf foreground segmentation (`leaftrace.core.leaf_seg`).

use crate::cvlite::{connected_components, fill_holes, otsu_threshold_u8};
use crate::npy::{median, median_cols, percentile, round_half_even};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafMethod {
    ExgExr,
    LabChromaOtsu,
    BorderMad16,
}

impl LeafMethod {
    pub fn name(self) -> &'static str {
        match self {
            LeafMethod::ExgExr => "exg_exr",
            LeafMethod::LabChromaOtsu => "lab_chroma_otsu",
            LeafMethod::BorderMad16 => "border_mad16",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "exg_exr" => Some(LeafMethod::ExgExr),
            "lab_chroma_otsu" => Some(LeafMethod::LabChromaOtsu),
            "border_mad16" => Some(LeafMethod::BorderMad16),
            _ => None,
        }
    }
}

pub struct LeafSeg {
    pub mask: Vec<u8>,
    pub method_used: LeafMethod,
    pub multi_leaf_count: usize,
    pub fallback_used: bool,
}

/// `np.hypot` replacement used on every platform (bit-identical to the reference numpy
/// on Windows for all recorded inputs; see the parity audit, section 4-1).
#[inline]
pub fn hypot(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

/// `np.clip(x * 2.0, 0.0, 255.0).astype(np.uint8)`
#[inline]
pub fn scale_u8(x: f64) -> u8 {
    (x * 2.0).clamp(0.0, 255.0) as u8
}

fn largest_and_fill(bin: &[u8], h: usize, w: usize) -> (Vec<u8>, usize) {
    if !bin.iter().any(|&v| v != 0) {
        return (vec![0; h * w], 0);
    }
    let cc = connected_components(bin, h, w);
    if cc.areas.is_empty() {
        return (vec![0; h * w], 0);
    }
    let size = (h * w) as f64;
    let multi = cc
        .areas
        .iter()
        .filter(|&&a| (a as f64) >= 0.05 * size)
        .count();
    let mut best = 0usize;
    for (i, &a) in cc.areas.iter().enumerate() {
        if a > cc.areas[best] {
            best = i;
        }
    }
    let id = (best + 1) as u32;
    let largest: Vec<u8> = cc.labels.iter().map(|&l| (l == id) as u8).collect();
    (fill_holes(&largest, h, w), multi)
}

fn segment_exg_exr(rgb: &[u8], h: usize, w: usize) -> (Vec<u8>, usize) {
    let bin: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let rf = p[0] as f64 / 255.0;
            let gf = p[1] as f64 / 255.0;
            let bf = p[2] as f64 / 255.0;
            let denom = ((rf + gf) + bf) + 1e-6;
            let r = rf / denom;
            let g = gf / denom;
            let b = bf / denom;
            (((3.0 * g - 2.4 * r) - b) > 0.0) as u8
        })
        .collect();
    largest_and_fill(&bin, h, w)
}

fn chroma_of(lab: &[f64]) -> Vec<f64> {
    lab.as_chunks::<3>()
        .0
        .iter()
        .map(|p| hypot(p[1], p[2]))
        .collect()
}

fn segment_lab_chroma_otsu(lab: &[f64], h: usize, w: usize) -> (Vec<u8>, usize) {
    let chroma = chroma_of(lab);
    if percentile(&chroma, 99.0) < 6.0 {
        return (vec![0; h * w], 0);
    }
    let scaled: Vec<u8> = chroma.iter().map(|&c| scale_u8(c)).collect();
    let thr = otsu_threshold_u8(&scaled);
    let t = (thr / 2.0).max(5.0);
    let bin: Vec<u8> = chroma.iter().map(|&c| (c >= t) as u8).collect();
    largest_and_fill(&bin, h, w)
}

/// `np.array_split` part boundaries for n items into 4 parts.
fn split4(n: usize) -> [(usize, usize); 4] {
    let (q, r) = (n / 4, n % 4);
    let mut out = [(0, 0); 4];
    let mut s = 0;
    for (i, o) in out.iter_mut().enumerate() {
        let len = q + usize::from(i < r);
        *o = (s, s + len);
        s += len;
    }
    out
}

/// Median Lab over 16 border cells (top, bottom, left, right strips, 4 parts each).
pub fn border_cells_lab(lab: &[f64], h: usize, w: usize) -> Vec<[f64; 3]> {
    let band = (round_half_even(0.05 * (h.min(w) as f64)).max(2)) as usize;
    // strips as (y0, y1, x0, x1)
    let strips = [
        (0, band, 0, w),
        (h - band, h, 0, w),
        (0, h, 0, band),
        (0, h, w - band, w),
    ];
    let mut cells = Vec::with_capacity(16);
    for &(y0, y1, x0, x1) in &strips {
        let (sh, sw) = (y1 - y0, x1 - x0);
        let along_x = sw >= sh;
        let parts = split4(if along_x { sw } else { sh });
        for &(a, b) in &parts {
            let (py0, py1, px0, px1) = if along_x {
                (y0, y1, x0 + a, x0 + b)
            } else {
                (y0 + a, y0 + b, x0, x1)
            };
            let mut px: Vec<[f64; 3]> = Vec::with_capacity((py1 - py0) * (px1 - px0));
            for y in py0..py1 {
                for x in px0..px1 {
                    let i = (y * w + x) * 3;
                    px.push([lab[i], lab[i + 1], lab[i + 2]]);
                }
            }
            cells.push(median_cols(&px));
        }
    }
    cells
}

#[inline]
fn norm3(a: f64, b: f64, c: f64) -> f64 {
    // np.linalg.norm(axis=-1): sqrt(add.reduce(x*x)) over 3 elements, sequential
    (-0.0 + ((0.0 + a * a) + b * b) + c * c).sqrt()
}

fn segment_border_mad16(lab: &[f64], h: usize, w: usize) -> (Vec<u8>, usize, bool) {
    let cells = border_cells_lab(lab, h, w);
    let med16 = median_cols(&cells);
    let dists: Vec<f64> = cells
        .iter()
        .map(|c| norm3(c[0] - med16[0], c[1] - med16[1], c[2] - med16[2]))
        .collect();
    let md = median(&dists);
    let absdev: Vec<f64> = dists.iter().map(|d| (d - md).abs()).collect();
    let mad = median(&absdev);
    let lim = (3.0 * mad).max(1.5);
    let valid: Vec<[f64; 3]> = cells
        .iter()
        .zip(&dists)
        .filter(|(_, &d)| d <= lim)
        .map(|(c, _)| *c)
        .collect();
    if valid.len() < 8 {
        let (m, multi) = segment_lab_chroma_otsu(lab, h, w);
        return (m, multi, true);
    }
    let bg = median_cols(&valid);
    let chroma = chroma_of(lab);
    if percentile(&chroma, 99.0) < 6.0 {
        let d_bg: Vec<f64> = lab
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| norm3(p[0] - bg[0], p[1] - bg[1], p[2] - bg[2]))
            .collect();
        if percentile(&d_bg, 99.0) < 8.0 {
            return (vec![0; h * w], 0, false);
        }
        let scaled: Vec<u8> = d_bg.iter().map(|&c| scale_u8(c)).collect();
        let thr = otsu_threshold_u8(&scaled);
        let t = (thr / 2.0).max(8.0);
        let bin: Vec<u8> = d_bg.iter().map(|&d| (d >= t) as u8).collect();
        let (m, multi) = largest_and_fill(&bin, h, w);
        return (m, multi, false);
    }
    let n = h * w;
    let mut is_leaf = vec![0u8; n];
    let mut d_bg = vec![0.0f64; n];
    let mut dab = vec![0.0f64; n];
    for i in 0..n {
        let (l, a, b) = (lab[3 * i], lab[3 * i + 1], lab[3 * i + 2]);
        let da = a - bg[1];
        let db = b - bg[2];
        let dl_raw = l - bg[0];
        let leafy = (da < -4.0) || ((b > 5.0) && (db > 4.0));
        let dl = if leafy { dl_raw * 0.5 } else { 0.0 };
        is_leaf[i] = leafy as u8;
        d_bg[i] = ((dl * dl + da * da) + db * db).sqrt();
        dab[i] = hypot(da, db);
    }
    if percentile(&d_bg, 99.0) < 7.0 {
        return (vec![0; n], 0, false);
    }
    let scaled: Vec<u8> = d_bg.iter().map(|&c| scale_u8(c)).collect();
    let thr = otsu_threshold_u8(&scaled);
    let t = (thr / 2.0).max(7.0);
    let cand: Vec<u8> = (0..n)
        .map(|i| {
            (is_leaf[i] != 0 && ((d_bg[i] >= t) || ((d_bg[i] >= 9.0) && (dab[i] >= 6.0)))) as u8
        })
        .collect();
    let (m, multi) = largest_and_fill(&cand, h, w);
    (m, multi, false)
}

pub fn segment_leaf(rgb: &[u8], lab: &[f64], h: usize, w: usize, method: LeafMethod) -> LeafSeg {
    match method {
        LeafMethod::ExgExr => {
            let (mask, multi) = segment_exg_exr(rgb, h, w);
            LeafSeg {
                mask,
                method_used: method,
                multi_leaf_count: multi,
                fallback_used: false,
            }
        }
        LeafMethod::LabChromaOtsu => {
            let (mask, multi) = segment_lab_chroma_otsu(lab, h, w);
            LeafSeg {
                mask,
                method_used: method,
                multi_leaf_count: multi,
                fallback_used: false,
            }
        }
        LeafMethod::BorderMad16 => {
            let (mask, multi, fb) = segment_border_mad16(lab, h, w);
            LeafSeg {
                mask,
                method_used: method,
                multi_leaf_count: multi,
                fallback_used: fb,
            }
        }
    }
}
