//! Stage 2: deterministic Lab (`leaftrace.core.det_lab`). Only + - * / and a bit seed.

use crate::json::{parse_hex_f64, Json};

pub const XN: f64 = 0.95047;
pub const YN: f64 = 1.0;
pub const ZN: f64 = 1.08883;
const B1: i64 = 715094163i64 << 32;

pub fn eps() -> f64 {
    216.0 / 24389.0
}
pub fn kappa() -> f64 {
    24389.0 / 27.0
}

pub struct LabTables {
    pub lut: [f64; 256],
}

impl LabTables {
    pub fn from_json_text(text: &str) -> Result<Self, String> {
        let j = Json::parse(text)?;
        let arr = j
            .get("srgb_to_linear_hex")
            .and_then(|v| v.as_array())
            .ok_or("missing srgb_to_linear_hex")?;
        if arr.len() != 256 {
            return Err(format!("expected 256 LUT entries, got {}", arr.len()));
        }
        let mut lut = [0.0; 256];
        for (i, v) in arr.iter().enumerate() {
            lut[i] = parse_hex_f64(v.as_str().ok_or("lut entry not a string")?)?;
        }
        Ok(Self { lut })
    }
}

#[inline]
pub fn cbrt4(x: f64) -> f64 {
    let mut y = f64::from_bits(((x.to_bits() as i64) / 3 + B1) as u64);
    for _ in 0..4 {
        y = ((y + y) + x / (y * y)) / 3.0;
    }
    y
}

#[inline]
fn lab_f(t: f64, eps: f64, kappa: f64) -> f64 {
    if t > eps {
        cbrt4(t)
    } else {
        (kappa * t + 16.0) / 116.0
    }
}

#[inline]
fn lab_px(r8: u8, g8: u8, b8: u8, t: &LabTables, e: f64, k: f64) -> [f64; 3] {
    let r = t.lut[r8 as usize];
    let g = t.lut[g8 as usize];
    let b = t.lut[b8 as usize];
    let x = ((0.4124564 * r + 0.3575761 * g) + 0.1804375 * b) / XN;
    let y = ((0.2126729 * r + 0.7151522 * g) + 0.0721750 * b) / YN;
    let z = ((0.0193339 * r + 0.1191920 * g) + 0.9503041 * b) / ZN;
    let fx = lab_f(x, e, k);
    let fy = lab_f(y, e, k);
    let fz = lab_f(z, e, k);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

const MEMO_BITS: u32 = 16;

/// (H*W*3) u8 -> (H*W*3) f64 Lab
///
/// Lab is a pure function of the RGB triple, so repeated colours are served from a small
/// direct-mapped cache (same values bit for bit, fewer cube roots on real photos).
pub fn rgb_to_lab(rgb: &[u8], t: &LabTables) -> Vec<f64> {
    let (e, k) = (eps(), kappa());
    let mut out = Vec::with_capacity(rgb.len());
    let size = 1usize << MEMO_BITS;
    let mut keys = vec![u32::MAX; size];
    let mut vals = vec![[0.0f64; 3]; size];
    for px in rgb.as_chunks::<3>().0.iter() {
        let key = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | px[2] as u32;
        let slot = (key.wrapping_mul(0x9E37_79B1) >> (32 - MEMO_BITS)) as usize;
        let v = if keys[slot] == key {
            vals[slot]
        } else {
            let v = lab_px(px[0], px[1], px[2], t, e, k);
            keys[slot] = key;
            vals[slot] = v;
            v
        };
        out.extend_from_slice(&v);
    }
    out
}

/// Uncached reference used by the cache test.
#[cfg(test)]
fn rgb_to_lab_plain(rgb: &[u8], t: &LabTables) -> Vec<f64> {
    let (e, k) = (eps(), kappa());
    rgb.as_chunks::<3>()
        .0
        .iter()
        .flat_map(|px| lab_px(px[0], px[1], px[2], t, e, k))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_lab_matches_plain_bit_for_bit() {
        let t = crate::default_tables();
        // every colour once, then a repetitive pattern that hits and evicts the cache
        let mut rgb: Vec<u8> = (0u32..1 << 24)
            .step_by(97)
            .flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, c as u8])
            .collect();
        for i in 0..200_000u32 {
            rgb.extend_from_slice(&[(i % 7 * 31) as u8, (i % 13 * 17) as u8, (i % 251) as u8]);
        }
        let a = rgb_to_lab(&rgb, &t);
        let b = rgb_to_lab_plain(&rgb, &t);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}
