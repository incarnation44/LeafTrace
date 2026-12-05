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

/// (H*W*3) u8 -> (H*W*3) f64 Lab
pub fn rgb_to_lab(rgb: &[u8], t: &LabTables) -> Vec<f64> {
    let (e, k) = (eps(), kappa());
    let mut out = Vec::with_capacity(rgb.len());
    for px in rgb.as_chunks::<3>().0.iter() {
        let r = t.lut[px[0] as usize];
        let g = t.lut[px[1] as usize];
        let b = t.lut[px[2] as usize];
        let x = ((0.4124564 * r + 0.3575761 * g) + 0.1804375 * b) / XN;
        let y = ((0.2126729 * r + 0.7151522 * g) + 0.0721750 * b) / YN;
        let z = ((0.0193339 * r + 0.1191920 * g) + 0.9503041 * b) / ZN;
        let fx = lab_f(x, e, k);
        let fy = lab_f(y, e, k);
        let fz = lab_f(z, e, k);
        out.push(116.0 * fy - 16.0);
        out.push(500.0 * (fx - fy));
        out.push(200.0 * (fy - fz));
    }
    out
}
