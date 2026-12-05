//! Reads little-endian f64 pairs (a, b) from stdin and writes, per pair, the deterministic
//! `atan2(a, b)` and the host libm `f64::atan2(a, b)` as little-endian f64.
use std::io::{Read, Write};

fn main() {
    let mut buf = Vec::new();
    std::io::stdin().read_to_end(&mut buf).expect("stdin");
    let v: Vec<f64> = buf
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut out = Vec::with_capacity(v.len() * 8);
    for p in v.chunks_exact(2) {
        out.extend_from_slice(&lt_core::detmath::atan2(p[0], p[1]).to_le_bytes());
        out.extend_from_slice(&p[0].atan2(p[1]).to_le_bytes());
    }
    std::io::stdout().write_all(&out).expect("stdout");
}
