//! Check the numeric building blocks against reference values produced by
//! `tools/phase5/dump_primitives.py` (numpy / OpenCV / CPython). Runs natively and in WASM.

use crate::cvlite::{
    connected_components, dilate, erode, fill_holes, open_close, otsu_threshold_u8,
};
use crate::leaf_seg::hypot;
use crate::lesion_rule::{hue_deg, otsu_eta, rad2deg};
use crate::npy::{
    mean, median, percentile, py_float_repr, reduce_sum, round_half_even, round_ndigits, small_sum,
    std_cols_rows, var,
};
use crate::qc::laplacian_variance_256;

struct R<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        s
    }
    fn u16(&mut self) -> usize {
        u16::from_le_bytes(self.take(2).try_into().unwrap()) as usize
    }
    fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn f64s(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.f64()).collect()
    }
    fn done(&self) -> bool {
        self.i >= self.b.len()
    }
}

#[derive(Default)]
struct Sec {
    name: String,
    checked: usize,
    mismatched: usize,
    gate: bool,
    note: String,
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn masks_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (*x != 0) == (*y != 0))
}

fn ulp(a: f64, b: f64) -> u64 {
    let k = |x: f64| {
        let i = x.to_bits() as i64;
        if i < 0 {
            i64::MIN - i
        } else {
            i
        }
    };
    (k(a) - k(b)).unsigned_abs()
}

fn run_section(name: &str, p: &mut R) -> Sec {
    let mut s = Sec {
        name: name.to_string(),
        gate: true,
        ..Default::default()
    };
    match name {
        "round_int" => {
            let n = p.u32();
            let xs = p.f64s(n);
            for x in xs {
                let e = p.i64();
                s.checked += 1;
                s.mismatched += (round_half_even(x) != e) as usize;
            }
        }
        "round_nd6" | "round_nd4" | "round_nd3" => {
            let nd: usize = name[8..].parse().unwrap();
            let n = p.u32();
            let xs = p.f64s(n);
            let es = p.f64s(n);
            for (x, e) in xs.iter().zip(es) {
                s.checked += 1;
                s.mismatched += (!same(round_ndigits(*x, nd), e)) as usize;
            }
        }
        "py_repr" => {
            let n = p.u32();
            for _ in 0..n {
                let x = p.f64();
                let l = p.u16();
                let e = std::str::from_utf8(p.take(l)).unwrap();
                s.checked += 1;
                if py_float_repr(x) != e {
                    s.mismatched += 1;
                    if s.note.is_empty() {
                        s.note = format!("first: rust {} python {}", py_float_repr(x), e);
                    }
                }
            }
        }
        "stats1d" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let n = p.u32();
                let a = p.f64s(n);
                let e = p.f64s(7);
                let got = [
                    percentile(&a, 25.0),
                    percentile(&a, 99.0),
                    percentile(&a, 50.0),
                    median(&a),
                    var(&a),
                    reduce_sum(&a),
                    mean(&a),
                ];
                for k in 0..7 {
                    s.checked += 1;
                    if !same(got[k], e[k]) {
                        s.mismatched += 1;
                        if s.note.is_empty() {
                            s.note = format!(
                                "first: n={n} stat#{k} rust {:e} python {:e}",
                                got[k], e[k]
                            );
                        }
                    }
                }
            }
        }
        "std_cols_sum" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let n = p.u32();
                let v = p.f64s(3 * n);
                let rows: Vec<[f64; 3]> = v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                let e = p.f64();
                s.checked += 1;
                s.mismatched += (!same(small_sum(&std_cols_rows(&rows)), e)) as usize;
            }
        }
        "otsu_u8" => {
            // expected: (default OpenCV backend = IPP in pip wheels, generic C++ path, exact tie flag)
            let cnt = p.u32();
            let (mut ties, mut tie_ipp_diff) = (0usize, 0usize);
            for _ in 0..cnt {
                let n = p.u32();
                let v = p.take(n).to_vec();
                let (e_ipp, e_gen, tie) = (p.f64(), p.f64(), p.f64() != 0.0);
                let g = otsu_threshold_u8(&v);
                s.checked += 1;
                let bad = !same(g, e_gen) || (!tie && !same(g, e_ipp));
                if tie {
                    ties += 1;
                    tie_ipp_diff += (!same(g, e_ipp)) as usize;
                }
                if bad {
                    s.mismatched += 1;
                    if s.note.is_empty() {
                        s.note = format!("first: n={n} rust {g} opencv(ipp) {e_ipp} opencv(generic) {e_gen} tie {tie}; ");
                    }
                }
            }
            s.note.push_str(&format!(
                "exact ties: {ties} (rust follows OpenCV's generic path; the IPP backend picked the other partition in {tie_ipp_diff})"
            ));
        }
        "morph" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let (h, w, k) = (p.u32(), p.u32(), p.u32());
                let m = p.take(h * w).to_vec();
                let (er, di, oc) = (p.take(h * w), p.take(h * w), p.take(h * w));
                s.checked += 3;
                s.mismatched += (!masks_eq(&erode(&m, h, w, k), er)) as usize;
                s.mismatched += (!masks_eq(&dilate(&m, h, w, k), di)) as usize;
                s.mismatched += (!masks_eq(&open_close(&m, h, w, k), oc)) as usize;
            }
        }
        "cc8" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let (h, w) = (p.u32(), p.u32());
                let m = p.take(h * w).to_vec();
                let na = p.u32();
                let areas: Vec<u64> = (0..na).map(|_| p.u64()).collect();
                let largest = p.u32();
                let cc = connected_components(&m, h, w);
                let mut best = 0usize;
                for (i, &a) in cc.areas.iter().enumerate() {
                    if a > cc.areas[best] {
                        best = i;
                    }
                }
                let lr = if cc.areas.is_empty() { 0 } else { best + 1 };
                s.checked += 1;
                if cc.areas != areas || lr != largest {
                    s.mismatched += 1;
                }
            }
        }
        "fill_holes" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let (h, w) = (p.u32(), p.u32());
                let m = p.take(h * w).to_vec();
                let e = p.take(h * w);
                s.checked += 1;
                s.mismatched += (!masks_eq(&fill_holes(&m, h, w), e)) as usize;
            }
        }
        "lap_var" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let (h, w) = (p.u32(), p.u32());
                let rgb = p.take(h * w * 3).to_vec();
                let e = p.f64();
                s.checked += 1;
                s.mismatched += (!same(laplacian_variance_256(&rgb, h, w), e)) as usize;
            }
        }
        "otsu_eta" => {
            let cnt = p.u32();
            for _ in 0..cnt {
                let n = p.u32();
                let v = p.f64s(n);
                let e = p.f64();
                s.checked += 1;
                s.mismatched += (!same(otsu_eta(&v), e)) as usize;
            }
        }
        "degrees" => {
            let n = p.u32();
            let xs = p.f64s(n);
            let es = p.f64s(n);
            for (x, e) in xs.iter().zip(es) {
                s.checked += 1;
                s.mismatched += (!same(rad2deg(*x), e)) as usize;
            }
        }
        "info_hue_hypot" => {
            // informational: Python itself gives different last bits on different platforms
            s.gate = false;
            let n = p.u32();
            let a = p.f64s(n);
            let b = p.f64s(n);
            let hue = p.f64s(n);
            let hyp = p.f64s(n);
            let (mut dh, mut dy, mut mh, mut my) = (0usize, 0usize, 0u64, 0u64);
            let mut bytes = Vec::with_capacity(16 * n);
            for i in 0..n {
                let h = hue_deg(a[i], b[i]);
                let y = hypot(a[i], b[i]);
                bytes.extend_from_slice(&h.to_le_bytes());
                bytes.extend_from_slice(&y.to_le_bytes());
                let (uh, uy) = (ulp(h, hue[i]), ulp(y, hyp[i]));
                dh += (uh != 0) as usize;
                dy += (uy != 0) as usize;
                mh = mh.max(uh);
                my = my.max(uy);
            }
            s.checked = n;
            s.mismatched = dh;
            s.note = format!("hue: {dh}/{n} differ (max {mh} ulp); hypot as sqrt(a*a+b*b) vs this numpy: {dy}/{n} differ (max {my} ulp); sha256 of rust (hue, hypot) values {}", crate::sha256::sha256_hex(&bytes));
        }
        other => {
            s.gate = false;
            s.note = format!("unknown section {other}, skipped");
        }
    }
    s
}

/// Returns (report JSON, number of gating mismatches).
pub fn run_primitives(blob: &[u8]) -> (String, usize) {
    assert_eq!(&blob[..4], b"LTP1", "not a primitives blob");
    let mut r = R { b: blob, i: 4 };
    let mut secs = Vec::new();
    while !r.done() {
        let nl = r.u32();
        let name = std::str::from_utf8(r.take(nl)).unwrap().to_string();
        let pl = r.u64() as usize;
        let payload = r.take(pl);
        let mut pr = R { b: payload, i: 0 };
        secs.push(run_section(&name, &mut pr));
    }
    let fails: usize = secs.iter().filter(|s| s.gate).map(|s| s.mismatched).sum();
    let mut out = String::from("{\"sections\":[\n");
    for (i, s) in secs.iter().enumerate() {
        out.push_str(&format!(
            "{}  {{\"name\":\"{}\",\"checked\":{},\"mismatched\":{},\"gate\":{},\"note\":{:?}}}",
            if i > 0 { ",\n" } else { "" },
            s.name,
            s.checked,
            s.mismatched,
            s.gate,
            s.note
        ));
    }
    out.push_str(&format!("\n],\"gate_mismatches\":{fails}}}\n"));
    (out, fails)
}
