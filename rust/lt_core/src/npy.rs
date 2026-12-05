//! numpy / CPython numeric behaviour that the reference core depends on.
//!
//! Every function here mirrors one exact numpy or CPython code path so that
//! results match bit for bit (see docs/evidence/phase5 parity audit, section 7).

/// numpy `DOUBLE_pairwise_sum` (PW_BLOCKSIZE = 128, 8 accumulators).
pub fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        let lim = n - (n % 8);
        while i < lim {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `np.add.reduce` over a contiguous 1-D float64 array (identity -0.0, then pairwise).
pub fn reduce_sum(a: &[f64]) -> f64 {
    -0.0 + pairwise(a)
}

/// `np.mean` of a contiguous 1-D float64 array.
pub fn mean(a: &[f64]) -> f64 {
    reduce_sum(a) / a.len() as f64
}

/// `np.var` (ddof = 0) of a contiguous 1-D float64 array.
pub fn var(a: &[f64]) -> f64 {
    let m = mean(a);
    let sq: Vec<f64> = a
        .iter()
        .map(|&v| {
            let d = v - m;
            d * d
        })
        .collect();
    reduce_sum(&sq) / a.len() as f64
}

/// `np.std(x, axis=0)` for a C-contiguous (N, 3) array: numpy accumulates row by row.
pub fn std_cols_rows(x: &[[f64; 3]]) -> [f64; 3] {
    let n = x.len() as f64;
    let mut acc = [0.0f64; 3];
    for row in x {
        for c in 0..3 {
            acc[c] += row[c];
        }
    }
    let mean = [acc[0] / n, acc[1] / n, acc[2] / n];
    let mut acc2 = [0.0f64; 3];
    for row in x {
        for c in 0..3 {
            let d = row[c] - mean[c];
            acc2[c] += d * d;
        }
    }
    [
        (acc2[0] / n).sqrt(),
        (acc2[1] / n).sqrt(),
        (acc2[2] / n).sqrt(),
    ]
}

/// Sum of a short vector the way `ndarray.sum()` does it (n < 8: sequential from 0.0).
pub fn small_sum(a: &[f64]) -> f64 {
    reduce_sum(a)
}

fn kth(v: &mut [f64], k: usize) -> f64 {
    let (_, x, _) = v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *x
}

/// `np.median` of a 1-D float64 array (no NaN). Consumes the scratch buffer order.
pub fn median_inplace(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n % 2 == 1 {
        kth(v, n / 2)
    } else {
        let hi = kth(v, n / 2);
        // after select_nth, everything left of n/2 is <= hi; the max of that part is the lower middle
        let lo = v[..n / 2].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // np.mean of two values: (-0.0 + ((0.0 + lo) + hi)) / 2
        (-0.0 + ((0.0 + lo) + hi)) / 2.0
    }
}

pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    median_inplace(&mut s)
}

/// `np.median(x, axis=0)` for an (N, 3) array.
pub fn median_cols(x: &[[f64; 3]]) -> [f64; 3] {
    let mut out = [0.0; 3];
    let mut buf = Vec::with_capacity(x.len());
    for c in 0..3 {
        buf.clear();
        buf.extend(x.iter().map(|r| r[c]));
        out[c] = median_inplace(&mut buf);
    }
    out
}

/// `np.percentile(v, q)` with the default `linear` method (no NaN). Reorders the buffer.
pub fn percentile_inplace(v: &mut [f64], q_pct: f64) -> f64 {
    let n = v.len();
    let q = q_pct / 100.0;
    let virt = (n as f64 - 1.0) * q;
    if virt >= (n as f64 - 1.0) {
        let k = n - 1;
        return kth(v, k);
    }
    if virt < 0.0 {
        return kth(v, 0);
    }
    let prev = virt.floor();
    let pi = prev as usize;
    let gamma = virt - prev;
    let a = kth(v, pi);
    // next element = min of the right part
    let b = v[pi + 1..].iter().copied().fold(f64::INFINITY, f64::min);
    lerp(a, b, gamma)
}

pub fn percentile(v: &[f64], q_pct: f64) -> f64 {
    let mut s = v.to_vec();
    percentile_inplace(&mut s, q_pct)
}

/// numpy `_lerp`.
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// CPython built-in `round(x)` (ties to even) returning an integer.
pub fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// CPython `round(x, ndigits)` for ndigits >= 0: exact decimal rounding (ties to even)
/// of the binary value, then nearest double. Rust's `{:.N}` formatting is exact with
/// ties to even, which is the same rule as CPython's `_Py_dg_dtoa` mode 3.
pub fn round_ndigits(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let s = format!("{:.*}", ndigits, x);
    let r: f64 = s.parse().unwrap();
    if r == 0.0 {
        // CPython keeps the sign of zero: round(-1e-9, 6) == -0.0
        return 0.0f64.copysign(x);
    }
    r
}

/// CPython `float.__repr__` (shortest round-trip digits, repr formatting rules).
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Shortest round-trip digit count from `{:e}`, then the correctly rounded string with
    // that many digits: when several shortest strings round-trip, CPython picks the one
    // closest to the exact binary value, which is exactly the correctly rounded one.
    let short = format!("{:e}", x);
    let nd_short = short
        .split_once('e')
        .unwrap()
        .0
        .chars()
        .filter(|c| c.is_ascii_digit())
        .count();
    let e = format!("{:.*e}", nd_short - 1, x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let mant = mant.trim_start_matches('-');
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let nd = digits.len() as i32;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = exp + 1;
            if nd <= int_len {
                out.push_str(&digits);
                for _ in 0..(int_len - nd) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len as usize]);
                out.push('.');
                out.push_str(&digits[int_len as usize..]);
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-exp - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if nd > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        out.push_str(&format!("{:02}", exp.abs()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_matches_python() {
        let cases = [
            (0.0, "0.0"),
            (12.345678, "12.345678"),
            (1e16, "1e+16"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (123456789012345.6, "123456789012345.6"),
            (2.0, "2.0"),
            (-0.5, "-0.5"),
            (1.5e-7, "1.5e-07"),
            (1234567890123456.0, "1234567890123456.0"),
        ];
        for (x, s) in cases {
            assert_eq!(py_float_repr(x), s, "{x}");
        }
    }

    #[test]
    fn round_rules() {
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(3.5), 4);
        assert_eq!(round_half_even(0.05 * 50.0), 2);
        assert_eq!(round_ndigits(79.8590625, 6), 79.859062);
        assert_eq!(round_ndigits(0.125, 2), 0.12);
    }

    #[test]
    fn percentile_basic() {
        let v = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&v, 25.0), 1.75);
        assert_eq!(median(&v), 2.5);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    }
}
