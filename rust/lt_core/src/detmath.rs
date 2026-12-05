//! Platform-independent transcendental functions.
//!
//! `f64::atan2` calls the host libm (glibc natively, a musl port on wasm32), so native and
//! WASM builds disagree in the last bit for a share of inputs. This module computes atan2
//! with double-double arithmetic using only + - * / and sqrt (all IEEE-754 exact-rounded),
//! so every target produces the same bits, and the result is the correctly rounded value
//! except in vanishingly rare near-tie cases.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let err = b - (s - a);
    (s, err)
}

#[inline]
fn split(a: f64) -> (f64, f64) {
    let c = 134217729.0 * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, err)
}

impl Dd {
    #[inline]
    pub fn new(hi: f64) -> Dd {
        Dd { hi, lo: 0.0 }
    }
    #[inline]
    pub fn plus(self, o: Dd) -> Dd {
        let (s, e) = two_sum(self.hi, o.hi);
        let (t, f) = two_sum(self.lo, o.lo);
        let e = e + t;
        let (s, e) = quick_two_sum(s, e);
        let e = e + f;
        let (hi, lo) = quick_two_sum(s, e);
        Dd { hi, lo }
    }
    #[inline]
    pub fn negate(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
    #[inline]
    pub fn minus(self, o: Dd) -> Dd {
        self.plus(o.negate())
    }
    #[inline]
    pub fn times(self, o: Dd) -> Dd {
        let (p, e) = two_prod(self.hi, o.hi);
        let e = e + (self.hi * o.lo + self.lo * o.hi);
        let (hi, lo) = quick_two_sum(p, e);
        Dd { hi, lo }
    }
    #[inline]
    pub fn mul_f(self, b: f64) -> Dd {
        let (p, e) = two_prod(self.hi, b);
        let e = e + self.lo * b;
        let (hi, lo) = quick_two_sum(p, e);
        Dd { hi, lo }
    }
    #[inline]
    pub fn over(self, b: Dd) -> Dd {
        let q1 = self.hi / b.hi;
        let r = self.minus(b.mul_f(q1));
        let q2 = r.hi / b.hi;
        let r = r.minus(b.mul_f(q2));
        let q3 = r.hi / b.hi;
        let (q1, q2) = quick_two_sum(q1, q2);
        Dd { hi: q1, lo: q2 }.plus(Dd::new(q3))
    }
    pub fn sqrt(self) -> Dd {
        if self.hi <= 0.0 {
            return Dd::new(0.0);
        }
        let s = self.hi.sqrt();
        let (p, e) = two_prod(s, s);
        let r = self.minus(Dd { hi: p, lo: e });
        Dd::new(s).plus(Dd::new(r.hi / (2.0 * s)))
    }
}

const PI: Dd = Dd {
    hi: std::f64::consts::PI,
    lo: 1.2246467991473532e-16,
};
const PI_2: Dd = Dd {
    hi: std::f64::consts::FRAC_PI_2,
    lo: 6.123233995736766e-17,
};
const TABLE_N: usize = 64;

/// High precision atan for |c| <= 1 (table construction only, slow).
fn atan_series_dd(c: Dd) -> Dd {
    // two argument halvings: atan(x) = 2 atan(x / (1 + sqrt(1 + x^2)))
    let one = Dd::new(1.0);
    let mut x = c;
    for _ in 0..3 {
        let d = one.plus(one.plus(x.times(x)).sqrt());
        x = x.over(d);
    }
    // Taylor series, |x| <= tan(pi/32) ~ 0.0985
    let x2 = x.times(x);
    let mut term = x;
    let mut sum = x;
    for k in 1..40 {
        term = term.times(x2).negate();
        let t = term.over(Dd::new((2 * k + 1) as f64));
        sum = sum.plus(t);
        if t.hi.abs() < 1e-40 {
            break;
        }
    }
    sum.mul_f(8.0)
}

fn table() -> &'static [Dd; TABLE_N + 1] {
    static T: OnceLock<[Dd; TABLE_N + 1]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [Dd::new(0.0); TABLE_N + 1];
        for (k, slot) in t.iter_mut().enumerate() {
            *slot = atan_series_dd(Dd::new(k as f64 / TABLE_N as f64));
        }
        t
    })
}

/// atan(t) for 0 <= t <= 1 given as double-double.
fn atan_unit(t: Dd, tab: &[Dd; TABLE_N + 1]) -> Dd {
    let k = (t.hi * TABLE_N as f64).round_ties_even() as usize;
    let c = k as f64 / TABLE_N as f64; // exact
                                       // u = (t - c) / (1 + t c), |u| <= 1/128
    let num = t.minus(Dd::new(c));
    let den = Dd::new(1.0).plus(t.mul_f(c));
    let u = num.over(den);
    let s = u.hi * u.hi;
    let p = s
        * (-1.0 / 3.0
            + s * (1.0 / 5.0
                + s * (-1.0 / 7.0
                    + s * (1.0 / 9.0 + s * (-1.0 / 11.0 + s * (1.0 / 13.0 + s * (-1.0 / 15.0)))))));
    tab[k].plus(u).plus(Dd::new(u.hi * p))
}

/// Deterministic atan2(y, x) (same special-value rules as C99 atan2).
pub fn atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if y == 0.0 {
        if x > 0.0 || (x == 0.0 && x.is_sign_positive()) {
            return y;
        }
        return PI.hi.copysign(y);
    }
    if x == 0.0 {
        return PI_2.hi.copysign(y);
    }
    if x.is_infinite() || y.is_infinite() {
        // fall back to exact constants for the infinite cases
        let q = PI.hi / 4.0;
        let r = match (x.is_infinite(), y.is_infinite()) {
            (true, true) => {
                if x > 0.0 {
                    q
                } else {
                    3.0 * q
                }
            }
            (true, false) => {
                if x > 0.0 {
                    0.0
                } else {
                    PI.hi
                }
            }
            _ => PI_2.hi,
        };
        return r.copysign(y);
    }
    let tab = table();
    let (ax, ay) = (x.abs(), y.abs());
    let mut r = if ay <= ax {
        atan_unit(Dd::new(ay).over(Dd::new(ax)), tab)
    } else {
        PI_2.minus(atan_unit(Dd::new(ax).over(Dd::new(ay)), tab))
    };
    if x < 0.0 {
        r = PI.minus(r);
    }
    let v = r.hi + r.lo;
    v.copysign(y)
}

#[cfg(test)]
mod tests {
    #[test]
    fn basic_values() {
        assert_eq!(super::atan2(1.0, 1.0), std::f64::consts::FRAC_PI_4);
        assert_eq!(super::atan2(0.0, 1.0), 0.0);
        assert_eq!(super::atan2(1.0, 0.0), std::f64::consts::FRAC_PI_2);
        assert_eq!(super::atan2(1e-300, 1.0), 1e-300);
    }
}
