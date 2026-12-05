//! Stage 1: exact integer area downscale (`leaftrace.core.int_area`).

pub const WORK_LONG_SIDE_PX: usize = 1024;

/// `work_size(width, height, limit)` -> (w, h)
pub fn work_size(width: usize, height: usize, limit: usize) -> (usize, usize) {
    assert!(width > 0 && height > 0 && limit > 0);
    let long_side = width.max(height);
    if long_side <= limit {
        return (width, height);
    }
    let (w, h, l, ls) = (width as i64, height as i64, limit as i64, long_side as i64);
    let nw = ((2 * w * l + ls) / (2 * ls)).max(1);
    let nh = ((2 * h * l + ls) / (2 * ls)).max(1);
    (nw as usize, nh as usize)
}

/// Integer weights of input samples for output sample `j` (in_len -> out_len).
///
/// The Python reference computes `out[j] = F(j+1) - F(j)` with
/// `F(j) = out_len * cumsum[q] + r * x[q]`, `q, r = divmod(j * in_len, out_len)`.
/// Expanding the difference gives: samples q0..q1-1 weigh `out_len`, sample q0 gets
/// `-r0` extra and sample q1 gets `+r1` (when q1 < in_len). Same integers, no cumsum buffer.
fn weights(j: usize, in_len: usize, out_len: usize) -> (usize, usize, i64, i64) {
    let p0 = (j * in_len) as i64;
    let p1 = ((j + 1) * in_len) as i64;
    let ol = out_len as i64;
    ((p0 / ol) as usize, (p1 / ol) as usize, p0 % ol, p1 % ol)
}

/// `resize_area_int(rgb, width, height)` for an (H, W, 3) u8 buffer.
pub fn resize_area_int(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    assert_eq!(rgb.len(), src_w * src_h * 3);
    assert!(width > 0 && width <= src_w && height > 0 && height <= src_h);
    if width == src_w && height == src_h {
        return rgb.to_vec();
    }
    let lanes = src_w * 3;
    let oh = height as i64;
    let ow = width as i64;
    let denom = (src_w * src_h) as i64;
    let mut out = vec![0u8; width * height * 3];
    let mut acc = vec![0i64; lanes];
    // column weights are the same for every output row
    let cols: Vec<(usize, usize, i64, i64)> =
        (0..width).map(|x| weights(x, src_w, width)).collect();
    for y in 0..height {
        let (q0, q1, r0, r1) = weights(y, src_h, height);
        acc.iter_mut().for_each(|a| *a = 0);
        for i in q0..q1 {
            let row = &rgb[i * lanes..(i + 1) * lanes];
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += oh * v as i64;
            }
        }
        if r0 != 0 {
            let row = &rgb[q0 * lanes..(q0 + 1) * lanes];
            for (a, &v) in acc.iter_mut().zip(row) {
                *a -= r0 * v as i64;
            }
        }
        if r1 != 0 && q1 < src_h {
            let row = &rgb[q1 * lanes..(q1 + 1) * lanes];
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += r1 * v as i64;
            }
        }
        let orow = &mut out[y * width * 3..(y + 1) * width * 3];
        for (x, &(c0, c1, s0, s1)) in cols.iter().enumerate() {
            for c in 0..3 {
                let mut v = 0i64;
                for i in c0..c1 {
                    v += ow * acc[i * 3 + c];
                }
                v -= s0 * acc[c0 * 3 + c];
                if s1 != 0 && c1 < src_w {
                    v += s1 * acc[c1 * 3 + c];
                }
                orow[x * 3 + c] = (v + denom / 2).div_euclid(denom) as u8;
            }
        }
    }
    out
}
