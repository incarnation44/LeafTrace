//! The OpenCV operations used by the reference core, on 0/1 byte masks.
//!
//! Each function follows the OpenCV 4.x behaviour the Python core relies on:
//! - `getStructuringElement(MORPH_ELLIPSE)` with cvRound (ties to even) row widths
//! - `erode` treats outside pixels as set, `dilate` as unset (default border values)
//! - `connectedComponents` 8-connectivity, labels ordered like OpenCV's 2x2 block scan
//! - `floodFill` default 4-connectivity for hole filling
//! - `threshold(THRESH_OTSU)` on 8-bit data
//! - `cvtColor(RGB2GRAY)` 15-bit fixed point, `Laplacian(CV_64F, ksize=1)` with BORDER_REFLECT_101

/// Half-widths per kernel row for an odd `k x k` ellipse (row index dy = i - r).
pub fn ellipse_rows(k: usize) -> Vec<i64> {
    let r = (k / 2) as i64;
    let c = (k / 2) as i64;
    let inv_r2 = if r != 0 { 1.0 / ((r * r) as f64) } else { 0.0 };
    let mut rows = Vec::with_capacity(k);
    for i in 0..k as i64 {
        let dy = i - r;
        let dx = if dy.abs() <= r {
            let v = (c as f64) * (((r * r - dy * dy) as f64) * inv_r2).sqrt();
            v.round_ties_even() as i64
        } else {
            -1
        };
        rows.push(dx.min(c));
    }
    rows
}

pub fn ellipse_kernel_grid(k: usize) -> Vec<u8> {
    let rows = ellipse_rows(k);
    let c = (k / 2) as i64;
    let mut g = vec![0u8; k * k];
    for (i, &dx) in rows.iter().enumerate() {
        if dx < 0 {
            continue;
        }
        let j1 = (c - dx).max(0);
        let j2 = (c + dx + 1).min(k as i64);
        for j in j1..j2 {
            g[i * k + j as usize] = 1;
        }
    }
    g
}

/// Row-packed bit mask: bit b of word k in a row is pixel x = 64 k + b.
struct Bits {
    nw: usize,
    rows: Vec<u64>,
}

fn pack(m: &[u8], h: usize, w: usize, fill: bool) -> Bits {
    let nw = w.div_ceil(64);
    let mut rows = vec![0u64; h * nw];
    for y in 0..h {
        let src = &m[y * w..(y + 1) * w];
        let dst = &mut rows[y * nw..(y + 1) * nw];
        for (x, &v) in src.iter().enumerate() {
            if v != 0 {
                dst[x >> 6] |= 1u64 << (x & 63);
            }
        }
        if fill && !w.is_multiple_of(64) {
            dst[nw - 1] |= !0u64 << (w % 64);
        }
    }
    Bits { nw, rows }
}

/// out[x] = row[x + s] (pixels outside the row read as `fill`), |s| < 64.
fn shift_row(row: &[u64], s: i64, fill: bool, out: &mut [u64]) {
    let fw = if fill { !0u64 } else { 0 };
    let nw = row.len();
    if s == 0 {
        out.copy_from_slice(row);
    } else if s > 0 {
        let s = s as u32;
        for k in 0..nw {
            let next = if k + 1 < nw { row[k + 1] } else { fw };
            out[k] = (row[k] >> s) | (next << (64 - s));
        }
    } else {
        let t = (-s) as u32;
        for k in 0..nw {
            let prev = if k > 0 { row[k - 1] } else { fw };
            out[k] = (row[k] << t) | (prev >> (64 - t));
        }
    }
}

/// Binary erode (`outside = set`) or dilate (`outside = unset`) with a k x k ellipse.
///
/// Only rows within `k/2` of a set input row can be set in the output, so the work is
/// limited to that band. Rows of the band that are not image borders are zero in the
/// input, which is exactly what the full-image computation would read there.
fn morph(m: &[u8], h: usize, w: usize, k: usize, erode: bool) -> Vec<u8> {
    let r = k / 2;
    let first = (0..h).find(|&y| m[y * w..(y + 1) * w].iter().any(|&v| v != 0));
    let mut out = vec![0u8; h * w];
    let Some(y0) = first else { return out };
    let y1 = (0..h)
        .rev()
        .find(|&y| m[y * w..(y + 1) * w].iter().any(|&v| v != 0))
        .unwrap();
    let ya = y0.saturating_sub(r);
    let yb = (y1 + r).min(h - 1);
    if ya == 0 && yb == h - 1 {
        return morph_full(m, h, w, k, erode);
    }
    // Inside the band the band edges must not count as image borders for erode: pad the
    // band with r zero rows on each side that is not a real border, then crop.
    let pad_top = if ya > 0 { r.min(ya) } else { 0 };
    let pad_bot = if yb < h - 1 { r.min(h - 1 - yb) } else { 0 };
    let (sa, sb) = (ya - pad_top, yb + pad_bot);
    let sub = &m[sa * w..(sb + 1) * w];
    let res = morph_full(sub, sb - sa + 1, w, k, erode);
    out[ya * w..(yb + 1) * w].copy_from_slice(&res[(ya - sa) * w..(yb - sa + 1) * w]);
    out
}

fn morph_full(m: &[u8], h: usize, w: usize, k: usize, erode: bool) -> Vec<u8> {
    let rows = ellipse_rows(k);
    let r = (k / 2) as i64;
    let fill = erode;
    let b = pack(m, h, w, fill);
    let nw = b.nw;
    let maxdx = rows.iter().copied().max().unwrap_or(0).max(0) as usize;
    // hrun[d][y] = combination of row y shifted by -d..=d (AND for erode, OR for dilate)
    let mut hrun: Vec<Vec<u64>> = Vec::with_capacity(maxdx + 1);
    hrun.push(b.rows.clone());
    let mut tmp = vec![0u64; nw];
    for d in 1..=maxdx {
        let mut cur = hrun[d - 1].clone();
        for y in 0..h {
            let src = &b.rows[y * nw..(y + 1) * nw];
            for s in [d as i64, -(d as i64)] {
                shift_row(src, s, fill, &mut tmp);
                let dst = &mut cur[y * nw..(y + 1) * nw];
                for (a, t) in dst.iter_mut().zip(&tmp) {
                    if erode {
                        *a &= *t;
                    } else {
                        *a |= *t;
                    }
                }
            }
        }
        hrun.push(cur);
    }
    let mut out = vec![0u8; h * w];
    let mut acc = vec![0u64; nw];
    for y in 0..h as i64 {
        acc.iter_mut().for_each(|a| *a = if erode { !0 } else { 0 });
        for (i, &dx) in rows.iter().enumerate() {
            if dx < 0 {
                continue;
            }
            let yy = y + i as i64 - r;
            if yy < 0 || yy >= h as i64 {
                continue; // outside rows: set for erode (no-op), unset for dilate (no-op)
            }
            let src = &hrun[dx as usize][yy as usize * nw..(yy as usize + 1) * nw];
            for (a, t) in acc.iter_mut().zip(src) {
                if erode {
                    *a &= *t;
                } else {
                    *a |= *t;
                }
            }
        }
        let dst = &mut out[y as usize * w..(y as usize + 1) * w];
        for (x, o) in dst.iter_mut().enumerate() {
            *o = ((acc[x >> 6] >> (x & 63)) & 1) as u8;
        }
    }
    out
}

pub fn erode(m: &[u8], h: usize, w: usize, k: usize) -> Vec<u8> {
    morph(m, h, w, k, true)
}

pub fn dilate(m: &[u8], h: usize, w: usize, k: usize) -> Vec<u8> {
    morph(m, h, w, k, false)
}

/// `morphologyEx(MORPH_OPEN)` then `morphologyEx(MORPH_CLOSE)` with the same ellipse.
pub fn open_close(m: &[u8], h: usize, w: usize, k: usize) -> Vec<u8> {
    let a = dilate(&erode(m, h, w, k), h, w, k);
    erode(&dilate(&a, h, w, k), h, w, k)
}

pub struct Components {
    /// 0 = background, 1..=n = components in OpenCV label order
    pub labels: Vec<u32>,
    /// areas[i] = pixel count of label i+1
    pub areas: Vec<u64>,
}

fn find(p: &mut [u32], mut a: u32) -> u32 {
    while p[a as usize] != a {
        let g = p[p[a as usize] as usize];
        p[a as usize] = g;
        a = g;
    }
    a
}

/// 8-connected components. Label order matches OpenCV (component whose first 2x2 block,
/// scanning block rows top to bottom and blocks left to right, comes first gets label 1).
pub fn connected_components(m: &[u8], h: usize, w: usize) -> Components {
    let mut prov = vec![0u32; h * w];
    let mut parent: Vec<u32> = vec![0];
    for y in 0..h {
        for x in 0..w {
            if m[y * w + x] == 0 {
                continue;
            }
            let mut best = 0u32;
            let mut neigh = [0u32; 4];
            let mut nn = 0;
            if y > 0 {
                let r = (y - 1) * w;
                if x > 0 && prov[r + x - 1] != 0 {
                    neigh[nn] = prov[r + x - 1];
                    nn += 1;
                }
                if prov[r + x] != 0 {
                    neigh[nn] = prov[r + x];
                    nn += 1;
                }
                if x + 1 < w && prov[r + x + 1] != 0 {
                    neigh[nn] = prov[r + x + 1];
                    nn += 1;
                }
            }
            if x > 0 && prov[y * w + x - 1] != 0 {
                neigh[nn] = prov[y * w + x - 1];
                nn += 1;
            }
            if nn == 0 {
                let id = parent.len() as u32;
                parent.push(id);
                prov[y * w + x] = id;
                continue;
            }
            for &l in &neigh[..nn] {
                let rl = find(&mut parent, l);
                if best == 0 || rl < best {
                    best = rl;
                }
            }
            for &l in &neigh[..nn] {
                let rl = find(&mut parent, l);
                if rl != best {
                    parent[rl as usize] = best;
                }
            }
            prov[y * w + x] = best;
        }
    }
    // root per provisional label, and first block key per root
    let np = parent.len();
    let mut root = vec![0u32; np];
    for l in 1..np as u32 {
        root[l as usize] = find(&mut parent, l);
    }
    let bw = w.div_ceil(2);
    let mut key = vec![u64::MAX; np];
    let mut area = vec![0u64; np];
    for y in 0..h {
        for x in 0..w {
            let l = prov[y * w + x];
            if l == 0 {
                continue;
            }
            let rt = root[l as usize] as usize;
            let k = ((y / 2) * bw + x / 2) as u64;
            if k < key[rt] {
                key[rt] = k;
            }
            area[rt] += 1;
        }
    }
    let mut roots: Vec<usize> = (1..np).filter(|&l| root[l] as usize == l).collect();
    roots.sort_by_key(|&r| key[r]);
    let mut final_of = vec![0u32; np];
    let mut areas = Vec::with_capacity(roots.len());
    for (i, &r) in roots.iter().enumerate() {
        final_of[r] = (i + 1) as u32;
        areas.push(area[r]);
    }
    let labels = prov
        .iter()
        .map(|&l| {
            if l == 0 {
                0
            } else {
                final_of[root[l as usize] as usize]
            }
        })
        .collect();
    Components { labels, areas }
}

/// Number of 8-connected components (ignoring label order).
pub fn count_components(m: &[u8], h: usize, w: usize) -> usize {
    connected_components(m, h, w).areas.len()
}

/// `_fill_holes`: unset pixels not 4-connected to the outside become set.
pub fn fill_holes(m: &[u8], h: usize, w: usize) -> Vec<u8> {
    let mut reach = vec![0u8; h * w];
    let mut stack: Vec<usize> = Vec::new();
    let push = |i: usize, reach: &mut Vec<u8>, stack: &mut Vec<usize>| {
        if m[i] == 0 && reach[i] == 0 {
            reach[i] = 1;
            stack.push(i);
        }
    };
    for x in 0..w {
        push(x, &mut reach, &mut stack);
        push((h - 1) * w + x, &mut reach, &mut stack);
    }
    for y in 0..h {
        push(y * w, &mut reach, &mut stack);
        push(y * w + w - 1, &mut reach, &mut stack);
    }
    while let Some(i) = stack.pop() {
        let (y, x) = (i / w, i % w);
        if x > 0 {
            push(i - 1, &mut reach, &mut stack);
        }
        if x + 1 < w {
            push(i + 1, &mut reach, &mut stack);
        }
        if y > 0 {
            push(i - w, &mut reach, &mut stack);
        }
        if y + 1 < h {
            push(i + w, &mut reach, &mut stack);
        }
    }
    (0..h * w)
        .map(|i| (m[i] != 0 || reach[i] == 0) as u8)
        .collect()
}

/// OpenCV `getThreshVal_Otsu_8u` on an 8-bit image given its histogram.
pub fn otsu_threshold_u8(vals: &[u8]) -> f64 {
    let mut hist = [0u64; 256];
    for &v in vals {
        hist[v as usize] += 1;
    }
    let scale = 1.0 / (vals.len() as f64);
    let mut mu = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        mu += (i as f64) * (c as f64);
    }
    mu *= scale;
    let (mut mu1, mut q1) = (0.0f64, 0.0f64);
    let (mut max_sigma, mut max_val) = (0.0f64, 0.0f64);
    let feps = f32::EPSILON as f64;
    for (i, &c) in hist.iter().enumerate() {
        let p_i = (c as f64) * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;
        if q1.min(q2) < feps || q1.max(q2) > 1.0 - feps {
            continue;
        }
        mu1 = (mu1 + (i as f64) * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as f64;
        }
    }
    max_val
}

/// `cvtColor(RGB2GRAY)` for 8-bit input.
pub fn rgb_to_gray(rgb: &[u8]) -> Vec<u8> {
    rgb.as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            ((p[0] as u32 * 9798 + p[1] as u32 * 19235 + p[2] as u32 * 3735 + 16384) >> 15) as u8
        })
        .collect()
}

#[inline]
fn reflect101(i: i64, n: i64) -> usize {
    if n == 1 {
        return 0;
    }
    let mut i = i;
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

/// `Laplacian(gray, CV_64F)` (ksize = 1 -> 4-neighbour kernel), BORDER_REFLECT_101.
pub fn laplacian_f64(g: &[u8], h: usize, w: usize) -> Vec<f64> {
    let (hi, wi) = (h as i64, w as i64);
    let mut out = Vec::with_capacity(h * w);
    for y in 0..hi {
        for x in 0..wi {
            let c = g[(y * wi + x) as usize] as i64;
            let up = g[reflect101(y - 1, hi) * w + x as usize] as i64;
            let dn = g[reflect101(y + 1, hi) * w + x as usize] as i64;
            let lf = g[y as usize * w + reflect101(x - 1, wi)] as i64;
            let rt = g[y as usize * w + reflect101(x + 1, wi)] as i64;
            out.push((up + dn + lf + rt - 4 * c) as f64);
        }
    }
    out
}
