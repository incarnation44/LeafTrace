//! SHA-256 (FIPS 180-4) for `file_sha256` and `params_hash`.

/// The first `n` primes.
fn primes(n: usize) -> Vec<u128> {
    let mut out = Vec::with_capacity(n);
    let mut c = 2u128;
    while out.len() < n {
        if out.iter().all(|&p| !c.is_multiple_of(p)) {
            out.push(c);
        }
        c += 1;
    }
    out
}

/// floor(v^(1/k)) for k = 2 or 3, exact integer arithmetic.
fn iroot(v: u128, k: u32) -> u128 {
    let (mut lo, mut hi) = (0u128, 1u128 << (128 / k + 1));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if mid.checked_pow(k).is_some_and(|m| m <= v) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// FIPS 180-4 constants: first 32 bits of the fractional parts of cube roots (K) and
/// square roots (H0) of the first primes, derived exactly instead of typed in.
fn constants() -> ([u32; 64], [u32; 8]) {
    let ps = primes(64);
    let mut k = [0u32; 64];
    for (i, &p) in ps.iter().enumerate() {
        k[i] = iroot(p << 96, 3) as u32; // low 32 bits = fractional part * 2^32
    }
    let mut h = [0u32; 8];
    for (i, &p) in ps.iter().take(8).enumerate() {
        h[i] = iroot(p << 64, 2) as u32;
    }
    (k, h)
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    static C: std::sync::OnceLock<([u32; 64], [u32; 8])> = std::sync::OnceLock::new();
    let (kk, h0) = C.get_or_init(constants);
    let mut h = *h0;
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut tail = Vec::with_capacity(128);
    let full = data.len() / 64 * 64;
    tail.extend_from_slice(&data[full..]);
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&bitlen.to_be_bytes());
    let mut w = [0u32; 64];
    let mut block = |chunk: &[u8]| {
        for t in 0..16 {
            w[t] = u32::from_be_bytes([
                chunk[4 * t],
                chunk[4 * t + 1],
                chunk[4 * t + 2],
                chunk[4 * t + 3],
            ]);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for t in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(kk[t])
                .wrapping_add(w[t]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    };
    for chunk in data[..full].as_chunks::<64>().0.iter() {
        block(chunk);
    }
    for chunk in tail.as_chunks::<64>().0.iter() {
        block(chunk);
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    sha256(data).iter().map(|b| format!("{b:02x}")).collect()
}
