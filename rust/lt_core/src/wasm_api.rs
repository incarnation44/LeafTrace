//! Raw WebAssembly exports (no bindgen). Calling convention:
//! 1. `lt_alloc(n)` -> pointer, copy RGB bytes (row-major, 3 per pixel) and the
//!    meta JSON (UTF-8) into wasm memory.
//! 2. `lt_analyze(rgb_ptr, rgb_len, w, h, meta_ptr, meta_len)` -> 0 on success.
//! 3. Read result slots with `lt_slot_ptr(i)` / `lt_slot_len(i)`:
//!    0 record JSON (32 columns, COLS order), 1 work RGB, 2 Lab f64le, 3 leaf mask,
//!    4 lesion lo, 5 mid, 6 hi, 7 quantify JSON, 8 qc flags JSON, 9 stable record JSON,
//!    10 error text. `lt_unet_post` (U-Net logits) also uses 11 confidence f32le and
//!    12 lesion probability f32le.
//! 4. `lt_free(ptr, n)` for buffers allocated in step 1.
//!
//! The host must provide `env.lt_now_ms() -> f64` (e.g. `performance.now`).

use crate::json::Json;
use crate::leaf_seg::LeafMethod;
use crate::record::{dumps_compact, dumps_pretty_sorted};
use crate::unet_post::{build_unet_record, run_unet_post, UnetMeta};
use crate::{
    build_record, default_profile, default_tables, qc_json, quantify_json, run_stages, RecordMeta,
};
use std::cell::RefCell;

#[link(wasm_import_module = "env")]
extern "C" {
    fn lt_now_ms() -> f64;
}

pub fn host_now_ms() -> f64 {
    // SAFETY: imported host function with no arguments and no memory access.
    unsafe { lt_now_ms() }
}

const N_SLOTS: usize = 13;

thread_local! {
    static SLOTS: RefCell<Vec<Vec<u8>>> = RefCell::new(vec![Vec::new(); N_SLOTS]);
}

#[no_mangle]
pub extern "C" fn lt_alloc(n: usize) -> *mut u8 {
    let mut v = vec![0u8; n.max(1)];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` must come from `lt_alloc(n)` with the same `n`.
#[no_mangle]
pub unsafe extern "C" fn lt_free(p: *mut u8, n: usize) {
    // SAFETY: caller contract above; rebuilds the Vec that lt_alloc leaked.
    drop(unsafe { Vec::from_raw_parts(p, n.max(1), n.max(1)) });
}

#[no_mangle]
pub extern "C" fn lt_slot_ptr(i: usize) -> *const u8 {
    SLOTS.with(|s| {
        s.borrow()
            .get(i)
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null())
    })
}

#[no_mangle]
pub extern "C" fn lt_slot_len(i: usize) -> usize {
    SLOTS.with(|s| s.borrow().get(i).map(|v| v.len()).unwrap_or(0))
}

fn set(i: usize, v: Vec<u8>) {
    SLOTS.with(|s| s.borrow_mut()[i] = v);
}

fn meta_from(text: &str) -> Result<(RecordMeta, LeafMethod, bool, bool), String> {
    let j = if text.trim().is_empty() {
        Json::Obj(vec![])
    } else {
        Json::parse(text)?
    };
    let st = |k: &str| j.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
    let mut m = RecordMeta {
        result_id: st("result_id"),
        run_id: st("run_id"),
        ts_utc: st("ts_utc"),
        ..Default::default()
    };
    if let Some(v) = st("file_path") {
        m.file_path = v;
    }
    if let Some(v) = st("file_sha256") {
        m.file_sha256 = v;
    }
    if let Some(v) = st("sample_id") {
        m.sample_id = v;
    }
    if let Some(v) = st("leaf_id") {
        m.leaf_id = v;
    }
    if let Some(v) = st("condition") {
        m.condition = v;
    }
    if let Some(v) = st("engine") {
        m.engine = v;
    }
    m.image_w = j
        .get("image_w")
        .and_then(|v| v.as_f64())
        .map(|x| x as usize);
    m.image_h = j
        .get("image_h")
        .and_then(|v| v.as_f64())
        .map(|x| x as usize);
    m.decode_ms = j.get("decode_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let method = match st("leaf_method") {
        Some(name) => LeafMethod::from_name(&name).ok_or(format!("unknown leaf_method {name}"))?,
        None => LeafMethod::BorderMad16,
    };
    let dump = matches!(j.get("dump_stages"), Some(Json::Bool(true)));
    let maha = match st("profile_variant").as_deref() {
        None | Some("tomato_v1") => false,
        Some("maha") => true,
        Some(other) => return Err(format!("unknown profile_variant {other}")),
    };
    Ok((m, method, dump, maha))
}

/// # Safety
/// The two (pointer, length) pairs must describe readable wasm memory.
#[no_mangle]
pub unsafe extern "C" fn lt_analyze(
    rgb_ptr: *const u8,
    rgb_len: usize,
    w: usize,
    h: usize,
    meta_ptr: *const u8,
    meta_len: usize,
) -> i32 {
    // SAFETY: caller contract above.
    let rgb = unsafe { std::slice::from_raw_parts(rgb_ptr, rgb_len) };
    // SAFETY: caller contract above.
    let meta_bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len) };
    for i in 0..N_SLOTS {
        set(i, Vec::new());
    }
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        set(10, b"rgb length does not match width*height*3".to_vec());
        return 1;
    }
    let (meta, method, dump, maha) = match std::str::from_utf8(meta_bytes)
        .map_err(|e| e.to_string())
        .and_then(meta_from)
    {
        Ok(v) => v,
        Err(e) => {
            set(10, e.into_bytes());
            return 2;
        }
    };
    let mut p = default_profile();
    if maha {
        p.lesion_mode = "mahalanobis".into();
    }
    let t = default_tables();
    let st = run_stages(rgb, w, h, &p, &t, method);
    set(
        0,
        dumps_compact(&build_record(&st, &p, &meta, false)).into_bytes(),
    );
    if dump {
        set(1, st.work_rgb.clone());
        set(2, st.lab.iter().flat_map(|x| x.to_le_bytes()).collect());
        set(3, st.leaf.mask.clone());
        set(4, st.lesion.mask_lo.clone());
        set(5, st.lesion.mask_mid.clone());
        set(6, st.lesion.mask_hi.clone());
        set(
            7,
            dumps_pretty_sorted(&quantify_json(&st.quant)).into_bytes(),
        );
        set(8, dumps_pretty_sorted(&qc_json(&st.qc_flags)).into_bytes());
        set(
            9,
            dumps_pretty_sorted(&build_record(&st, &p, &meta, true)).into_bytes(),
        );
    }
    0
}

/// Run the primitives check on a blob already copied into wasm memory.
/// Report JSON goes to slot 0; returns the number of gating mismatches.
///
/// # Safety
/// (`p`, `n`) must describe readable wasm memory.
#[no_mangle]
pub unsafe extern "C" fn lt_selfcheck(p: *const u8, n: usize) -> i32 {
    // SAFETY: caller contract above.
    let blob = unsafe { std::slice::from_raw_parts(p, n) };
    let (report, fails) = crate::selfcheck::run_primitives(blob);
    set(0, report.into_bytes());
    fails as i32
}

/// Stage 1 only (integer area resize to the work size); result in slot 1.
///
/// # Safety
/// (`rgb_ptr`, `rgb_len`) must describe readable wasm memory.
#[no_mangle]
pub unsafe extern "C" fn lt_int_area(
    rgb_ptr: *const u8,
    rgb_len: usize,
    w: usize,
    h: usize,
) -> i32 {
    // SAFETY: caller contract above.
    let rgb = unsafe { std::slice::from_raw_parts(rgb_ptr, rgb_len) };
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return 1;
    }
    let (tw, th) = crate::int_area::work_size(w, h, crate::int_area::WORK_LONG_SIDE_PX);
    set(1, crate::int_area::resize_area_int(rgb, w, h, tw, th));
    0
}

/// U-Net post-processing on model logits (`docs/plans/web-rust-contract.md` 2.2).
/// `logits_ptr` holds 3*in_h*in_w float32 little-endian values (C, H, W); `work_rgb_ptr`
/// holds w*h*3 bytes of the work image. Always fills slots 0 (record), 3..=6 (leaf, lo,
/// mid, hi), 7 (quantify), 8 (qc flags), 11 (confidence f32le) and 12 (lesion prob f32le).
///
/// # Safety
/// The pointers must describe readable wasm memory of the sizes above and `meta_len` bytes.
#[no_mangle]
#[allow(clippy::too_many_arguments)] // fixed C ABI from the contract
pub unsafe extern "C" fn lt_unet_post(
    logits_ptr: *const u8,
    in_h: usize,
    in_w: usize,
    work_rgb_ptr: *const u8,
    w: usize,
    h: usize,
    meta_ptr: *const u8,
    meta_len: usize,
) -> i32 {
    for i in 0..N_SLOTS {
        set(i, Vec::new());
    }
    if in_h == 0 || in_w == 0 || w == 0 || h == 0 {
        set(10, b"sizes must be positive".to_vec());
        return 1;
    }
    // SAFETY: caller contract above.
    let raw = unsafe { std::slice::from_raw_parts(logits_ptr, 4 * 3 * in_h * in_w) };
    let logits: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    // SAFETY: caller contract above.
    let rgb = unsafe { std::slice::from_raw_parts(work_rgb_ptr, w * h * 3) };
    // SAFETY: caller contract above.
    let meta_bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len) };
    let meta = match std::str::from_utf8(meta_bytes)
        .map_err(|e| e.to_string())
        .and_then(|t| {
            if t.trim().is_empty() {
                Ok(Json::Obj(vec![]))
            } else {
                Json::parse(t)
            }
        }) {
        Ok(j) => UnetMeta::from_json(&j),
        Err(e) => {
            set(10, e.into_bytes());
            return 2;
        }
    };
    let p = default_profile();
    let st = match run_unet_post(&logits, in_h, in_w, rgb, w, h, &p, &default_tables()) {
        Ok(st) => st,
        Err(e) => {
            set(10, e.into_bytes());
            return 1;
        }
    };
    set(
        0,
        dumps_compact(&build_unet_record(&st, rgb, &p, &meta)).into_bytes(),
    );
    set(
        7,
        dumps_pretty_sorted(&quantify_json(&st.quant)).into_bytes(),
    );
    set(8, dumps_pretty_sorted(&qc_json(&st.qc_flags)).into_bytes());
    let f32le = |v: &[f32]| {
        let mut out = Vec::with_capacity(v.len() * 4);
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    set(11, f32le(&st.masks.confidence));
    set(12, f32le(&st.masks.lesion_prob));
    let m = st.masks;
    set(3, m.leaf);
    set(4, m.lo);
    set(5, m.mid);
    set(6, m.hi);
    0
}
