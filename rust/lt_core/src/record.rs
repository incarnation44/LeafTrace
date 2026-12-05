//! Stage 7: the 32-column result record (`AnalysisResult.to_record_dict`) and JSON text
//! written exactly like CPython's `json.dumps`.

use crate::npy::py_float_repr;

pub const SCHEMA_VERSION: i64 = 2;
pub const DISCLAIMER_CODE: &str = "NON_DIAGNOSTIC_V1";

pub const COLS: [&str; 32] = [
    "schema_version",
    "result_id",
    "run_id",
    "ts_utc",
    "file_path",
    "file_sha256",
    "sample_id",
    "leaf_id",
    "condition",
    "leaf_method",
    "lesion_method",
    "params_hash",
    "image_w",
    "work_w",
    "status",
    "error_code",
    "leaf_px",
    "lesion_px",
    "ratio_pct",
    "ratio_lo",
    "ratio_hi",
    "lesion_count",
    "grade",
    "qc_flags",
    "analyze_ms",
    "px_per_cm",
    "disclaimer_code",
    "extra_json",
    "image_h",
    "work_h",
    "engine",
    "model_sha",
];

/// A JSON value with insertion-ordered objects.
#[derive(Clone, Debug, PartialEq)]
pub enum V {
    Null,
    Bool(bool),
    Int(i64),
    F(f64),
    S(String),
    Arr(Vec<V>),
    Obj(Vec<(String, V)>),
}

pub fn s(x: &str) -> V {
    V::S(x.to_string())
}
pub fn opt_f(x: Option<f64>) -> V {
    x.map(V::F).unwrap_or(V::Null)
}
pub fn opt_s(x: Option<&str>) -> V {
    x.map(s).unwrap_or(V::Null)
}

fn esc(out: &mut String, t: &str) {
    out.push('"');
    for c in t.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `json.dumps(v, ensure_ascii=False, separators=(",", ":"))`
pub fn dumps_compact(v: &V) -> String {
    let mut o = String::new();
    write_compact(&mut o, v);
    o
}

fn write_compact(o: &mut String, v: &V) {
    match v {
        V::Null => o.push_str("null"),
        V::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
        V::Int(i) => o.push_str(&i.to_string()),
        V::F(f) => o.push_str(&py_float_repr(*f)),
        V::S(t) => esc(o, t),
        V::Arr(a) => {
            o.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                write_compact(o, x);
            }
            o.push(']');
        }
        V::Obj(kv) => {
            o.push('{');
            for (i, (k, x)) in kv.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                esc(o, k);
                o.push(':');
                write_compact(o, x);
            }
            o.push('}');
        }
    }
}

/// `json.dumps(v, ensure_ascii=False, indent=2, sort_keys=True) + "\n"`
pub fn dumps_pretty_sorted(v: &V) -> String {
    let mut o = String::new();
    write_pretty(&mut o, v, 0);
    o.push('\n');
    o
}

fn write_pretty(o: &mut String, v: &V, depth: usize) {
    let pad = |o: &mut String, d: usize| {
        o.push('\n');
        for _ in 0..d {
            o.push_str("  ");
        }
    };
    match v {
        V::Arr(a) if !a.is_empty() => {
            o.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                pad(o, depth + 1);
                write_pretty(o, x, depth + 1);
            }
            pad(o, depth);
            o.push(']');
        }
        V::Obj(kv) if !kv.is_empty() => {
            let mut kv: Vec<&(String, V)> = kv.iter().collect();
            kv.sort_by(|a, b| a.0.cmp(&b.0));
            o.push('{');
            for (i, (k, x)) in kv.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                pad(o, depth + 1);
                esc(o, k);
                o.push_str(": ");
                write_pretty(o, x, depth + 1);
            }
            pad(o, depth);
            o.push('}');
        }
        other => write_compact(o, other),
    }
}

/// `leaftrace.core.io.sanitize_display_path`
pub fn sanitize_display_path(raw: &str) -> String {
    let b = raw.as_bytes();
    let drive_abs = b.len() >= 3
        && b[0].is_ascii_alphabetic()
        && b[1] == b':'
        && (b[2] == b'\\' || b[2] == b'/');
    let unc = raw.starts_with("\\\\") || raw.starts_with("//");
    if drive_abs || unc || raw.starts_with('/') {
        let name = raw.rsplit(['/', '\\']).next().unwrap_or("");
        let name = if drive_abs && name.len() == 2 && name.ends_with(':') {
            ""
        } else {
            name
        };
        return if name.is_empty() {
            "image".into()
        } else {
            name.into()
        };
    }
    raw.to_string()
}
