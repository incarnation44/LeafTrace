//! Rule profile (`profiles/tomato_v1.json`) and its `params_hash`.

use crate::json::Json;
use crate::sha256::sha256_hex;

#[derive(Clone, Debug)]
pub struct RuleProfile {
    pub version: String,
    pub params_hash: String,
    pub healthy_mu_a: f64,
    pub healthy_mu_b: f64,
    pub healthy_cov_aa: f64,
    pub healthy_cov_ab: f64,
    pub healthy_cov_bb: f64,
    pub d2_ladder: Vec<f64>,
    pub q_index: i64,
    pub morph_kernel: usize,
    pub gate_ratio_max: f64,
    pub gate_eta_min: f64,
    pub blur_laplacian_p01: f64,
    pub bg_lab_std_p99: f64,
    pub lesion_mode: String,
    pub hue_ladder: Vec<f64>,
}

fn num(j: &Json, k: &str) -> Result<f64, String> {
    j.get(k)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("profile: missing number {k}"))
}

fn ladder(j: &Json, k: &str) -> Result<Option<Vec<f64>>, String> {
    match j.get(k) {
        None => Ok(None),
        Some(v) => {
            let a = v
                .as_array()
                .ok_or_else(|| format!("profile: {k} not a list"))?;
            a.iter()
                .map(|x| x.as_f64().ok_or_else(|| format!("profile: {k} item")))
                .collect::<Result<Vec<_>, _>>()
                .map(Some)
        }
    }
}

impl RuleProfile {
    /// Parse the profile text. `params_hash` is computed the way Python does it:
    /// `Path.read_text()` (universal newlines, so CRLF becomes LF) then SHA-256, first 16 hex.
    pub fn from_json_text(raw: &str) -> Result<Self, String> {
        let text = raw.replace("\r\n", "\n").replace('\r', "\n");
        let params_hash = sha256_hex(text.as_bytes())[..16].to_string();
        let j = Json::parse(&text)?;
        let s = |k: &str| j.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
        Ok(RuleProfile {
            version: s("version").ok_or("profile: missing version")?,
            params_hash,
            healthy_mu_a: num(&j, "healthy_mu_a")?,
            healthy_mu_b: num(&j, "healthy_mu_b")?,
            healthy_cov_aa: num(&j, "healthy_cov_aa")?,
            healthy_cov_ab: num(&j, "healthy_cov_ab")?,
            healthy_cov_bb: num(&j, "healthy_cov_bb")?,
            d2_ladder: ladder(&j, "d2_ladder")?.ok_or("profile: missing d2_ladder")?,
            q_index: num(&j, "q_index")? as i64,
            morph_kernel: num(&j, "morph_kernel")? as usize,
            gate_ratio_max: num(&j, "gate_ratio_max")?,
            gate_eta_min: num(&j, "gate_eta_min")?,
            blur_laplacian_p01: num(&j, "blur_laplacian_p01")?,
            bg_lab_std_p99: num(&j, "bg_lab_std_p99")?,
            lesion_mode: s("lesion_mode").unwrap_or_else(|| "mahalanobis".into()),
            hue_ladder: ladder(&j, "hue_ladder")?
                .unwrap_or_else(|| vec![15.0929, 17.7638, 20.4851, 27.4400, 34.1220]),
        })
    }
}
