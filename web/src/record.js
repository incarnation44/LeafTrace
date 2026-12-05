// 결과 기록(JSON 내려받기용)과 화면 표시 문구.

export const DISCLAIMER_CODE = 'NON_DIAGNOSTIC_V1';
export const ENGINE = 'wasm_unet';
export const SCHEMA_VERSION = 2;

// Python·Rust 코어가 계산하는 품질 점검 9종. 웹은 아직 하나도 계산하지 않는다
// (docs/plans/web-rust-contract.md 4절).
export const QC_FLAGS_NOT_COMPUTED = Object.freeze([
  'BLUR', 'OVEREXP', 'LOW_CHROMA', 'SPECULAR', 'MULTI_LEAF',
  'BG_NONUNIFORM', 'LEAF_TOUCHES_BORDER', 'GRADE_AMBIG', 'GATE_ZEROED',
]);

export const GRADE_RANGES = Object.freeze({
  G0: '1% 미만',
  G1: '1% 이상 5% 미만',
  G2: '5% 이상 15% 미만',
  G3: '15% 이상 30% 미만',
  G4: '30% 이상',
});

export function formatPct(v, digits = 1) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '-';
  return `${v.toFixed(digits)}%`;
}

export function formatMs(v) {
  return Number.isFinite(v) ? `${Math.round(v)} ms` : '-';
}

/** 사용자에게 보여 줄 한 줄 요약. */
export function summaryText(quant) {
  if (!quant || quant.status !== 'ok') {
    return '잎을 찾지 못했습니다. 잎 한 장이 화면 대부분을 차지하도록 다시 찍어 주세요.';
  }
  return `잎 면적 중 병반으로 보이는 영역은 약 ${formatPct(quant.ratio_pct)}입니다.`;
}

/** Python 32열 기록과 같은 이름을 쓰는 결과 객체(웹에서 채울 수 있는 열만). */
export function buildRecord({ file, image, result, engine, backendName, meanConfidence, now = new Date() }) {
  const q = result.quant;
  const round3 = (v) => Math.round(v * 1000) / 1000;
  return {
    schema_version: SCHEMA_VERSION,
    ts_utc: now.toISOString().replace(/\.\d{3}Z$/, '+00:00'),
    file_path: file.name,
    file_sha256: file.sha256,
    leaf_method: 'unet_3class',
    lesion_method: 'unet_3class',
    image_w: image.width,
    image_h: image.height,
    work_w: result.workW,
    work_h: result.workH,
    status: q.status,
    error_code: '',
    leaf_px: q.leaf_px,
    lesion_px: q.lesion_px,
    ratio_pct: q.ratio_pct,
    ratio_lo: q.ratio_lo,
    ratio_hi: q.ratio_hi,
    lesion_count: q.lesion_count,
    grade: q.grade,
    qc_flags: null,
    analyze_ms: round3(result.timings.analyze_ms),
    disclaimer_code: DISCLAIMER_CODE,
    engine: ENGINE,
    model_sha: engine.modelSha256,
    extra: {
      grade_ambig: q.grade_ambig,
      ort_infer_ms: round3(result.timings.ort_infer_ms),
      decode_resize_ms: round3(result.timings.resize_ms),
      mean_confidence: Math.round(meanConfidence * 10000) / 10000,
      model_sha16: engine.modelSha256.slice(0, 16),
      postprocess: backendName,
      wasm_threads: engine.threads,
      cross_origin_isolated: engine.isolated,
      ort_web_version: engine.ortVersion,
      unet_input_hw: engine.inputHW,
      qc_flags_available: false,
      qc_flags_missing: [...QC_FLAGS_NOT_COMPUTED],
    },
  };
}
