// 결과 기록(JSON 내려받기용)과 화면 표시 문구.

export const DISCLAIMER_CODE = 'NON_DIAGNOSTIC_V1';
export const ENGINE = 'wasm_unet';
export const SCHEMA_VERSION = 2;
export const UNET_METHOD = 'unet_3class';
// profiles/tomato_v1.json의 params_hash(원문 SHA-256 앞 16자리)와 버전.
// tests/test_web_parity.py가 Python load_profile()과 같은지 확인한다.
export const PARAMS_HASH = '21128d3a782ada10';
export const PROFILE_VERSION = 'tomato_v1';

// 32열 순서. src/leaftrace/constants.py COLS와 같아야 한다(test_web_parity.py가 확인).
export const COLS = Object.freeze([
  'schema_version', 'result_id', 'run_id', 'ts_utc', 'file_path', 'file_sha256', 'sample_id',
  'leaf_id', 'condition', 'leaf_method', 'lesion_method', 'params_hash', 'image_w', 'work_w',
  'status', 'error_code', 'leaf_px', 'lesion_px', 'ratio_pct', 'ratio_lo', 'ratio_hi',
  'lesion_count', 'grade', 'qc_flags', 'analyze_ms', 'px_per_cm', 'disclaimer_code', 'extra_json',
  'image_h', 'work_h', 'engine', 'model_sha',
]);

// Python·Rust 코어가 계산하는 품질 점검 9종. JS 후처리(Rust 코어를 못 불러온 경우)는
// 하나도 계산하지 않는다(docs/plans/web-rust-contract.md 4절).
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

/**
 * 화면·JSON 저장용 결과 객체(32열 이름을 쓰고 extra는 객체로 둔다).
 * result.qcFlags가 배열이면(Rust 코어 경로) QC 결과를 넣고, 아니면 계산 안 함으로 표시한다.
 */
export function buildRecord({ file, image, result, engine, backendName, meanConfidence, now = new Date() }) {
  const qc = Array.isArray(result.qcFlags) ? result.qcFlags : null;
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
    qc_flags: qc ? qc.join(',') : null,
    analyze_ms: round3(result.timings.analyze_ms),
    disclaimer_code: DISCLAIMER_CODE,
    engine: ENGINE,
    model_sha: engine && engine.modelSha256 ? engine.modelSha256 : null,
    extra: {
      grade_ambig: q.grade_ambig,
      ort_infer_ms: round3(result.timings.ort_infer_ms),
      decode_resize_ms: round3(result.timings.resize_ms),
      mean_confidence: Math.round(meanConfidence * 10000) / 10000,
      model_sha16: engine && engine.modelSha256 ? engine.modelSha256.slice(0, 16) : null,
      postprocess: backendName,
      wasm_threads: engine ? engine.threads : null,
      cross_origin_isolated: engine ? engine.isolated : null,
      ort_web_version: engine ? engine.ortVersion : null,
      unet_input_hw: engine ? engine.inputHW : null,
      ...(qc ? { qc_flags_available: true } : { qc_flags_available: false, qc_flags_missing: [...QC_FLAGS_NOT_COMPUTED] }),
    },
  };
}

/** 16진수 무작위 식별자(result_id 16자리, run_id 12자리). */
export function newId(n = 16, rand = (b) => crypto.getRandomValues(b)) {
  const b = rand(new Uint8Array(Math.ceil(n / 2)));
  return Array.from(b, (v) => v.toString(16).padStart(2, '0')).join('').slice(0, n);
}

/**
 * buildRecord 결과를 32열 정본(COLS 순서, extra_json 문자열)으로 바꾼다(JS 후처리 경로).
 * QC를 계산하지 않았으면 qc_flags는 빈 문자열이고 extra_json의 qc_flags_available이 false다.
 */
export function toRecord32(rec, { resultId, runId, sampleId = '', leafId = '', condition = 'default' } = {}) {
  const full = {
    ...rec,
    result_id: resultId ?? newId(16),
    run_id: runId ?? newId(12),
    sample_id: sampleId,
    leaf_id: leafId,
    condition,
    params_hash: PARAMS_HASH,
    qc_flags: rec.qc_flags ?? '',
    px_per_cm: null,
    extra_json: JSON.stringify({ ...rec.extra, profile_version: PROFILE_VERSION }),
  };
  return Object.fromEntries(COLS.map((c) => [c, full[c] === undefined ? null : full[c]]));
}

const FORMULA_PREFIXES = ['=', '+', '-', '@'];

/** CSV 한 칸. None은 빈칸, spreadsheetSafe면 수식 시작 문자 앞에 작은따옴표(csv_io와 같음). */
export function csvCell(v, spreadsheetSafe = true) {
  if (v === null || v === undefined) return '';
  let text = String(v);
  if (spreadsheetSafe && FORMULA_PREFIXES.some((p) => text.startsWith(p))) text = `'${text}`;
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

/** 32열 CSV(UTF-8, BOM 없음, 머리줄 = COLS, 줄 끝 CRLF = Python csv.writer 기본값). */
export function toCsv(records, { spreadsheetSafe = true } = {}) {
  const lines = [COLS.join(',')];
  for (const r of records) lines.push(COLS.map((c) => csvCell(r[c], spreadsheetSafe)).join(','));
  return `${lines.join('\r\n')}\r\n`;
}

/**
 * 32열 TSV(엑셀·구글 시트 붙여 넣기용 클립보드 글). 머리줄 = COLS, 탭 구분.
 * 칸 안의 탭·줄바꿈은 빈칸으로 바꾸고, 수식 시작 문자 앞에는 CSV와 같이 작은따옴표를 붙인다.
 */
export function toTsv(records) {
  const cell = (v) => {
    if (v === null || v === undefined) return '';
    let text = String(v).replace(/[\t\r\n]+/g, ' ');
    if (FORMULA_PREFIXES.some((p) => text.startsWith(p))) text = `'${text}`;
    return text;
  };
  const lines = [COLS.join('\t')];
  for (const r of records) lines.push(COLS.map((c) => cell(r[c])).join('\t'));
  return `${lines.join('\r\n')}\r\n`;
}

/**
 * '기록 JSON' 내보내기: CSV·JSONL과 같은 32열 정본 한 건(COLS 순서, 측정 시점 ts_utc 그대로).
 * 규칙 엔진 폴백처럼 모델이 없어도 record32만 있으면 만든다.
 */
export function toRecordJson(record32) {
  return `${JSON.stringify(Object.fromEntries(COLS.map((c) => [c, record32[c] ?? null])), null, 2)}\n`;
}

/** 32열 JSONL(한 줄에 기록 하나, COLS 순서). */
export function toJsonl(records) {
  return records.map((r) => `${JSON.stringify(Object.fromEntries(COLS.map((c) => [c, r[c] ?? null])))}\n`).join('');
}
