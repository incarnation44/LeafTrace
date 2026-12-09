// 실행 설정. 기본값 ← config.json ← 주소 쿼리(같은 출처 경로만) 순서로 덮어쓴다.

export const DEFAULT_CONFIG = Object.freeze({
  // 모델은 저장소에 넣지 않는다. 배포 폴더에 따로 두거나 같은 출처의 다른 경로를 가리킨다.
  modelUrl: './model/leaftrace_unet.onnx',
  // 있으면 받은 모델의 SHA-256을 확인하고 다르면 멈춘다(64자리 16진수).
  modelSha256: null,
  // 0이면 min(hardwareConcurrency, 6). 교차 출처 격리가 꺼져 있으면 1로 내린다.
  numThreads: 0,
  // 후처리 구현: 'js'(기본) 또는 'wasm'(Rust 코어 lt_unet_post, QC 9종 포함).
  // build.mjs --wasm으로 빌드하면 config.json에 'wasm'과 lt_core.wasm 해시가 들어간다.
  postprocess: 'js',
  wasmModuleUrl: './src/core_wasm.js',
  coreWasmUrl: './wasm/lt_core.wasm',
  coreWasmSha256: null,
  ortBaseUrl: './ort/',
});

const SHA_RE = /^[0-9a-f]{64}$/;

/** 같은 출처 상대 경로만 허용한다(다른 사이트의 모델을 주소 한 줄로 끼워 넣지 못하게). */
export function sameOriginUrl(raw, base) {
  if (typeof raw !== 'string' || raw.length === 0) return null;
  let url;
  try {
    url = new URL(raw, base);
  } catch {
    return null;
  }
  const origin = new URL(base).origin;
  if (url.origin !== origin) return null;
  return url.href;
}

/** 설정 병합과 검증. 잘못된 값은 버리고 기본값을 쓴다. */
export function resolveConfig(fileConfig, search, base) {
  const cfg = { ...DEFAULT_CONFIG };
  const src = fileConfig && typeof fileConfig === 'object' ? fileConfig : {};
  for (const key of Object.keys(DEFAULT_CONFIG)) {
    if (src[key] !== undefined) cfg[key] = src[key];
  }
  const q = new URLSearchParams(search || '');
  if (q.has('model')) {
    const u = sameOriginUrl(q.get('model'), base);
    if (u) {
      cfg.modelUrl = u;
      cfg.modelSha256 = null; // 다른 모델이면 config의 해시는 맞지 않는다
    }
  }
  if (q.has('threads')) cfg.numThreads = Number(q.get('threads'));
  if (q.has('post')) cfg.postprocess = q.get('post');

  cfg.modelUrl = sameOriginUrl(cfg.modelUrl, base) || new URL(DEFAULT_CONFIG.modelUrl, base).href;
  cfg.wasmModuleUrl = sameOriginUrl(cfg.wasmModuleUrl, base) || new URL(DEFAULT_CONFIG.wasmModuleUrl, base).href;
  cfg.ortBaseUrl = sameOriginUrl(cfg.ortBaseUrl, base) || new URL(DEFAULT_CONFIG.ortBaseUrl, base).href;
  cfg.coreWasmUrl = sameOriginUrl(cfg.coreWasmUrl, base) || new URL(DEFAULT_CONFIG.coreWasmUrl, base).href;
  if (typeof cfg.coreWasmSha256 === 'string') cfg.coreWasmSha256 = cfg.coreWasmSha256.trim().toLowerCase();
  if (!SHA_RE.test(cfg.coreWasmSha256 || '')) cfg.coreWasmSha256 = null;
  if (typeof cfg.modelSha256 === 'string') cfg.modelSha256 = cfg.modelSha256.trim().toLowerCase();
  if (!SHA_RE.test(cfg.modelSha256 || '')) cfg.modelSha256 = null;
  if (!Number.isInteger(cfg.numThreads) || cfg.numThreads < 0 || cfg.numThreads > 16) cfg.numThreads = 0;
  if (cfg.postprocess !== 'js' && cfg.postprocess !== 'wasm') cfg.postprocess = 'js';
  return cfg;
}

/** 실제로 쓸 wasm 스레드 수. */
export function pickThreads(requested, hardwareConcurrency, isolated) {
  if (!isolated) return 1;
  if (requested > 0) return requested;
  const hc = Number.isInteger(hardwareConcurrency) && hardwareConcurrency > 0 ? hardwareConcurrency : 1;
  return Math.max(1, Math.min(hc, 6));
}
