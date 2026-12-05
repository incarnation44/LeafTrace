// 후처리 구현 교체 지점.
//
// U-Net(wasm_unet) 후처리 전용. 기본은 JS 구현(pipeline.js).
// 주의: 지금 Rust 코어(rust/lt_core/src/wasm_api.rs)는 규칙 엔진 전체를 한 번에 도는
// lt_analyze만 내보내므로 이 규격에 그대로 꽂히지 않는다. 정리 계획은
// docs/plans/web-rust-contract.md에 있다. 아래 규격을 채우는 모듈이 생기면
// config.wasmModuleUrl에 두고 config.postprocess = 'wasm'으로 켠다.
// 그 모듈은 다음을 내보내야 한다.
//
//   export async function createPostprocessBackend(): Promise<PostprocessBackend>
//
// PostprocessBackend = {
//   name: string,                                   // 기록용 이름(예: 'rust_wasm 0.1.0')
//   resizeAreaInt(rgb, srcW, srcH, w, h): Uint8Array,
//   preprocess(workRgb, w, h, inH, inW): Float32Array, // (1,3,inH,inW) NCHW
//   decode(logits, inH, inW, outH, outW): { leaf, lo, mid, hi, confidence },
//   quantify(leaf, lo, mid, hi, w, h): QuantifyResult,
// }
// 모든 마스크는 0/1 Uint8Array, 길이 w*h. QuantifyResult는 pipeline.quantifyMasks와 같은 키.
// 불러오기에 실패하면 JS 구현으로 돌아가고 이유를 화면에 보여 준다.

import * as P from './pipeline.js';

export const REQUIRED_METHODS = ['resizeAreaInt', 'preprocess', 'decode', 'quantify'];

export function createJsBackend() {
  return {
    name: 'js',
    resizeAreaInt: P.resizeAreaInt,
    preprocess: P.preprocess,
    decode(logits, inH, inW, outH, outW) {
      const probs = P.softmax(logits, inH, inW);
      return P.decodeMasks(probs, inH, inW, outH, outW);
    },
    quantify: P.quantifyMasks,
  };
}

export function isBackend(obj) {
  return !!obj && typeof obj.name === 'string' && REQUIRED_METHODS.every((m) => typeof obj[m] === 'function');
}

/** 설정에 맞는 후처리 구현을 고른다. 돌려주는 값: { backend, fallbackReason } */
export async function loadPostprocessBackend(cfg, importer = (u) => import(u)) {
  if (cfg.postprocess !== 'wasm') return { backend: createJsBackend(), fallbackReason: null };
  try {
    const mod = await importer(cfg.wasmModuleUrl);
    const backend = await mod.createPostprocessBackend();
    if (!isBackend(backend)) throw new Error('backend shape mismatch');
    return { backend, fallbackReason: null };
  } catch (err) {
    return { backend: createJsBackend(), fallbackReason: String(err && err.message ? err.message : err) };
  }
}
