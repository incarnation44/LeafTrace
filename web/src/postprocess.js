// 후처리 구현 교체 지점(U-Net, engine = wasm_unet).
//
// 기본은 JS 구현(pipeline.js). config.postprocess = 'wasm'이면 config.wasmModuleUrl
// (기본 src/core_wasm.js)을 불러 Rust 코어 lt_unet_post를 쓴다(docs/plans/web-rust-contract.md).
// 그 모듈은 다음을 내보내야 한다.
//
//   export async function createPostprocessBackend(cfg): Promise<PostprocessBackend>
//
// PostprocessBackend = {
//   name: string,                                   // 기록용 이름(예: 'rust_wasm 0.1.0')
//   qcAvailable: boolean,                           // QC 9종을 계산하는가
//   analyzeUnet(logits, inH, inW, workRgb, w, h, meta)
//     -> { masks: { leaf, lo, mid, hi, confidence, lesionProb }, quant,
//          qcFlags: string[] | null, record32: object | null },
//   // 호환용 단계별 함수(analyzeUnet이 없을 때 analyze.js가 쓴다)
//   resizeAreaInt(rgb, srcW, srcH, w, h): Uint8Array,
//   preprocess(workRgb, w, h, inH, inW): Float32Array, // (1,3,inH,inW) NCHW
//   decode(logits, inH, inW, outH, outW): { leaf, lo, mid, hi, confidence, lesionProb },
//   quantify(leaf, lo, mid, hi, w, h): QuantifyResult,
// }
// 모든 마스크는 0/1 Uint8Array, 길이 w*h. QuantifyResult는 pipeline.quantifyMasks와 같은 키.
// JS 구현은 QC를 계산하지 않는다(qcFlags: null, record32: null). 불러오기에 실패하면
// JS 구현으로 돌아가고 이유를 화면에 보여 준다.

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
    qcAvailable: false,
    analyzeUnet(logits, inH, inW, workRgb, w, h) {
      const masks = P.decodeMasks(P.softmax(logits, inH, inW), inH, inW, h, w);
      const quant = P.quantifyMasks(masks.leaf, masks.lo, masks.mid, masks.hi, w, h);
      return { masks, quant, qcFlags: null, record32: null };
    },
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
    const backend = await mod.createPostprocessBackend(cfg);
    if (!isBackend(backend)) throw new Error('backend shape mismatch');
    return { backend, fallbackReason: null };
  } catch (err) {
    return { backend: createJsBackend(), fallbackReason: String(err && err.message ? err.message : err) };
  }
}
