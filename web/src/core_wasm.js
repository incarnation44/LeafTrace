// Rust 코어(lt_core.wasm)의 U-Net 후처리 입구 lt_unet_post 어댑터.
//
// 규격: docs/plans/web-rust-contract.md 2.2. 모델 출력(logits)과 작업 RGB를 넘기면
// softmax·확대·마스크·정량·QC 9종·32열 기록을 한 번에 돌려받는다. JS 쪽 softmax·확대는
// 다시 돌리지 않는다. 슬롯 번호: 0 기록, 3 잎, 4 lo, 5 mid, 6 hi, 7 정량, 8 QC,
// 10 오류, 11 확신도(f32le), 12 병반 확률(f32le).
// 브라우저(createPostprocessBackend)와 Node 대조 시험(createCoreBackend) 양쪽에서 쓴다.

import * as P from './pipeline.js';
import { analyzeRule } from './rule_engine.js';

const enc = new TextEncoder();
const dec = new TextDecoder();

/** wasm 바이트를 인스턴스로. 호스트 시계 env.lt_now_ms가 필요하다. */
export async function instantiateCore(bytes, now = () => performance.now()) {
  const { instance } = await WebAssembly.instantiate(bytes, { env: { lt_now_ms: now } });
  const ex = instance.exports;
  for (const f of ['memory', 'lt_alloc', 'lt_free', 'lt_slot_ptr', 'lt_slot_len', 'lt_unet_post']) {
    if (!ex[f]) throw new Error(`lt_core.wasm has no ${f}`);
  }
  return ex;
}

function put(ex, bytes) {
  const p = ex.lt_alloc(bytes.length);
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
  return p;
}

function slot(ex, i) {
  const p = ex.lt_slot_ptr(i);
  const n = ex.lt_slot_len(i);
  return new Uint8Array(ex.memory.buffer, p, n).slice();
}

function f32le(bytes) {
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

/**
 * lt_unet_post 한 번 호출. 돌려주는 값: { masks, quant, qcFlags, record32 }.
 * masks는 JS 경로(pipeline.decodeMasks)와 같은 모양이다(lesionProb는 0~255 u8).
 */
export function unetPost(ex, logits, inH, inW, workRgb, w, h, meta = {}) {
  if (logits.length !== 3 * inH * inW) throw new RangeError('logits length mismatch');
  if (workRgb.length !== w * h * 3) throw new RangeError('rgb length must be w*h*3');
  const lb = new Uint8Array(logits.buffer, logits.byteOffset, logits.byteLength);
  const mb = enc.encode(JSON.stringify(meta));
  const pl = put(ex, lb);
  const pr = put(ex, workRgb);
  const pm = put(ex, mb);
  let rc;
  try {
    rc = ex.lt_unet_post(pl, inH, inW, pr, w, h, pm, mb.length);
  } finally {
    ex.lt_free(pl, lb.length);
    ex.lt_free(pr, workRgb.length);
    ex.lt_free(pm, mb.length);
  }
  if (rc !== 0) throw new Error(`lt_unet_post rc=${rc}: ${dec.decode(slot(ex, 10))}`);
  const prob = f32le(slot(ex, 12));
  const lesionProb = new Uint8Array(prob.length);
  for (let i = 0; i < prob.length; i++) lesionProb[i] = Math.round(prob[i] * 255);
  return {
    masks: {
      leaf: slot(ex, 3),
      lo: slot(ex, 4),
      mid: slot(ex, 5),
      hi: slot(ex, 6),
      confidence: f32le(slot(ex, 11)),
      lesionProb,
    },
    quant: JSON.parse(dec.decode(slot(ex, 7))),
    qcFlags: JSON.parse(dec.decode(slot(ex, 8))),
    record32: JSON.parse(dec.decode(slot(ex, 0))),
  };
}

/** 후처리 구현(postprocess.js 규격). 단계별 4함수는 호환용으로 JS 구현을 그대로 둔다. */
export function createCoreBackend(ex, name = 'rust_wasm 0.1.0') {
  return {
    name,
    qcAvailable: true,
    resizeAreaInt: P.resizeAreaInt,
    preprocess: P.preprocess,
    decode(logits, inH, inW, outH, outW) {
      return P.decodeMasks(P.softmax(logits, inH, inW), inH, inW, outH, outW);
    },
    quantify: P.quantifyMasks,
    analyzeUnet(logits, inH, inW, workRgb, w, h, meta = {}) {
      return unetPost(ex, logits, inH, inW, workRgb, w, h, { postprocess: name, ...meta });
    },
    // 모델 없이 규칙 엔진(engine = wasm_rule)으로 원본 사진을 계측한다(rule_engine.js)
    analyzeRule(image, meta = {}) {
      return analyzeRule(ex, image, meta);
    },
  };
}

/** 브라우저 진입점(config.wasmModuleUrl). coreWasmUrl을 받아 해시가 있으면 확인한다. */
export async function createPostprocessBackend(cfg = {}) {
  const url = cfg.coreWasmUrl || new URL('../wasm/lt_core.wasm', import.meta.url).href;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`lt_core.wasm HTTP ${res.status}`);
  const bytes = await res.arrayBuffer();
  if (cfg.coreWasmSha256) {
    const got = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
      (b) => b.toString(16).padStart(2, '0')).join('');
    if (got !== cfg.coreWasmSha256) throw new Error('lt_core.wasm SHA-256 mismatch');
  }
  return createCoreBackend(await instantiateCore(bytes));
}
