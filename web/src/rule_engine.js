// 규칙 엔진(lt_core.wasm lt_analyze, engine = wasm_rule) 어댑터.
// U-Net 모델을 받지 못했을 때도 계측 흐름을 쓸 수 있게 한다. 결과는 analyzeRgb와 같은 모양으로 돌려준다.
// 규칙 엔진은 확률 맵이 없어서 masks.confidence·lesionProb는 null이다(X-Ray·민감도·확신도는 표시하지 않는다).
// 규격: rust/lt_core/src/wasm_api.rs lt_analyze. 슬롯 0 기록, 1 작업 RGB, 3~6 잎·lo·mid·hi, 7 정량, 8 QC, 10 오류.

const enc = new TextEncoder();
const dec = new TextDecoder();

function put(ex, bytes) {
  const p = ex.lt_alloc(bytes.length);
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
  return p;
}

function slot(ex, i) {
  return new Uint8Array(ex.memory.buffer, ex.lt_slot_ptr(i), ex.lt_slot_len(i)).slice();
}

/** @param {{rgb: Uint8Array, width: number, height: number}} image 원본 sRGB */
export function analyzeRule(ex, image, meta = {}, now = () => performance.now()) {
  const { rgb, width, height } = image;
  if (rgb.length !== width * height * 3) throw new RangeError('rgb length must be width*height*3');
  const mb = enc.encode(JSON.stringify({
    image_w: width, image_h: height, ...meta, engine: 'wasm_rule', dump_stages: true,
  }));
  const t0 = now();
  const pr = put(ex, rgb);
  const pm = put(ex, mb);
  let rc;
  try {
    rc = ex.lt_analyze(pr, rgb.length, width, height, pm, mb.length);
  } finally {
    ex.lt_free(pr, rgb.length);
    ex.lt_free(pm, mb.length);
  }
  if (rc !== 0) throw new Error(`lt_analyze rc=${rc}: ${dec.decode(slot(ex, 10))}`);
  const record32 = JSON.parse(dec.decode(slot(ex, 0)));
  const t1 = now();
  return {
    work: slot(ex, 1),
    workW: record32.work_w,
    workH: record32.work_h,
    masks: { leaf: slot(ex, 3), lo: slot(ex, 4), mid: slot(ex, 5), hi: slot(ex, 6), confidence: null, lesionProb: null },
    quant: JSON.parse(dec.decode(slot(ex, 7))),
    qcFlags: JSON.parse(dec.decode(slot(ex, 8))),
    record32,
    timings: { resize_ms: 0, preprocess_ms: 0, ort_infer_ms: 0, postprocess_ms: t1 - t0, analyze_ms: record32.analyze_ms, total_ms: t1 - t0 },
    engine: 'wasm_rule',
  };
}
