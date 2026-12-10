// 사진 한 장 측정. 모델 실행과 후처리 구현을 주입받아 Node 시험에서도 돌린다.

import { workSize } from './pipeline.js';

const round3 = (v) => Math.round(v * 1000) / 1000;
const defaultYield = () => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * @param {{rgb: Uint8Array, width: number, height: number, workW?: number, workH?: number, resizeMs?: number}} image
 *   원본 sRGB(3채널). workW·workH가 있으면 rgb는 이미 작업 크기로 줄인 것(image.reduceToWork)이고
 *   width·height는 원본 크기다(32열 image_w·image_h). 이때는 다시 줄이지 않고 resizeMs를 축소 시간으로 쓴다.
 * @param {{backend: object, runModel: Function, inputHW: [number, number], meta?: object}} deps
 *   meta: 후처리(Rust)가 32열 기록에 넣을 값(파일 이름·해시·모델 해시·스레드 수 등)
 * 돌려주는 값의 qcFlags·record32는 후처리 구현이 QC를 계산할 때만 채워진다(아니면 null).
 */
export async function analyzeRgb(image, { backend, runModel, inputHW, meta = {}, now = () => performance.now(), yieldFn = defaultYield }) {
  const { rgb, width, height } = image;
  const [inH, inW] = inputHW;
  const pre = image.workW > 0 && image.workH > 0;
  if (pre && rgb.length !== image.workW * image.workH * 3) throw new RangeError('rgb length must be workW*workH*3');
  const t0 = now();
  const [tw, th] = pre ? [image.workW, image.workH] : workSize(width, height);
  const work = pre || (tw === width && th === height) ? rgb : backend.resizeAreaInt(rgb, width, height, tw, th);
  const t1 = now();
  const resizeMs = pre ? (image.resizeMs ?? 0) : t1 - t0;
  const x = backend.preprocess(work, tw, th, inH, inW);
  const t2 = now();
  const logits = await runModel(x, inH, inW);
  const t3 = now();
  // 추론과 후처리 사이에 이벤트 루프에 한 번 양보해 긴 작업 하나로 묶이지 않게 한다(양보 시간은 기록에서 뺀다)
  await yieldFn();
  const t3b = now();
  let masks, quant, qcFlags = null, record32 = null;
  if (typeof backend.analyzeUnet === 'function') {
    ({ masks, quant, qcFlags = null, record32 = null } = backend.analyzeUnet(logits, inH, inW, work, tw, th, {
      image_w: width,
      image_h: height,
      preprocess_ms: round3(t2 - t1),
      ort_infer_ms: round3(t3 - t2),
      decode_resize_ms: round3(resizeMs),
      ...meta,
    }));
  } else {
    masks = backend.decode(logits, inH, inW, th, tw);
    quant = backend.quantify(masks.leaf, masks.lo, masks.mid, masks.hi, tw, th);
  }
  const t4 = now();
  const waited = t3b - t3;
  return {
    work,
    workW: tw,
    workH: th,
    masks,
    quant,
    qcFlags,
    record32,
    timings: {
      resize_ms: resizeMs,
      preprocess_ms: t2 - t1,
      ort_infer_ms: t3 - t2,
      postprocess_ms: t4 - t3b,
      // Python analyze_ms와 같은 범위(작업 크기 축소 제외)
      analyze_ms: t4 - t1 - waited,
      total_ms: resizeMs + (t4 - t1 - waited),
    },
  };
}
