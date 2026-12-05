// 사진 한 장 측정. 모델 실행과 후처리 구현을 주입받아 Node 시험에서도 돌린다.

import { workSize } from './pipeline.js';

/**
 * @param {{rgb: Uint8Array, width: number, height: number}} image 원본 sRGB(3채널)
 * @param {{backend: object, runModel: Function, inputHW: [number, number]}} deps
 */
export async function analyzeRgb(image, { backend, runModel, inputHW, now = () => performance.now() }) {
  const { rgb, width, height } = image;
  const [inH, inW] = inputHW;
  const t0 = now();
  const [tw, th] = workSize(width, height);
  const work = tw === width && th === height ? rgb : backend.resizeAreaInt(rgb, width, height, tw, th);
  const t1 = now();
  const x = backend.preprocess(work, tw, th, inH, inW);
  const t2 = now();
  const logits = await runModel(x, inH, inW);
  const t3 = now();
  const masks = backend.decode(logits, inH, inW, th, tw);
  const quant = backend.quantify(masks.leaf, masks.lo, masks.mid, masks.hi, tw, th);
  const t4 = now();
  return {
    work,
    workW: tw,
    workH: th,
    masks,
    quant,
    timings: {
      resize_ms: t1 - t0,
      preprocess_ms: t2 - t1,
      ort_infer_ms: t3 - t2,
      postprocess_ms: t4 - t3,
      // Python analyze_ms와 같은 범위(작업 크기 축소 제외)
      analyze_ms: t4 - t1,
      total_ms: t4 - t0,
    },
  };
}
