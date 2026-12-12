// LeafTrace 웹 측정 파이프라인(순수 계산, DOM 없음).
//
// Python 기준 구현과 같은 식을 쓴다.
// - resizeAreaInt / workSize: src/leaftrace/core/int_area.py
// - preprocess / softmax / decodeMasks: src/leaftrace/unet/ort_runner.py
// - quantifyMasks / gradeFromRatio: src/leaftrace/core/quantify.py, core/types.py
// float32 연산은 Math.fround로 단계마다 맞춘다. 상수는 src/leaftrace/constants.py와 같아야 한다
// (tests/test_web_parity.py가 확인한다).

export const WORK_LONG_SIDE_PX = 1024;
export const MIN_SHORT_SIDE_PX = 64;
export const MAX_LONG_SIDE_PX = 8192;
export const MIN_LEAF_AREA_RATIO = 0.01;
export const GRADE_EDGES = [1.0, 5.0, 15.0, 30.0];
export const GRADE_LABELS = ['G0', 'G1', 'G2', 'G3', 'G4'];
export const UNET_INPUT_SIZE = 256;
export const UNET_SIZE_MULTIPLE = 32;
export const NUM_CLASSES = 3;
export const LESION_LO_THR = 0.65;
export const LESION_HI_THR = 0.35;
export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

const f32 = Math.fround;

/** 긴 변이 limit 이하가 되도록 정수 반올림한 작업 크기. int_area.work_size와 같은 식. */
export function workSize(width, height, limit = WORK_LONG_SIDE_PX) {
  if (!(width > 0 && height > 0 && limit > 0)) {
    throw new RangeError(`Dimensions and limit must be positive: (${width}, ${height}, ${limit})`);
  }
  const longSide = Math.max(width, height);
  if (longSide <= limit) return [width, height];
  const newW = Math.max(1, Math.floor((2 * width * limit + longSide) / (2 * longSide)));
  const newH = Math.max(1, Math.floor((2 * height * limit + longSide) / (2 * longSide)));
  return [newW, newH];
}

/** 이미지 크기 검사. Python decode_bytes_srgb와 같은 오류 코드를 돌려준다(통과면 null). */
export function checkImageBounds(width, height) {
  if (Math.min(width, height) < MIN_SHORT_SIDE_PX) return 'ERR_IMAGE_TOO_SMALL';
  if (Math.max(width, height) > MAX_LONG_SIDE_PX) return 'ERR_IMAGE_TOO_LARGE';
  return null;
}

// 정수 면적 축소용 1축 구간 가중치.
// rust/lt_core/src/int_area.rs의 weights()와 같은 식:
// F(j+1)-F(j)를 전개해 중간 행(q0..q1-1)은 outLen, q0은 -r0, q1(<inLen)은 +r1을 더한다.
function axisWeights(inLen, outLen) {
  const q0 = new Int32Array(outLen);
  const q1 = new Int32Array(outLen);
  const r0 = new Int32Array(outLen);
  const r1 = new Int32Array(outLen);
  for (let j = 0; j < outLen; j++) {
    const p0 = j * inLen;
    const p1 = (j + 1) * inLen;
    const a = Math.floor(p0 / outLen);
    const b = Math.floor(p1 / outLen);
    q0[j] = a;
    q1[j] = b;
    r0[j] = p0 - a * outLen;
    r1[j] = p1 - b * outLen;
  }
  return { q0, q1, r0, r1 };
}

/**
 * (H, W, 3) uint8 RGB를 정수 면적 적분으로 축소한다. int_area.resize_area_int와 비트 단위로 같다.
 * 출력 행마다 1행 누적 버퍼(srcW*3)만 써 큰 사진에서도 중간 메모리가 수백 KB에 머문다.
 * @param {Uint8Array|Uint8ClampedArray} rgb 길이 srcW*srcH*3
 */
export function resizeAreaInt(rgb, srcW, srcH, width, height) {
  if (rgb.length !== srcW * srcH * 3) throw new RangeError('rgb length must be srcW*srcH*3');
  if (!(width > 0 && width <= srcW && height > 0 && height <= srcH)) {
    throw new RangeError(`Target size (${width}, ${height}) must be positive and <= (${srcW}, ${srcH})`);
  }
  if (width === srcW && height === srcH) return Uint8Array.from(rgb);
  const lanes = srcW * 3;
  const denom = srcW * srcH;
  const half = Math.floor(denom / 2);
  const out = new Uint8Array(width * height * 3);
  const acc = new Float64Array(lanes);
  const cols = axisWeights(srcW, width);
  for (let y = 0; y < height; y++) {
    const p0 = y * srcH;
    const p1 = (y + 1) * srcH;
    const y0 = Math.floor(p0 / height);
    const y1 = Math.floor(p1 / height);
    const r0 = p0 - y0 * height;
    const r1 = p1 - y1 * height;
    acc.fill(0);
    for (let i = y0; i < y1; i++) {
      const off = i * lanes;
      for (let k = 0; k < lanes; k++) acc[k] += height * rgb[off + k];
    }
    if (r0 !== 0) {
      const off = y0 * lanes;
      for (let k = 0; k < lanes; k++) acc[k] -= r0 * rgb[off + k];
    }
    if (r1 !== 0 && y1 < srcH) {
      const off = y1 * lanes;
      for (let k = 0; k < lanes; k++) acc[k] += r1 * rgb[off + k];
    }
    const rowBase = y * width * 3;
    for (let x = 0; x < width; x++) {
      const c0 = cols.q0[x];
      const c1 = cols.q1[x];
      const s0 = cols.r0[x];
      const s1 = cols.r1[x];
      const dstOff = rowBase + x * 3;
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let i = c0; i < c1; i++) v += width * acc[i * 3 + c];
        if (s0 !== 0) v -= s0 * acc[c0 * 3 + c];
        if (s1 !== 0 && c1 < srcW) v += s1 * acc[c1 * 3 + c];
        out[dstOff + c] = Math.floor((v + half) / denom);
      }
    }
  }
  return out;
}

// cv2 INTER_LINEAR의 표본 위치·가중치(가장자리 고정 포함)
function linearTaps(srcLen, dstLen) {
  const scale = 1 / (dstLen / srcLen);
  const idx = new Int32Array(dstLen);
  const frac = new Float32Array(dstLen);
  for (let d = 0; d < dstLen; d++) {
    let fx = f32((d + 0.5) * scale - 0.5);
    let sx = Math.floor(fx);
    fx = f32(fx - sx);
    if (sx < 0) { fx = 0; sx = 0; }
    if (sx >= srcLen - 1) { fx = 0; sx = srcLen - 1; }
    idx[d] = sx;
    frac[d] = fx;
  }
  return { idx, frac };
}

/** uint8 RGB 쌍선형 확대(cv2.resize INTER_LINEAR 고정소수점 경로). Python과 화소당 ±1 이내. */
export function resizeBilinearU8(rgb, srcW, srcH, width, height) {
  const tx = linearTaps(srcW, width);
  const ty = linearTaps(srcH, height);
  const ax0 = new Int32Array(width), ax1 = new Int32Array(width);
  for (let x = 0; x < width; x++) {
    ax0[x] = Math.round(f32(1 - tx.frac[x]) * 2048);
    ax1[x] = Math.round(tx.frac[x] * 2048);
  }
  const hrow = (y) => {
    const row = new Int32Array(width * 3);
    const off = y * srcW * 3;
    for (let x = 0; x < width; x++) {
      const s0 = tx.idx[x];
      const s1 = Math.min(s0 + 1, srcW - 1);
      for (let c = 0; c < 3; c++) {
        row[x * 3 + c] = rgb[off + s0 * 3 + c] * ax0[x] + rgb[off + s1 * 3 + c] * ax1[x];
      }
    }
    return row;
  };
  const out = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    const s0 = ty.idx[y];
    const s1 = Math.min(s0 + 1, srcH - 1);
    const b0 = Math.round(f32(1 - ty.frac[y]) * 2048);
    const b1 = Math.round(ty.frac[y] * 2048);
    const r0 = hrow(s0), r1 = hrow(s1);
    for (let i = 0; i < width * 3; i++) {
      const v = (((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2) >> 2;
      out[y * width * 3 + i] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  return out;
}

/**
 * 입력 비율을 맞추는 가장 작은 캔버스와 원본 위치. core/letterbox.letterbox_box와 같다.
 * (docs/DECISIONS/SPEC-unet-preprocess.md)
 */
export function letterboxBox(height, width, outH, outW) {
  if (!(height > 0 && width > 0 && outH > 0 && outW > 0)) throw new RangeError('letterbox sizes must be positive');
  let padH, padW;
  if (width * outH > height * outW) {
    padW = width;
    padH = Math.ceil((width * outH) / outW);
  } else {
    padH = height;
    padW = Math.ceil((height * outW) / outH);
  }
  return {
    padH, padW, top: Math.floor((padH - height) / 2), left: Math.floor((padW - width) / 2), height, width,
    identity: padH === height && padW === width,
  };
}

/** 가장 바깥 테두리 픽셀의 채널별 아래쪽 중앙값. core/letterbox.border_fill과 같다. */
export function borderFill(rgb, w, h) {
  const idx = [];
  if (h <= 2 || w <= 2) {
    for (let i = 0; i < w * h; i++) idx.push(i);
  } else {
    for (let x = 0; x < w; x++) idx.push(x);
    for (let x = 0; x < w; x++) idx.push((h - 1) * w + x);
    for (let y = 1; y < h - 1; y++) idx.push(y * w);
    for (let y = 1; y < h - 1; y++) idx.push(y * w + w - 1);
  }
  const fill = [];
  for (let c = 0; c < 3; c++) {
    const v = Uint8Array.from(idx, (i) => rgb[i * 3 + c]).sort();
    fill.push(v[Math.floor((v.length - 1) / 2)]);
  }
  return fill;
}

/** 비율이 다르면 테두리 색으로 여백을 채운 캔버스를 만든다. 돌려주는 값: { rgb, w, h, box } */
export function letterboxRgb(rgb, w, h, outH, outW) {
  const box = letterboxBox(h, w, outH, outW);
  if (box.identity) return { rgb, w, h, box };
  const fill = borderFill(rgb, w, h);
  const out = new Uint8Array(box.padW * box.padH * 3);
  for (let i = 0; i < box.padW * box.padH; i++) {
    out[i * 3] = fill[0]; out[i * 3 + 1] = fill[1]; out[i * 3 + 2] = fill[2];
  }
  for (let y = 0; y < h; y++) {
    out.set(rgb.subarray(y * w * 3, (y + 1) * w * 3), ((y + box.top) * box.padW + box.left) * 3);
  }
  return { rgb: out, w: box.padW, h: box.padH, box };
}

/**
 * 작업 이미지를 U-Net 입력(1, 3, H, W) float32 NCHW로 바꾼다. ort_runner.preprocess_unet_rgb와 같다.
 * 비율이 다르면 먼저 여백을 채우고(letterboxRgb), 축소는 정수 면적 적분, 확대는 쌍선형.
 */
export function preprocess(rgb, srcW, srcH, outH = UNET_INPUT_SIZE, outW = outH) {
  const lb = letterboxRgb(rgb, srcW, srcH, outH, outW);
  const resized = outW <= lb.w && outH <= lb.h
    ? resizeAreaInt(lb.rgb, lb.w, lb.h, outW, outH)
    : resizeBilinearU8(lb.rgb, lb.w, lb.h, outW, outH);
  const hw = outH * outW;
  const out = new Float32Array(3 * hw);
  const mean = IMAGENET_MEAN.map(f32);
  const std = IMAGENET_STD.map(f32);
  for (let i = 0; i < hw; i++) {
    for (let c = 0; c < 3; c++) {
      const x = f32(resized[i * 3 + c] / 255);
      out[c * hw + i] = f32(f32(x - mean[c]) / std[c]);
    }
  }
  return out;
}

/** (C, H, W) float32 logits의 채널 softmax. ort_runner.softmax_logits와 같은 순서로 계산한다. */
export function softmax(logits, h, w, classes = NUM_CLASSES) {
  const hw = h * w;
  if (logits.length !== classes * hw) throw new RangeError('logits length mismatch');
  const out = new Float32Array(classes * hw);
  const e = new Float64Array(classes);
  for (let i = 0; i < hw; i++) {
    let m = logits[i];
    for (let c = 1; c < classes; c++) m = Math.max(m, logits[c * hw + i]);
    let sum = 0;
    for (let c = 0; c < classes; c++) {
      e[c] = f32(Math.exp(f32(logits[c * hw + i] - m)));
      sum = c === 0 ? e[c] : f32(sum + e[c]);
    }
    for (let c = 0; c < classes; c++) out[c * hw + i] = f32(e[c] / sum);
  }
  return out;
}

/**
 * float32 한 채널 쌍선형 크기 변경(cv2 INTER_LINEAR float 경로).
 * crop을 주면 width×height 캔버스로 키운 결과에서 그 영역만 계산해 돌려준다.
 */
export function resizeBilinearF32(src, srcW, srcH, width, height, crop = null) {
  const cx = linearTaps(srcW, width);
  const cy = linearTaps(srcH, height);
  const c = crop || { top: 0, left: 0, height, width };
  const tx = { idx: cx.idx.subarray(c.left, c.left + c.width), frac: cx.frac.subarray(c.left, c.left + c.width) };
  const ty = { idx: cy.idx.subarray(c.top, c.top + c.height), frac: cy.frac.subarray(c.top, c.top + c.height) };
  width = c.width;
  height = c.height;
  const a0 = new Float32Array(width), a1 = new Float32Array(width);
  for (let x = 0; x < width; x++) { a0[x] = f32(1 - tx.frac[x]); a1[x] = tx.frac[x]; }
  const rows = new Map();
  const hrow = (y) => {
    let row = rows.get(y);
    if (row) return row;
    row = new Float32Array(width);
    const off = y * srcW;
    for (let x = 0; x < width; x++) {
      const s0 = tx.idx[x];
      const s1 = Math.min(s0 + 1, srcW - 1);
      row[x] = f32(f32(src[off + s0] * a0[x]) + f32(src[off + s1] * a1[x]));
    }
    rows.set(y, row);
    if (rows.size > 4) rows.delete(rows.keys().next().value);
    return row;
  };
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const s0 = ty.idx[y];
    const s1 = Math.min(s0 + 1, srcH - 1);
    const b0 = f32(1 - ty.frac[y]);
    const b1 = ty.frac[y];
    const r0 = hrow(s0), r1 = hrow(s1);
    for (let x = 0; x < width; x++) out[y * width + x] = f32(f32(b0 * r0[x]) + f32(b1 * r1[x]));
  }
  return out;
}

/**
 * 확률 맵을 작업 크기로 올리고 잎·병반 마스크를 만든다. ort_runner.decode_unet_masks와 같다.
 * 전처리에서 여백을 채웠으면 여백 캔버스 크기로 올린 뒤 원래 영역만 잘라 쓴다(upsample_probs).
 * 마스크는 0/1 Uint8Array(길이 outW*outH). lo ⊆ mid ⊆ hi ⊆ leaf.
 */
export function decodeMasks(probs, inH, inW, outH, outW, {
  lesionLoThr = LESION_LO_THR,
  lesionHiThr = LESION_HI_THR,
} = {}) {
  if (!(outH > 0 && outW > 0)) throw new RangeError('outH/outW must be positive');
  if (!(lesionHiThr >= 0 && lesionHiThr <= lesionLoThr && lesionLoThr <= 1)) {
    throw new RangeError('Expected 0 <= lesionHiThr <= lesionLoThr <= 1');
  }
  // Python(numpy)과 Rust는 float32 확률을 float32 임계값과 비교한다. f32(0.65) < 0.65(double)라서
  // 그대로 두면 확률이 정확히 f32(0.65)인 화소가 JS에서만 빠진다.
  const loThr = f32(lesionLoThr), hiThr = f32(lesionHiThr);
  const inHW = inH * inW;
  const n = outH * outW;
  const same = inH === outH && inW === outW;
  const box = same ? null : letterboxBox(outH, outW, inH, inW);
  const ch = [];
  for (let c = 0; c < NUM_CLASSES; c++) {
    const plane = probs.subarray(c * inHW, (c + 1) * inHW);
    ch.push(same ? plane : resizeBilinearF32(plane, inW, inH, box.padW, box.padH, box));
  }
  const leaf = new Uint8Array(n), lo = new Uint8Array(n), mid = new Uint8Array(n), hi = new Uint8Array(n);
  const confidence = new Float32Array(n);
  const lesionProb = new Uint8Array(n);
  const [p0, p1, p2] = ch;
  for (let i = 0; i < n; i++) {
    let pred = 0, best = p0[i];
    if (p1[i] > best) { pred = 1; best = p1[i]; }
    if (p2[i] > best) { pred = 2; best = p2[i]; }
    const isLeaf = pred === 1 || pred === 2;
    const pl = p2[i];
    leaf[i] = isLeaf ? 1 : 0;
    mid[i] = pred === 2 ? 1 : 0;
    lo[i] = pred === 2 && pl >= loThr ? 1 : 0;
    hi[i] = isLeaf && (pred === 2 || pl >= hiThr) ? 1 : 0;
    confidence[i] = Math.min(1, Math.max(0, best));
    lesionProb[i] = Math.round(Math.min(1, Math.max(0, pl)) * 255);
  }
  return { leaf, lo, mid, hi, confidence, lesionProb };
}

/** 8-연결 성분 수(배경 제외). cv2.connectedComponents(connectivity=8) - 1과 같다. */
export function countComponents8(mask, w, h) {
  const parent = new Int32Array(w * h).fill(-1);
  const find = (a) => {
    while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; }
    return a;
  };
  const union = (a, b) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      parent[i] = i;
      if (x > 0 && mask[i - 1]) union(i, i - 1);
      if (y > 0) {
        const up = i - w;
        if (mask[up]) union(i, up);
        if (x > 0 && mask[up - 1]) union(i, up - 1);
        if (x < w - 1 && mask[up + 1]) union(i, up + 1);
      }
    }
  }
  let count = 0;
  for (let i = 0; i < w * h; i++) if (parent[i] === i) count++;
  return count;
}

/** Python round(x, 6)와 같은 반올림(정확한 이진값 기준, 동점은 짝수 쪽). */
export function roundPy6(x) {
  const fixed = Number(x.toFixed(6));
  const exact = x.toFixed(100);
  const dot = exact.indexOf('.');
  const tail = exact.slice(dot + 7);
  if (/^50*$/.test(tail)) {
    // 정확히 가운데: 6번째 자리가 짝수가 되도록
    const down = Number(exact.slice(0, dot + 7));
    const lastDigit = Number(exact[dot + 6]);
    return lastDigit % 2 === 0 ? down : fixed;
  }
  return fixed;
}

/** 병반 면적 비율(%)을 내부 등급 G0~G4로. 진단 등급이 아니다. */
export function gradeFromRatio(ratioPct) {
  if (ratioPct === null || ratioPct === undefined) return null;
  for (let i = 0; i < GRADE_EDGES.length; i++) if (ratioPct < GRADE_EDGES[i]) return GRADE_LABELS[i];
  return GRADE_LABELS[GRADE_LABELS.length - 1];
}

/** 잎 면적, 병반 비율 범위, 병반 수, 내부 등급. quantify.quantify_masks와 같다. */
export function quantifyMasks(leaf, lo, mid, hi, w, h) {
  const n = w * h;
  let leafPx = 0;
  for (let i = 0; i < n; i++) leafPx += leaf[i];
  if (leafPx === 0 || leafPx < MIN_LEAF_AREA_RATIO * (h * w)) {
    return {
      status: 'no_leaf', leaf_px: leafPx, lesion_px: 0, ratio_pct: null, ratio_lo: null,
      ratio_hi: null, lesion_count: 0, grade: null, grade_ambig: false,
    };
  }
  const effMid = new Uint8Array(n);
  let pxLo = 0, pxMid = 0, pxHi = 0;
  for (let i = 0; i < n; i++) {
    const eh = hi[i] & leaf[i];
    const em = mid[i] & eh;
    const el = lo[i] & em;
    effMid[i] = em;
    pxLo += el; pxMid += em; pxHi += eh;
  }
  const ratio = (px) => roundPy6((100.0 * px) / leafPx);
  const ratioLo = ratio(pxLo), ratioMid = ratio(pxMid), ratioHi = ratio(pxHi);
  return {
    status: 'ok',
    leaf_px: leafPx,
    lesion_px: pxMid,
    ratio_pct: ratioMid,
    ratio_lo: ratioLo,
    ratio_hi: ratioHi,
    lesion_count: countComponents8(effMid, w, h),
    grade: gradeFromRatio(ratioMid),
    grade_ambig: gradeFromRatio(ratioLo) !== gradeFromRatio(ratioHi),
  };
}

/**
 * X-Ray 탐색용: 재추론 없이 저장된 병반 확률(0~255 또는 0~1)에 임의 기준 확률을 적용해
 * 잎 대비 병반 면적 비율(%)과 구간(G0~G4)을 즉시 계산한다.
 * 정본 계측(quantifyMasks)을 바꾸지 않는 탐색 보조 계산이다.
 */
export function thresholdLesionStats(leaf, lesionProb, thr) {
  const n = leaf.length;
  const clamped = Math.min(1, Math.max(0, thr));
  const isFloat = lesionProb instanceof Float32Array;
  const thrByte = Math.ceil(clamped * 255 - 1e-9);
  let leafPx = 0;
  let lesionPx = 0;
  for (let i = 0; i < n; i++) {
    if (!leaf[i]) continue;
    leafPx++;
    if (lesionProb && (isFloat ? lesionProb[i] >= clamped : lesionProb[i] >= thrByte)) {
      lesionPx++;
    }
  }
  if (leafPx === 0 || leafPx < MIN_LEAF_AREA_RATIO * n) {
    return { leafPx, lesionPx: 0, ratioPct: null, grade: null };
  }
  const ratioPct = roundPy6((100.0 * lesionPx) / leafPx);
  return { leafPx, lesionPx, ratioPct, grade: gradeFromRatio(ratioPct) };
}

/** 잎 영역 평균 신뢰도(잎이 없으면 전체 평균). */
export function meanConfidence(confidence, leaf) {
  let s = 0, n = 0, sAll = 0;
  for (let i = 0; i < confidence.length; i++) {
    sAll += confidence[i];
    if (leaf[i]) { s += confidence[i]; n++; }
  }
  return n > 0 ? s / n : sAll / confidence.length;
}
