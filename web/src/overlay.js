// 작업 이미지 위에 잎·병반 영역 및 X-Ray 확률 히트맵을 칠한 RGBA 버퍼를 만든다.

export const COLORS = Object.freeze({
  leaf: [0, 200, 255],
  lesion: [255, 40, 160],
  outline: [255, 250, 215],
  xrayContour: [255, 255, 255],
});

// 겹쳐 보기 기본 병반 진하기(화면 슬라이더 기본값·인쇄 리포트·썸네일이 같이 쓴다)
export const DEFAULT_ALPHA = 0.6;
// 잎 윤곽선은 병반보다 눈에 덜 띄게 반투명으로 섞는다(1화소, 연한 아이보리)
export const OUTLINE_ALPHA = 0.45;
// 잎 영역 옅은 칠하기는 병반 진하기의 이 배율(병반 대비를 먼저 살린다)
const LEAF_TINT = 0.2;

// 색각 안전 연속 확률 히트맵(0.0 남색 → 0.3 청록 → 0.55 노랑 → 0.8 주황 → 1.0 자홍)
const HEAT_STOPS = [
  [0.00, 18, 30, 68],
  [0.25, 16, 130, 165],
  [0.50, 234, 210, 48],
  [0.75, 249, 115, 22],
  [1.00, 255, 36, 160],
];

const HEATMAP_LUT = (() => {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = HEAT_STOPS[0], s1 = HEAT_STOPS[HEAT_STOPS.length - 1];
    for (let j = 0; j < HEAT_STOPS.length - 1; j++) {
      if (t >= HEAT_STOPS[j][0] && t <= HEAT_STOPS[j + 1][0]) {
        s0 = HEAT_STOPS[j];
        s1 = HEAT_STOPS[j + 1];
        break;
      }
    }
    const span = s1[0] - s0[0] || 1;
    const f = (t - s0[0]) / span;
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
  }
  return lut;
})();

function probByteAt(lesionProb, mid, i, isFloat) {
  if (!lesionProb) return mid[i] ? 255 : 0;
  return isFloat ? Math.round(Math.min(1, Math.max(0, lesionProb[i])) * 255) : lesionProb[i];
}

/**
 * @param {Uint8Array} rgb 작업 이미지(w*h*3)
 * @param {{leaf: Uint8Array, mid: Uint8Array, lesionProb?: Uint8Array|Float32Array}} masks
 * @param {'overlay'|'original'|'mask'|'xray'} mode
 * @param {number} alpha 0~1, 병반 칠 진하기(잎은 그 0.2배)
 * @param {number} threshold 0~1, X-Ray 모드 실시간 경계 기준 확률
 * @param {boolean} outline 잎 윤곽선(반투명 1화소)을 그릴지
 */
export function renderOverlay(rgb, masks, w, h, {
  mode = 'overlay', alpha = DEFAULT_ALPHA, threshold = 0.5, outline = true,
} = {}) {
  const n = w * h;
  const out = new Uint8ClampedArray(n * 4);
  const a = Math.min(1, Math.max(0, alpha));
  const aLeaf = a * LEAF_TINT;
  const oa = outline ? OUTLINE_ALPHA : 0;
  const { leaf, mid, lesionProb } = masks;
  const [lr, lg, lb] = COLORS.leaf;
  const [sr, sg, sb] = COLORS.lesion;
  const [or, og, ob] = COLORS.outline;
  const [cr, cg, cb] = COLORS.xrayContour;
  const isXray = mode === 'xray';
  const isFloat = lesionProb instanceof Float32Array;
  const thrByte = Math.ceil(Math.min(1, Math.max(0, threshold)) * 255 - 1e-9);
  const xrayAlpha = Math.max(0.28, a);
  const isActive = (idx) => leaf[idx] && probByteAt(lesionProb, mid, idx, isFloat) >= thrByte;

  for (let y = 0, i = 0; y < h; y++) {
    const yEdge = y === 0 || y === h - 1;
    for (let x = 0; x < w; x++, i++) {
      const p3 = i * 3;
      const p4 = i * 4;
      let r = rgb[p3], g = rgb[p3 + 1], b = rgb[p3 + 2];
      if (mode === 'mask') {
        if (mid[i]) { r = sr; g = sg; b = sb; }
        else if (leaf[i]) { r = 40; g = 140; b = 60; }
        else { r = 0; g = 0; b = 0; }
      } else if (isXray) {
        if (!leaf[i]) {
          r *= 0.32; g *= 0.32; b *= 0.32;
        } else {
          const pb = probByteAt(lesionProb, mid, i, isFloat);
          const lutOff = pb * 3;
          const active = pb >= thrByte;
          const k = active ? Math.min(1, xrayAlpha + 0.18) : xrayAlpha * 0.72;
          r += (HEATMAP_LUT[lutOff] - r) * k;
          g += (HEATMAP_LUT[lutOff + 1] - g) * k;
          b += (HEATMAP_LUT[lutOff + 2] - b) * k;
          if (
            active
            && (yEdge || x === 0 || x === w - 1
              || !isActive(i - 1) || !isActive(i + 1) || !isActive(i - w) || !isActive(i + w))
          ) {
            r = cr; g = cg; b = cb;
          } else if (
            oa
            && (yEdge || x === 0 || x === w - 1
              || !leaf[i - 1] || !leaf[i + 1] || !leaf[i - w] || !leaf[i + w])
          ) {
            r += (or - r) * oa; g += (og - g) * oa; b += (ob - b) * oa;
          }
        }
      } else if (mode === 'overlay') {
        if (mid[i]) {
          r += (sr - r) * a;
          g += (sg - g) * a;
          b += (sb - b) * a;
        } else if (leaf[i]) {
          r += (lr - r) * aLeaf;
          g += (lg - g) * aLeaf;
          b += (lb - b) * aLeaf;
        }
        // 병반 칸은 윤곽선보다 병반 색을 먼저 보이게 둔다
        if (
          oa && leaf[i] && !mid[i]
          && (yEdge || x === 0 || x === w - 1 || !leaf[i - 1] || !leaf[i + 1] || !leaf[i - w] || !leaf[i + w])
        ) {
          r += (or - r) * oa; g += (og - g) * oa; b += (ob - b) * oa;
        }
      }
      out[p4] = r;
      out[p4 + 1] = g;
      out[p4 + 2] = b;
      out[p4 + 3] = 255;
    }
  }
  return out;
}
