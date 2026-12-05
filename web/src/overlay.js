// 작업 이미지 위에 잎·병반 영역을 칠한 RGBA 버퍼를 만든다.

export const COLORS = Object.freeze({
  leaf: [0, 200, 255],
  lesion: [255, 40, 160],
  outline: [255, 230, 0],
});

/**
 * @param {Uint8Array} rgb 작업 이미지(w*h*3)
 * @param {{leaf: Uint8Array, mid: Uint8Array}} masks
 * @param {'overlay'|'original'|'mask'} mode
 * @param {number} alpha 0~1, 병반 칠 진하기(잎은 그 0.35배)
 */
export function renderOverlay(rgb, masks, w, h, { mode = 'overlay', alpha = 0.55 } = {}) {
  const n = w * h;
  const out = new Uint8ClampedArray(n * 4);
  const a = Math.min(1, Math.max(0, alpha));
  const aLeaf = a * 0.35;
  const { leaf, mid } = masks;
  for (let i = 0; i < n; i++) {
    let r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
    if (mode === 'mask') {
      const c = mid[i] ? COLORS.lesion : leaf[i] ? [40, 140, 60] : [0, 0, 0];
      [r, g, b] = c;
    } else if (mode === 'overlay') {
      const c = mid[i] ? COLORS.lesion : leaf[i] ? COLORS.leaf : null;
      if (c) {
        const k = mid[i] ? a : aLeaf;
        r = r + (c[0] - r) * k;
        g = g + (c[1] - g) * k;
        b = b + (c[2] - b) * k;
      }
      if (leaf[i] && isEdge(leaf, i, w, h)) [r, g, b] = COLORS.outline;
    }
    out[i * 4] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = 255;
  }
  return out;
}

function isEdge(mask, i, w, h) {
  const x = i % w, y = (i - x) / w;
  if (x === 0 || y === 0 || x === w - 1 || y === h - 1) return true;
  return !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w];
}
