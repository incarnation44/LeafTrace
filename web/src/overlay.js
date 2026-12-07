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
  const [lr, lg, lb] = COLORS.leaf;
  const [sr, sg, sb] = COLORS.lesion;
  const [or, og, ob] = COLORS.outline;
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
        if (
          leaf[i]
          && (yEdge || x === 0 || x === w - 1 || !leaf[i - 1] || !leaf[i + 1] || !leaf[i - w] || !leaf[i + w])
        ) {
          r = or; g = og; b = ob;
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
