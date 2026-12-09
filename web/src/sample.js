// 내장 합성 샘플 잎(외부 파일·사진 없이 흐름을 시험하는 용도). 코드로 그리며 실제 사진이 아니다.
// 종이 배경 위 타원 잎 한 장, 잎맥, 갈색 점 몇 개, 약한 잡음. 시드가 고정이라 매번 같은 픽셀이 나온다.

import { sha256Hex } from './engine.js';

export const SAMPLE_NAME = 'synthetic_sample_leaf_v1.png';
export const SAMPLE_W = 1200;
export const SAMPLE_H = 900;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 돌려주는 값: { rgb, width, height, name, sha256, synthetic: true } (decodeImageFile과 같은 모양) */
export async function makeSampleLeaf(seed = 20261209) {
  const w = SAMPLE_W, h = SAMPLE_H;
  const rnd = mulberry32(seed);
  const rgb = new Uint8Array(w * h * 3);
  const cx = w * 0.5, cy = h * 0.52, rx = w * 0.3, ry = h * 0.38;
  const spots = Array.from({ length: 7 }, () => ({
    x: cx + (rnd() - 0.5) * rx * 1.1, y: cy + (rnd() - 0.5) * ry * 1.1, r: 10 + rnd() * 26,
  }));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / rx, dy = (y - cy) / ry;
      const inLeaf = dx * dx + dy * dy <= 1;
      let r = 222, g = 224, b = 216; // 종이
      if (inLeaf) {
        r = 62; g = 128; b = 58; // 잎
        const vein = Math.abs(x - cx) < 2.5 || Math.abs((y - cy) - 0.6 * Math.abs(x - cx)) < 1.5;
        if (vein) { r = 110; g = 160; b = 95; }
        for (const s of spots) {
          const d = Math.hypot(x - s.x, y - s.y);
          if (d < s.r) { r = 118; g = 82; b = 42; } else if (d < s.r + 4) { r = 150; g = 140; b = 60; }
        }
      }
      const n = (rnd() - 0.5) * 10;
      const i = (y * w + x) * 3;
      rgb[i] = Math.max(0, Math.min(255, Math.round(r + n)));
      rgb[i + 1] = Math.max(0, Math.min(255, Math.round(g + n)));
      rgb[i + 2] = Math.max(0, Math.min(255, Math.round(b + n)));
    }
  }
  const sha256 = await sha256Hex(rgb);
  return { rgb, width: w, height: h, name: SAMPLE_NAME, sha256, synthetic: true };
}
