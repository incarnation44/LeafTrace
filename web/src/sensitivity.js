// X-Ray 기준 확률에 따른 병반 면적비 민감도. 재추론 없이 저장된 병반 확률로 계산하는 보기용 값이며
// 기록값(32열 ratio_pct)은 바꾸지 않는다. 기록값은 픽셀마다 세 분류(배경·잎·병반) 중 확률이 가장 큰
// 쪽을 고른 결과(argmax)라서, 병반 확률 50% 선으로 자른 값과 조금 다를 수 있다.

import { MIN_LEAF_AREA_RATIO, roundPy6, thresholdLesionStats } from './pipeline.js';

export const SENSITIVITY_THRESHOLDS = Object.freeze(Array.from({ length: 19 }, (_, i) => 5 + i * 5));

/** [{ thrPct, ratioPct|null }] (thrPct 5~95, 5 간격). Uint8Array 확률 맵은 256-bin 히스토그램 1회 순회로 계산한다. */
export function sensitivityCurve(leaf, lesionProb, thresholds = SENSITIVITY_THRESHOLDS) {
  if (lesionProb instanceof Float32Array) {
    return thresholds.map((thrPct) => ({ thrPct, ratioPct: thresholdLesionStats(leaf, lesionProb, thrPct / 100).ratioPct }));
  }
  const n = leaf.length;
  const hist = new Uint32Array(256);
  let leafPx = 0;
  if (lesionProb) {
    for (let i = 0; i < n; i++) {
      if (!leaf[i]) continue;
      leafPx++;
      hist[lesionProb[i]]++;
    }
    for (let b = 254; b >= 0; b--) hist[b] += hist[b + 1];
  } else {
    for (let i = 0; i < n; i++) if (leaf[i]) leafPx++;
  }
  if (leafPx === 0 || leafPx < MIN_LEAF_AREA_RATIO * n) {
    return thresholds.map((thrPct) => ({ thrPct, ratioPct: null }));
  }
  return thresholds.map((thrPct) => {
    const clamped = Math.min(1, Math.max(0, thrPct / 100));
    const thrByte = Math.ceil(clamped * 255 - 1e-9);
    const lesionPx = !lesionProb ? 0 : thrByte <= 0 ? hist[0] : thrByte > 255 ? 0 : hist[thrByte];
    return { thrPct, ratioPct: roundPy6((100.0 * lesionPx) / leafPx) };
  });
}

/** 세로축 최댓값(곡선과 기록값 중 큰 값, 최소 1). */
function scaleMax(pts, extra) {
  return Math.max(1, ...pts.map((c) => c.ratioPct), Number.isFinite(extra) ? extra : 0);
}

/** 면적비 r(%)의 세로 좌표. 기록값 가로선을 곡선과 같은 축에 그릴 때 쓴다. */
export function sparklineY(curve, r, height, pad = 2, extra = null) {
  const pts = curve.filter((c) => c.ratioPct !== null);
  const max = scaleMax(pts, extra);
  return Number((height - pad - (r / max) * (height - 2 * pad)).toFixed(1));
}

/** SVG path d(가로 = 기준 5~95%, 세로 = 0~최댓값 비율). 값이 없으면 빈 문자열. extra는 축에 함께 넣을 값(기록값). */
export function sparklinePath(curve, width, height, pad = 2, extra = null) {
  const pts = curve.filter((c) => c.ratioPct !== null);
  if (pts.length < 2) return '';
  const max = scaleMax(pts, extra);
  const x = (t) => pad + ((t - 5) / 90) * (width - 2 * pad);
  const y = (r) => height - pad - (r / max) * (height - 2 * pad);
  const f = (v) => Number(v.toFixed(1));
  return pts.map((c, i) => `${i ? 'L' : 'M'}${f(x(c.thrPct))} ${f(y(c.ratioPct))}`).join(' ');
}

/** 그래프 위 한 점의 좌표(현재 기준 표시용). */
export function sparklinePoint(curve, thrPct, width, height, pad = 2, extra = null) {
  const pts = curve.filter((c) => c.ratioPct !== null);
  if (!pts.length) return null;
  const max = scaleMax(pts, extra);
  const near = pts.reduce((a, b) => (Math.abs(b.thrPct - thrPct) < Math.abs(a.thrPct - thrPct) ? b : a));
  return {
    x: pad + ((thrPct - 5) / 90) * (width - 2 * pad),
    y: height - pad - (near.ratioPct / max) * (height - 2 * pad),
  };
}
