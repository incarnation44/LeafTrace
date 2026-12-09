// X-Ray 기준 확률에 따른 병반 면적비 민감도. 재추론 없이 저장된 병반 확률로 계산하는 보기용 값이며
// 기록 정본(기준 50% = mid)은 바꾸지 않는다.

import { thresholdLesionStats } from './pipeline.js';

export const SENSITIVITY_THRESHOLDS = Object.freeze(Array.from({ length: 19 }, (_, i) => 5 + i * 5));

/** [{ thrPct, ratioPct|null }] (thrPct 5~95, 5 간격). */
export function sensitivityCurve(leaf, lesionProb, thresholds = SENSITIVITY_THRESHOLDS) {
  return thresholds.map((thrPct) => ({ thrPct, ratioPct: thresholdLesionStats(leaf, lesionProb, thrPct / 100).ratioPct }));
}

/** SVG path d(가로 = 기준 5~95%, 세로 = 0~최댓값 비율). 값이 없으면 빈 문자열. */
export function sparklinePath(curve, width, height, pad = 2) {
  const pts = curve.filter((c) => c.ratioPct !== null);
  if (pts.length < 2) return '';
  const max = Math.max(1, ...pts.map((c) => c.ratioPct));
  const x = (t) => pad + ((t - 5) / 90) * (width - 2 * pad);
  const y = (r) => height - pad - (r / max) * (height - 2 * pad);
  const f = (v) => Number(v.toFixed(1));
  return pts.map((c, i) => `${i ? 'L' : 'M'}${f(x(c.thrPct))} ${f(y(c.ratioPct))}`).join(' ');
}

/** 그래프 위 한 점의 좌표(현재 기준 표시용). */
export function sparklinePoint(curve, thrPct, width, height, pad = 2) {
  const pts = curve.filter((c) => c.ratioPct !== null);
  if (!pts.length) return null;
  const max = Math.max(1, ...pts.map((c) => c.ratioPct));
  const near = pts.reduce((a, b) => (Math.abs(b.thrPct - thrPct) < Math.abs(a.thrPct - thrPct) ? b : a));
  return {
    x: pad + ((thrPct - 5) / 90) * (width - 2 * pad),
    y: height - pad - (near.ratioPct / max) * (height - 2 * pad),
  };
}
