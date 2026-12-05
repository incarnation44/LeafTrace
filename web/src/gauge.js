// 면적 구간 게이지 위치 계산(DOM 없음). 구간 G0~G4를 같은 너비로 그리고 구간 안은 선형.

import { GRADE_EDGES } from './pipeline.js';

const STOPS = [0, ...GRADE_EDGES, 100];

/** 비율(%) → 게이지 위치(0~100%). */
export function ratioToGaugePct(ratio) {
  if (!Number.isFinite(ratio)) return null;
  const r = Math.min(100, Math.max(0, ratio));
  const n = STOPS.length - 1;
  for (let i = 0; i < n; i++) {
    const lo = STOPS[i], hi = STOPS[i + 1];
    if (r <= hi || i === n - 1) return ((i + (r - lo) / (hi - lo)) / n) * 100;
  }
  return 100;
}
