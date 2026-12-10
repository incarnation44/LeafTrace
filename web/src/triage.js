// 여러 장 계측 3단 자동 분류(Smart Triage). 새 모델 없이 기존 신호(QC, 병반 비율 범위, 평균 확신도)만 쓴다.
// auto = 자동 확정, review = 검토 필요, retake = 재촬영 권고. 잎 상태를 판정하지 않고 촬영·계측 품질만 나눈다.
// 임계값은 C3 5겹 OOF 95장으로 정했다(docs/evidence/v2/2026-12-10_phase1/triage_fit.json). 잠정값이다.

export const TRIAGE_RULES = Object.freeze({
  version: 'triage_v0_c3oof95',
  maxRangePp: 3.5, // ratio_hi - ratio_lo가 이보다 넓으면 검토
  minConfidence: 0.95, // 잎 영역 평균 확신도가 이보다 낮으면 검토
});

const RETAKE_FLAGS = new Set(['MULTI_LEAF', 'LEAF_TOUCHES_BORDER']);
const REVIEW_FLAGS = new Set(['BLUR', 'OVEREXP', 'LOW_CHROMA', 'SPECULAR', 'BG_NONUNIFORM', 'GATE_ZEROED', 'GRADE_AMBIG']);

export const TRIAGE_TEXT = Object.freeze({ auto: '자동 확정', review: '검토 필요', retake: '재촬영 권고' });

/**
 * 끝난 항목 하나를 나눈다. 끝나지 않은 항목은 null.
 * item: { status, quant, qcFlags, gate, mc, record32 }
 */
export function triageItem(item, rules = TRIAGE_RULES) {
  if (!item || item.status !== 'done') return item && item.status === 'error' ? 'retake' : null;
  const q = item.quant;
  if (!q || q.status !== 'ok') return 'retake';
  if (item.gate && item.gate.allow === false) return 'retake';
  const flags = item.qcFlags;
  if (Array.isArray(flags) && flags.some((f) => RETAKE_FLAGS.has(f))) return 'retake';
  // QC를 계산하지 않았거나(JS 후처리) 규칙 엔진 결과면 사람이 본다
  if (!Array.isArray(flags) || (item.record32 && item.record32.engine === 'wasm_rule')) return 'review';
  if (flags.some((f) => REVIEW_FLAGS.has(f))) return 'review';
  if (!(q.ratio_hi - q.ratio_lo <= rules.maxRangePp)) return 'review';
  if (typeof item.mc !== 'number' || item.mc < rules.minConfidence) return 'review';
  return 'auto';
}

/** { auto, review, retake } 개수. */
export function triageCounts(items, rules = TRIAGE_RULES) {
  const c = { auto: 0, review: 0, retake: 0 };
  for (const it of items) {
    const t = triageItem(it, rules);
    if (t) c[t] += 1;
  }
  return c;
}
