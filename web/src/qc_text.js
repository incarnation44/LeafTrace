// 품질 점검(QC) 9종 화면 문구. 촬영 품질만 말하고 잎 상태를 판정하지 않는다.
// level: 'warn' = 주의(값은 그대로 기록), 'exclude' = 기록 제외 권장(표시만, 값은 바꾸지 않음),
//        'note' = 참고, 'na' = 해당 없음.
// GATE_ZEROED는 규칙 엔진(lt_analyze)만 낸다. 켜지면 '주의'로 보이고 요약 판정에도 들어간다.
// U-Net 경로는 게이트가 없어 꺼져 있으면 '해당 없음', 규칙 엔진 경로에서 꺼져 있으면 '통과'로 보인다.

export const QC_ORDER = Object.freeze([
  'BLUR', 'OVEREXP', 'LOW_CHROMA', 'SPECULAR', 'MULTI_LEAF',
  'BG_NONUNIFORM', 'LEAF_TOUCHES_BORDER', 'GRADE_AMBIG', 'GATE_ZEROED',
]);

export const QC_TEXT = Object.freeze({
  BLUR: { name: '초점', warn: '초점이 흐립니다', guide: '잎에 초점을 맞추고 흔들리지 않게 다시 찍기', level: 'warn' },
  OVEREXP: { name: '노출', warn: '밝게 날아간 부분이 많습니다', guide: '직사광선을 피해 그늘에서 찍기', level: 'warn' },
  LOW_CHROMA: { name: '색', warn: '색이 옅게 찍혔습니다', guide: '색 보정 필터를 끄고 자연광에서 찍기', level: 'warn' },
  SPECULAR: { name: '반사광', warn: '반사광이 많습니다', guide: '각도를 바꿔 반짝임 없애기', level: 'warn' },
  MULTI_LEAF: { name: '잎 수', warn: '잎이 여러 장 보입니다', guide: '잎 한 장만 화면에 담기', level: 'exclude' },
  BG_NONUNIFORM: { name: '배경', warn: '배경이 고르지 않습니다', guide: '단색 종이 위에 놓고 찍기', level: 'warn' },
  LEAF_TOUCHES_BORDER: { name: '가장자리', warn: '잎이 화면 가장자리에 닿습니다', guide: '잎 전체가 들어오게 조금 멀리서 찍기', level: 'exclude' },
  GRADE_AMBIG: { name: '구간 경계', warn: '면적 구간 경계 근처입니다', guide: '다시 찍지 않아도 됩니다. 범위를 함께 기록하세요', level: 'note' },
  GATE_ZEROED: {
    name: '게이트', warn: '약하고 흐린 병반 신호를 0으로 처리했습니다', guide: '사진에서 직접 확인하고 필요하면 다시 찍기', level: 'warn', onlyRule: true,
  },
});

/**
 * 화면에 그릴 QC 목록. flags가 null이면(JS 후처리) 모두 '꺼짐'.
 * rule = 규칙 엔진 결과인가(engine === 'wasm_rule'). 게이트 항목의 '통과'/'해당 없음'만 가른다.
 * 돌려주는 값: [{ flag, name, state: 'pass'|'warn'|'exclude'|'note'|'na'|'off', text, guide }]
 */
export function qcItems(flags, { rule = false } = {}) {
  return QC_ORDER.map((flag) => {
    const t = QC_TEXT[flag];
    if (flags === null || flags === undefined) return { flag, name: t.name, state: 'off', text: '점검 꺼짐', guide: '' };
    if (!flags.includes(flag)) {
      if (t.onlyRule && !rule) return { flag, name: t.name, state: 'na', text: '해당 없음', guide: '' };
      return { flag, name: t.name, state: 'pass', text: '통과', guide: '' };
    }
    return { flag, name: t.name, state: t.level, text: t.warn, guide: t.guide };
  });
}

/** 기록 판단 요약: 'ok' | 'warn' | 'exclude' | 'off'. */
export function qcVerdict(flags) {
  if (flags === null || flags === undefined) return 'off';
  const items = qcItems(flags);
  if (items.some((i) => i.state === 'exclude')) return 'exclude';
  if (items.some((i) => i.state === 'warn')) return 'warn';
  return 'ok';
}
