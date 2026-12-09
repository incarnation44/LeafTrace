// 비진단(NON_DIAGNOSTIC_V1) 문구 검사 공용 목록. 단위 시험(m3.test.mjs)과 브라우저 출력 검사가 함께 쓴다.
// 병명·원인체, 병해충, 약제·처방, 진단·심각도 판정 단어를 화면·리포트·내보내기 어디에도 쓰지 않는다.

export const FORBIDDEN = [
  // 병명·원인체(한/영)
  '세균성', '곰팡이병', '역병', '겹둥근무늬', '점무늬병', '잎곰팡이', '흰가루', '탄저', '시들음', '모자이크병', '바이러스병',
  'blight', 'septoria', 'bacterial spot', 'leaf mold', 'mosaic virus', 'target spot', 'powdery mildew', 'early blight', 'late blight',
  // 병해충
  '병해충', '해충', '진딧물', '응애', '총채벌레', '가루이',
  // 약제·처방
  '농약', '살균제', '살충제', '약제', '살포', '처방', 'fungicide', 'pesticide', 'treatment plan',
  // 진단·심각도 판정
  '진단 결과', '진단합니다', '감염', '발병', '중증', '경증', '위중', '심각합니다', '병이 있습니다', '병입니다',
];

// "하지 않는다"고 밝히는 부정 고지문만 예외로 둔다.
export const ALLOWED = [
  '병명을 알려 주거나 방제 방법을 권하지 않습니다',
  '병의 심각도 판정이 아닙니다',
  '진단 등급이 아니다',
  '진단 도구가 아닙니다',
  '비진단',
  'non_diagnostic',
];

/** 금지어 목록 [{ word }]. '방제'·'진단'은 부정 고지문(ALLOWED) 밖에서 나오면 금지. */
export function scanText(text) {
  let t = String(text).toLowerCase();
  for (const ok of ALLOWED) t = t.split(ok.toLowerCase()).join(' ');
  const hits = FORBIDDEN.filter((w) => t.includes(w.toLowerCase()));
  for (const w of ['방제', '진단']) if (t.includes(w)) hits.push(w);
  return hits;
}
