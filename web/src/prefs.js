// 화면 설정 기억(localStorage). 보기 방식·병반 진하기·잎 윤곽선 세 가지만 다룬다.
// 다크 모드는 theme.js가 따로 저장한다. 사진·픽셀(RGB)·마스크·결과 값은 어떤 경우에도 넣지 않는다.
export const PREF_KEY = 'leaftrace.view';
export const PREF_MODES = Object.freeze(['overlay', 'split', 'mask', 'xray']);

/** 저장된 글을 읽어 허용한 키·값만 돌려준다(그 밖의 키는 버린다). */
export function parsePrefs(text) {
  let p;
  try { p = JSON.parse(text || '{}'); } catch { p = null; }
  if (!p || typeof p !== 'object') return {};
  const out = {};
  if (PREF_MODES.includes(p.mode)) out.mode = p.mode;
  if (Number.isInteger(p.alpha) && p.alpha >= 0 && p.alpha <= 100) out.alpha = p.alpha;
  if (typeof p.outline === 'boolean') out.outline = p.outline;
  return out;
}

/** 저장할 글. 넘겨받은 객체에 다른 값이 섞여 있어도 세 키만 남긴다. */
export function serializePrefs(p) {
  return JSON.stringify(parsePrefs(JSON.stringify({ mode: p.mode, alpha: p.alpha, outline: p.outline })));
}
