// 최근 계측 목록. 원본 크기 RGB(사진 한 장에 수십 MB)를 목록에 쌓지 않고
// 썸네일, 결과, 사진 메타데이터(이름, 크기, 해시)만 남긴다.
export const HISTORY_MAX = 8;

export function slimImage(image) {
  if (!image) return image;
  const { name, width, height, sha256 } = image;
  return { name, width, height, sha256 };
}

export function slimResult(result) {
  if (!result || !result.masks) return result;
  const { leaf, mid, lesionProb } = result.masks;
  const kept = lesionProb ? { leaf, mid, lesionProb } : { leaf, mid };
  const keys = Object.keys(result.masks);
  if (keys.length === Object.keys(kept).length && keys.every((k) => k in kept)) return result;
  return { ...result, masks: kept };
}

// list 맨 앞에 넣고 max개로 자른다. 넣은 항목(원본 RGB·미사용 마스크 없음)을 돌려준다.
export function pushHistory(list, entry, max = HISTORY_MAX) {
  const slim = { ...entry, image: slimImage(entry.image), result: slimResult(entry.result) };
  list.unshift(slim);
  if (list.length > max) list.length = max;
  return slim;
}
