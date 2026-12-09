// 분석 뷰 확대·이동 계산(DOM 없음). view = { scale, x, y }: 화면 좌표 = 내용 좌표 × scale + (x, y).

export const ZOOM_MIN = 1;
export const ZOOM_MAX = 8;

/** 이동 범위를 내용 밖으로 나가지 않게 자른다(w, h = 보이는 영역 크기). */
export function clampView(view, w, h) {
  const scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.scale));
  const clamp = (v, lo) => Math.min(0, Math.max(lo, v));
  return { scale, x: clamp(view.x, w - w * scale), y: clamp(view.y, h - h * scale) };
}

/** (cx, cy) 화면 점 아래 내용이 그대로 있도록 factor배 확대·축소. */
export function zoomAt(view, factor, cx, cy, w, h) {
  const scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.scale * factor));
  const k = scale / view.scale;
  return clampView({ scale, x: cx - (cx - view.x) * k, y: cy - (cy - view.y) * k }, w, h);
}

export function panBy(view, dx, dy, w, h) {
  return clampView({ ...view, x: view.x + dx, y: view.y + dy }, w, h);
}
