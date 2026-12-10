// 여러 장 순차 계측(배치) 큐와 배치 표 도우미. DOM 없음(Node 시험 가능).
//
// - 한 장씩 차례로 계측하고, 장마다 이벤트 루프에 양보해 화면이 멈추지 않게 한다.
// - 항목에는 작은 결과(32열 기록·정량·QC·시간·96px 썸네일)와 파일 핸들만 남긴다. 원본·작업 RGB와 마스크는
//   남기지 않는다(사진 한 장에 수 MB). 표에서 행을 누르면 그 파일을 다시 계측해 보여 준다.
// - 한 장이 실패해도 나머지는 계속한다. cancel()은 다음 장부터 멈춘다.

import { qcVerdict } from './qc_text.js';
import { triageItem } from './triage.js';
import { toCsv } from './record.js';

export const BATCH_MAX = 50;

const defaultYield = () => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * @param {{ analyzeFile: (file: File, index: number) => Promise<{record32, quant, qcFlags, timings}>,
 *           onProgress?: (p: {done: number, total: number, current: string|null, item?: object}) => void,
 *           yieldFn?: () => Promise<void> }} opts
 */
export function createBatchQueue({ analyzeFile, onProgress = () => {}, yieldFn = defaultYield }) {
  let canceled = false;
  let running = false;
  let current = [];
  return {
    get running() { return running; },
    /** 진행 중에도 읽을 수 있는 항목 목록(표 갱신용). */
    get items() { return current; },
    cancel() { canceled = true; },
    async run(fileList) {
      const list = Array.from(fileList);
      if (list.length > BATCH_MAX) throw new RangeError(`한 번에 최대 ${BATCH_MAX}장까지 계측합니다(BATCH_MAX). 지금 ${list.length}장`);
      canceled = false;
      running = true;
      const items = list.map((file, idx) => ({
        idx, file, name: file.name, status: 'pending', record32: null, quant: null, qcFlags: null, ms: null, error: null,
      }));
      current = items;
      try {
        for (const item of items) {
          if (canceled) {
            item.status = 'canceled';
            continue;
          }
          onProgress({ done: item.idx, total: items.length, current: item.name });
          await yieldFn();
          item.status = 'running';
          try {
            const r = await analyzeFile(item.file, item.idx);
            item.record32 = r.record32;
            item.quant = r.quant;
            item.qcFlags = r.qcFlags ?? null;
            item.ms = r.timings?.total_ms ?? null;
            item.gate = r.gate ?? null;
            item.mc = typeof r.mc === 'number' ? r.mc : null;
            item.thumb = typeof r.thumb === 'string' ? r.thumb : null; // 작은 JPEG data URL(리포트용)
            item.status = 'done';
          } catch (err) {
            item.status = 'error';
            item.error = err && (err.code || err.message) ? (err.code || err.message) : String(err);
          }
          onProgress({ done: item.idx + 1, total: items.length, current: null, item });
          await yieldFn();
        }
      } finally {
        running = false;
      }
      onProgress({ done: items.length, total: items.length, current: null });
      return items;
    },
  };
}

/** 배치 표 한 행의 기록 판단: ok | warn | exclude | off | no_leaf | error | canceled | pending. */
export function itemVerdict(item) {
  if (item.status === 'error' || item.status === 'canceled' || item.status === 'pending' || item.status === 'running') {
    return item.status;
  }
  if (item.gate && item.gate.allow === false) return 'exclude';
  if (item.quant && item.quant.status === 'no_leaf') return 'no_leaf';
  return qcVerdict(item.qcFlags);
}

const SORT_KEYS = {
  name: (i) => i.name,
  ratio: (i) => (i.quant && i.quant.status === 'ok' ? i.quant.ratio_pct : null),
  grade: (i) => (i.quant ? i.quant.grade : null),
  qc: (i) => ({ exclude: 0, warn: 1, no_leaf: 2, error: 3, off: 4, ok: 5 })[itemVerdict(i)] ?? 6,
  ms: (i) => i.ms,
  idx: (i) => i.idx,
};

/** 정렬(빈 값은 방향과 상관없이 맨 뒤). 원래 배열은 바꾸지 않는다. */
export function sortItems(items, key = 'idx', dir = 'asc') {
  const get = SORT_KEYS[key] || SORT_KEYS.idx;
  const sign = dir === 'desc' ? -1 : 1;
  return [...items].sort((a, b) => {
    const va = get(a), vb = get(b);
    const na = va === null || va === undefined, nb = vb === null || vb === undefined;
    if (na || nb) return na === nb ? a.idx - b.idx : na ? 1 : -1;
    if (va < vb) return -sign;
    if (va > vb) return sign;
    return a.idx - b.idx;
  });
}

/** 필터: all | attention(주의·제외·잎 없음·오류) | exclude | no_leaf | error | ok | triage_auto | triage_review | triage_retake. */
export function filterItems(items, filter = 'all') {
  if (filter === 'all') return [...items];
  if (filter.startsWith('triage_')) return items.filter((i) => triageItem(i) === filter.slice(7));
  return items.filter((i) => {
    const v = itemVerdict(i);
    if (filter === 'attention') return v === 'warn' || v === 'exclude' || v === 'no_leaf' || v === 'error';
    return v === filter;
  });
}

/** 끝난 항목의 32열 CSV(입력 순서). */
export function batchCsv(items, opts) {
  return toCsv(items.filter((i) => i.status === 'done' && i.record32).map((i) => i.record32), opts);
}
