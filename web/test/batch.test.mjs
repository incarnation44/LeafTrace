import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BATCH_MAX, batchCsv, createBatchQueue, filterItems, itemVerdict, sortItems } from '../src/batch.js';
import { applyGates, isGateAdapter, PASS_THROUGH_GATE } from '../src/gate.js';
import { sensitivityCurve, sparklinePath } from '../src/sensitivity.js';
import { COLS } from '../src/record.js';

const rec = (name, ratio) => ({
  ...Object.fromEntries(COLS.map((c) => [c, null])), file_path: name, ratio_pct: ratio, status: ratio === null ? 'no_leaf' : 'ok',
});

function fakeAnalyze(map) {
  return async (file) => {
    const v = map[file.name];
    if (v instanceof Error) throw v;
    return {
      record32: rec(file.name, v.ratio),
      quant: { status: v.ratio === null ? 'no_leaf' : 'ok', ratio_pct: v.ratio, grade: v.grade ?? null },
      qcFlags: v.qc ?? [],
      timings: { total_ms: v.ms ?? 10 },
    };
  };
}

const files = (...names) => names.map((name) => ({ name, size: 100 }));

test('queue runs files one by one in order, yields between them and reports progress', async () => {
  const order = [];
  const progress = [];
  let yields = 0;
  const q = createBatchQueue({
    analyzeFile: async (f) => { order.push(`start ${f.name}`); const r = await fakeAnalyze({ a: { ratio: 1 }, b: { ratio: 2 }, c: { ratio: 3 } })(f); order.push(`end ${f.name}`); return r; },
    onProgress: (p) => progress.push([p.done, p.total, p.current]),
    yieldFn: async () => { yields++; },
  });
  const items = await q.run(files('a', 'b', 'c'));
  assert.deepEqual(order, ['start a', 'end a', 'start b', 'end b', 'start c', 'end c']);
  assert.deepEqual(items.map((i) => i.status), ['done', 'done', 'done']);
  assert.ok(yields >= 3);
  assert.deepEqual(progress.at(-1), [3, 3, null]);
});

test('one bad file does not stop the batch', async () => {
  const err = Object.assign(new Error('ERR_DECODE_FAILED'), { code: 'ERR_DECODE_FAILED' });
  const q = createBatchQueue({ analyzeFile: fakeAnalyze({ a: { ratio: 1 }, b: err, c: { ratio: 3 } }), yieldFn: async () => {} });
  const items = await q.run(files('a', 'b', 'c'));
  assert.deepEqual(items.map((i) => i.status), ['done', 'error', 'done']);
  assert.equal(items[1].error, 'ERR_DECODE_FAILED');
  assert.equal(items[1].record32, null);
});

test('cancel stops before the next file and marks the rest canceled', async () => {
  const q = createBatchQueue({
    analyzeFile: async (f) => { if (f.name === 'a') q.cancel(); return fakeAnalyze({ a: { ratio: 1 }, b: { ratio: 2 } })(f); },
    yieldFn: async () => {},
  });
  const items = await q.run(files('a', 'b'));
  assert.deepEqual(items.map((i) => i.status), ['done', 'canceled']);
});

test('queue refuses more than BATCH_MAX files', async () => {
  const q = createBatchQueue({ analyzeFile: fakeAnalyze({}), yieldFn: async () => {} });
  await assert.rejects(() => q.run(Array.from({ length: BATCH_MAX + 1 }, (_, i) => ({ name: `f${i}` }))), /BATCH_MAX|최대/);
});

test('items keep only small results (no pixel buffers)', async () => {
  const q = createBatchQueue({
    analyzeFile: async (f) => ({ ...(await fakeAnalyze({ a: { ratio: 1 } })(f)), work: new Uint8Array(10), masks: { leaf: new Uint8Array(10) } }),
    yieldFn: async () => {},
  });
  const [item] = await q.run(files('a'));
  assert.equal(q.items[0], item); // 진행 중 표 갱신에 쓰는 목록과 같은 객체
  assert.equal(item.work, undefined);
  assert.equal(item.masks, undefined);
  assert.equal(item.file.name, 'a'); // 다시 보기는 파일 핸들로 다시 계측한다
});

test('verdict, sort and filter for the batch table', async () => {
  const q = createBatchQueue({
    analyzeFile: fakeAnalyze({
      a: { ratio: 12.5, grade: 'G2', qc: ['BLUR'], ms: 30 },
      b: { ratio: 0.5, grade: 'G0', qc: [], ms: 10 },
      c: { ratio: null, qc: [], ms: 5 },
      d: { ratio: 40, grade: 'G4', qc: ['MULTI_LEAF'], ms: 20 },
    }),
    yieldFn: async () => {},
  });
  const items = await q.run(files('a', 'b', 'c', 'd'));
  assert.deepEqual(items.map(itemVerdict), ['warn', 'ok', 'no_leaf', 'exclude']);
  assert.deepEqual(sortItems(items, 'ratio', 'desc').map((i) => i.name), ['d', 'a', 'b', 'c']); // null은 맨 뒤
  assert.deepEqual(sortItems(items, 'ratio', 'asc').map((i) => i.name), ['b', 'a', 'd', 'c']);
  assert.deepEqual(sortItems(items, 'name', 'desc').map((i) => i.name), ['d', 'c', 'b', 'a']);
  assert.deepEqual(sortItems(items, 'ms', 'asc').map((i) => i.name).slice(0, 2), ['c', 'b']);
  assert.deepEqual(filterItems(items, 'attention').map((i) => i.name), ['a', 'c', 'd']);
  assert.deepEqual(filterItems(items, 'exclude').map((i) => i.name), ['d']);
  assert.deepEqual(filterItems(items, 'no_leaf').map((i) => i.name), ['c']);
  assert.equal(filterItems(items, 'all').length, 4);
  const csv = batchCsv(items);
  assert.equal(csv.split('\r\n').filter(Boolean).length, 5); // 머리줄 + 4행(완료된 것만)
});

test('QC off (JS fallback) gives the off verdict, not ok', () => {
  assert.equal(itemVerdict({ status: 'done', quant: { status: 'ok' }, qcFlags: null }), 'off');
  assert.equal(itemVerdict({ status: 'error' }), 'error');
});

test('gate adapters: default passes, a blocking gate reports its reason, interval passes through', async () => {
  assert.ok(isGateAdapter(PASS_THROUGH_GATE));
  assert.ok(!isGateAdapter({ name: 'x' }));
  assert.deepEqual(await applyGates([], {}), { allow: true, reasons: [], interval: null, results: [] });
  const nonLeaf = { name: 'non_leaf_v0', check: async () => ({ allow: false, reason: '잎이 아닌 사진으로 보입니다' }) };
  const crc = { name: 'crc_v0', check: async () => ({ allow: true, interval: { lo: 3.1, hi: 9.4, method: 'crc', coverage: 0.9 } }) };
  const r = await applyGates([PASS_THROUGH_GATE, crc, nonLeaf], { quant: {} });
  assert.equal(r.allow, false);
  assert.deepEqual(r.reasons, ['잎이 아닌 사진으로 보입니다']);
  assert.deepEqual(r.interval, { lo: 3.1, hi: 9.4, method: 'crc', coverage: 0.9 });
  const broken = { name: 'broken', check: async () => { throw new Error('boom'); } };
  const r2 = await applyGates([broken], {});
  assert.equal(r2.allow, true); // 확장점 오류로 측정을 막지 않는다
  assert.match(r2.results[0].error, /boom/);
});

test('sensitivity curve: thresholds 5..95, ratio falls as the threshold rises', () => {
  const n = 1000;
  const leaf = new Uint8Array(n).fill(1);
  const prob = new Uint8Array(n);
  for (let i = 0; i < n; i++) prob[i] = Math.round((i / n) * 255);
  const curve = sensitivityCurve(leaf, prob);
  assert.equal(curve.length, 19);
  assert.equal(curve[0].thrPct, 5);
  assert.equal(curve.at(-1).thrPct, 95);
  for (let i = 1; i < curve.length; i++) assert.ok(curve[i].ratioPct <= curve[i - 1].ratioPct);
  assert.ok(Math.abs(curve.find((c) => c.thrPct === 50).ratioPct - 50) < 1);
  const none = sensitivityCurve(new Uint8Array(n), prob);
  assert.ok(none.every((c) => c.ratioPct === null));
  const d = sparklinePath(curve, 100, 20);
  assert.match(d, /^M[\d.]+ [\d.]+( L[\d.]+ [\d.]+){18}$/);
  assert.equal(sparklinePath(none, 100, 20), '');
});
