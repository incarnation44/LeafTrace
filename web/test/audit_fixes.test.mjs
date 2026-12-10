// 감사 지적 수정 회귀 시험: 기록 JSON 계약·폴백 저장, GATE_ZEROED 표시·판정, 여러 장만 돌린 뒤 요약 인쇄
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildRecord, COLS, toJsonl, toRecord32, toRecordJson } from '../src/record.js';
import { qcItems, qcVerdict } from '../src/qc_text.js';
import { buildReportModel } from '../src/report.js';

const quant = { status: 'ok', leaf_px: 1000, lesion_px: 40, ratio_pct: 4, ratio_lo: 3.5, ratio_hi: 4.5, lesion_count: 2, grade: 'G1', grade_ambig: false };
const result = { quant, workW: 256, workH: 256, qcFlags: null, timings: { analyze_ms: 10, ort_infer_ms: 5, resize_ms: 1 } };
const image = { name: 'a.jpg', width: 256, height: 256, sha256: 'a'.repeat(64) };

test('buildRecord does not throw when engine is null (rule-engine fallback)', () => {
  const rec = buildRecord({ file: { name: 'a.jpg', sha256: image.sha256 }, image, result, engine: null, backendName: 'rust_wasm', meanConfidence: 0.9 });
  assert.equal(rec.model_sha, null);
  assert.equal(rec.extra.model_sha16, null);
  const r32 = toRecord32(rec, { resultId: 'r', runId: 'u' });
  assert.equal(Object.keys(r32).length, 32);
});

test('record JSON export equals the 32-column JSONL record, keeps measurement time, works without a model', () => {
  const r32 = Object.fromEntries(COLS.map((c) => [c, null]));
  Object.assign(r32, { ts_utc: '2026-12-10T05:58:52+00:00', engine: 'wasm_rule', model_sha: null, file_path: 'a.jpg', ratio_pct: 4 });
  const json = JSON.parse(toRecordJson(r32));
  assert.deepEqual(Object.keys(json), [...COLS]);
  assert.deepEqual(json, JSON.parse(toJsonl([r32])));
  assert.equal(json.ts_utc, '2026-12-10T05:58:52+00:00');
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  const save = main.slice(main.indexOf('function saveJson()'), main.indexOf('function saveCsv()'));
  assert.match(save, /toRecordJson\(record32\)/);
  assert.doesNotMatch(save, /state\.engine|buildRecord|new Date/);
});

test('GATE_ZEROED is shown as a warning and counted in the verdict', () => {
  const gate = (items) => items.find((i) => i.flag === 'GATE_ZEROED');
  const on = qcItems(['GATE_ZEROED'], { rule: true });
  assert.equal(gate(on).state, 'warn');
  assert.notEqual(gate(on).text, '해당 없음');
  assert.equal(qcVerdict(['GATE_ZEROED']), 'warn');
  assert.equal(gate(qcItems([], { rule: true })).state, 'pass');
  assert.equal(gate(qcItems([])).state, 'na');
  assert.equal(qcVerdict([]), 'ok');
  const r32 = Object.fromEntries(COLS.map((c) => [c, null]));
  Object.assign(r32, { engine: 'wasm_rule', status: 'ok', ratio_pct: 0, ratio_lo: 0, ratio_hi: 0, grade: 'G0', qc_flags: 'GATE_ZEROED' });
  const model = buildReportModel({ record32: r32, qcFlags: ['GATE_ZEROED'], gate: null });
  assert.equal(model.verdict, 'warn');
  assert.equal(gate(model.qc).state, 'warn');
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.doesNotMatch(main, /f !== 'GATE_ZEROED'/);
});

test('batch summary print does not require a single result', () => {
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  const sync = main.slice(main.indexOf('function syncBatchPrint()'), main.indexOf('function currentMode()'));
  assert.doesNotMatch(sync, /state\.last/);
  assert.match(main, /if \(withBatch\) renderReport\(document, \$\('report'\), null, null, batchRows\(\)\)/);
});
