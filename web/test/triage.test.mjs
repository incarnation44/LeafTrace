// Smart Triage 규칙: 재촬영 권고 / 검토 필요 / 자동 확정
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { TRIAGE_RULES, TRIAGE_TEXT, triageCounts, triageItem } from '../src/triage.js';
import { filterItems } from '../src/batch.js';
import { scanText } from './nondiag_words.mjs';

const ok = (over = {}) => ({
  status: 'done', quant: { status: 'ok', ratio_pct: 10, ratio_lo: 9, ratio_hi: 11 }, qcFlags: [], gate: null, mc: 0.97,
  record32: { engine: 'wasm_unet' }, ...over,
});

test('clean result with narrow range and high confidence is auto', () => {
  assert.equal(triageItem(ok()), 'auto');
});

test('retake: retake QC flags, no leaf, gate block, error', () => {
  assert.equal(triageItem(ok({ qcFlags: ['LEAF_TOUCHES_BORDER'] })), 'retake');
  assert.equal(triageItem(ok({ qcFlags: ['MULTI_LEAF', 'BLUR'] })), 'retake');
  assert.equal(triageItem(ok({ quant: { status: 'no_leaf' } })), 'retake');
  assert.equal(triageItem(ok({ gate: { allow: false, reasons: ['x'] } })), 'retake');
  assert.equal(triageItem({ status: 'error' }), 'retake');
  assert.equal(triageItem({ status: 'pending' }), null);
});

test('review: warn flags, wide range, low or missing confidence, no QC, rule engine', () => {
  for (const f of ['BLUR', 'GRADE_AMBIG', 'GATE_ZEROED']) assert.equal(triageItem(ok({ qcFlags: [f] })), 'review');
  assert.equal(triageItem(ok({ quant: { status: 'ok', ratio_pct: 10, ratio_lo: 8, ratio_hi: 8 + TRIAGE_RULES.maxRangePp + 0.01 } })), 'review');
  assert.equal(triageItem(ok({ quant: { status: 'ok', ratio_pct: 10, ratio_lo: 8, ratio_hi: 8 + TRIAGE_RULES.maxRangePp } })), 'auto');
  assert.equal(triageItem(ok({ mc: TRIAGE_RULES.minConfidence - 0.001 })), 'review');
  assert.equal(triageItem(ok({ mc: null })), 'review');
  assert.equal(triageItem(ok({ qcFlags: null })), 'review');
  assert.equal(triageItem(ok({ record32: { engine: 'wasm_rule' } })), 'review');
});

test('counts, filters and wording', () => {
  const items = [ok(), ok({ qcFlags: ['BLUR'] }), ok({ qcFlags: ['MULTI_LEAF'] }), { status: 'running' }];
  assert.deepEqual(triageCounts(items), { auto: 1, review: 1, retake: 1 });
  assert.equal(filterItems(items, 'triage_auto').length, 1);
  assert.equal(filterItems(items, 'triage_retake').length, 1);
  assert.deepEqual(scanText(Object.values(TRIAGE_TEXT).join(' ')), []);
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  for (const v of ['triage_auto', 'triage_review', 'triage_retake']) assert.ok(html.includes(`value="${v}"`));
});

test('thresholds match the fitted evidence file', () => {
  const fit = JSON.parse(readFileSync(new URL('../../docs/evidence/v2/2026-12-10_phase1/triage_fit.json', import.meta.url), 'utf8'));
  assert.equal(fit.chosen.maxRangePp, TRIAGE_RULES.maxRangePp);
  assert.equal(fit.chosen.minConfidence, TRIAGE_RULES.minConfidence);
});
