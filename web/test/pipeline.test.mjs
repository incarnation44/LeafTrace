import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../src/pipeline.js';

test('workSize keeps small images and bounds the long side', () => {
  assert.deepEqual(P.workSize(800, 600), [800, 600]);
  assert.deepEqual(P.workSize(4000, 3000), [1024, 768]);
  assert.deepEqual(P.workSize(3000, 4000), [768, 1024]);
  assert.throws(() => P.workSize(0, 10));
});

test('checkImageBounds mirrors python error codes', () => {
  assert.equal(P.checkImageBounds(63, 500), 'ERR_IMAGE_TOO_SMALL');
  assert.equal(P.checkImageBounds(8193, 500), 'ERR_IMAGE_TOO_LARGE');
  assert.equal(P.checkImageBounds(64, 8192), null);
});

test('resizeAreaInt averages blocks exactly', () => {
  // 4x2 → 2x1: 각 출력은 2x2 블록 평균(반올림)
  const rgb = new Uint8Array([
    0, 0, 0, 10, 10, 10, 100, 100, 100, 201, 201, 201,
    0, 0, 0, 11, 11, 11, 100, 100, 100, 200, 200, 200,
  ]);
  const out = P.resizeAreaInt(rgb, 4, 2, 2, 1);
  assert.deepEqual([...out], [5, 5, 5, 150, 150, 150]);
  assert.throws(() => P.resizeAreaInt(rgb, 4, 2, 5, 1));
});

test('softmax rows sum to one and keep argmax', () => {
  const logits = new Float32Array([1, 5, 0, 2, 0, 9]); // C=3, H=1, W=2
  const p = P.softmax(logits, 1, 2);
  for (let i = 0; i < 2; i++) assert.ok(Math.abs(p[i] + p[2 + i] + p[4 + i] - 1) < 1e-6);
  assert.ok(p[4 + 1] > 0.98 && p[4 + 1] > p[1]);
});

test('decodeMasks nests tiers inside the leaf', () => {
  const hw = 4;
  // 화소별 [배경, 잎, 병반] 확률
  const px = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.5, 0.4], [0.05, 0.15, 0.8]];
  const probs = new Float32Array(3 * hw);
  px.forEach((p, i) => p.forEach((v, c) => { probs[c * hw + i] = v; }));
  const m = P.decodeMasks(probs, 2, 2, 2, 2);
  assert.deepEqual([...m.leaf], [0, 1, 1, 1]);
  assert.deepEqual([...m.mid], [0, 0, 0, 1]);
  assert.deepEqual([...m.lo], [0, 0, 0, 1]);
  assert.deepEqual([...m.hi], [0, 0, 1, 1]);
});

test('countComponents8 joins diagonals', () => {
  const m = new Uint8Array([
    1, 0, 0, 1,
    0, 1, 0, 0,
    0, 0, 0, 1,
  ]);
  assert.equal(P.countComponents8(m, 4, 3), 3);
});

test('roundPy6 matches python half-even on exact ties', () => {
  assert.equal(P.roundPy6(0.0078125), 0.007812);
  assert.equal(P.roundPy6(0.0234375), 0.023438);
  assert.equal(P.roundPy6(1 / 3), 0.333333);
});

test('quantifyMasks reports no_leaf for tiny leaves and grades ratios', () => {
  const w = 10, h = 10, n = w * h;
  const zero = new Uint8Array(n);
  assert.equal(P.quantifyMasks(zero, zero, zero, zero, w, h).status, 'no_leaf');
  const leaf = new Uint8Array(n).fill(1);
  const mid = new Uint8Array(n);
  for (let i = 0; i < 10; i++) mid[i] = 1;
  const q = P.quantifyMasks(leaf, mid, mid, mid, w, h);
  assert.equal(q.status, 'ok');
  assert.equal(q.ratio_pct, 10);
  assert.equal(q.grade, 'G2');
  assert.equal(q.lesion_count, 1);
  assert.equal(P.gradeFromRatio(0.5), 'G0');
  assert.equal(P.gradeFromRatio(30), 'G4');
});

test('decodeMasks emits lesionProb and thresholdLesionStats reacts monotonically', () => {
  const hw = 4;
  // 화소별 [배경, 잎, 병반] 확률: 3개 잎 화소(병반 확률 0.1, 0.4, 0.8)
  const px = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.5, 0.4], [0.05, 0.15, 0.8]];
  const probs = new Float32Array(3 * hw);
  px.forEach((p, i) => p.forEach((v, c) => { probs[c * hw + i] = v; }));
  const m = P.decodeMasks(probs, 2, 2, 2, 2);
  assert.ok(m.lesionProb instanceof Uint8Array);
  assert.deepEqual([...m.lesionProb], [13, 26, 102, 204]);

  const loose = P.thresholdLesionStats(m.leaf, m.lesionProb, 0.35);
  const strict = P.thresholdLesionStats(m.leaf, m.lesionProb, 0.65);
  const veryStrict = P.thresholdLesionStats(m.leaf, m.lesionProb, 0.90);
  assert.equal(loose.lesionPx, 2);
  assert.equal(strict.lesionPx, 1);
  assert.equal(veryStrict.lesionPx, 0);
  assert.ok(loose.ratioPct > strict.ratioPct && strict.ratioPct > veryStrict.ratioPct);
  assert.equal(P.thresholdLesionStats(new Uint8Array(4), m.lesionProb, 0.5).ratioPct, null);
});

test('decodeMasks compares float32 probabilities against float32 0.65 and 0.35 thresholds', () => {
  const hw = 2;
  const px = [[0, 0.35, 0.65], [0, 0.65, 0.35]];
  const probs = new Float32Array(3 * hw);
  px.forEach((p, i) => p.forEach((v, c) => { probs[c * hw + i] = v; }));
  const m = P.decodeMasks(probs, 1, 2, 1, 2);
  assert.deepEqual([...m.lo], [1, 0]);
  assert.deepEqual([...m.hi], [1, 1]);
});
