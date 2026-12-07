import { test } from 'node:test';
import assert from 'node:assert/strict';
import { HISTORY_MAX, pushHistory, slimImage } from '../src/history.js';
import { buildRecord } from '../src/record.js';

function entry(id, px = 2000 * 1500) {
  return {
    id,
    image: { rgb: new Uint8Array(px * 3), width: 2000, height: 1500, name: `leaf${id}.jpg`, sha256: 'a'.repeat(64) },
    result: {
      workW: 1024,
      workH: 768,
      quant: { status: 'ok', leaf_px: 1000, lesion_px: 63, ratio_pct: 6.3, ratio_lo: 5.0, ratio_hi: 7.5, lesion_count: 2, grade: 'G2', grade_ambig: false },
      timings: { resize_ms: 10, ort_infer_ms: 40, analyze_ms: 50, total_ms: 60 },
    },
    thumb: 'data:image/jpeg;base64,AA==',
  };
}

test('history keeps metadata but drops full-size rgb', () => {
  const list = [];
  const e = entry(1);
  const slim = pushHistory(list, e);
  assert.equal(list[0], slim);
  assert.equal(slim.image.rgb, undefined);
  assert.deepEqual(slim.image, { name: 'leaf1.jpg', width: 2000, height: 1500, sha256: 'a'.repeat(64) });
  assert.equal(slim.thumb, e.thumb);
  assert.equal(slim.result, e.result);
  // 지금 보고 있는 항목은 그대로(재계측용 원본 유지)
  assert.ok(e.image.rgb instanceof Uint8Array);
  // 원본 RGB 없는 이력 항목으로도 JSON 기록 생성이 안전하게 동작해야 한다
  const rec = buildRecord({
    file: { name: slim.image.name, sha256: slim.image.sha256 },
    image: slim.image,
    result: slim.result,
    engine: { modelSha256: 'b'.repeat(64), threads: 4, isolated: true, ortVersion: '1.31.1', inputHW: [256, 256] },
    backendName: 'js',
    meanConfidence: 0.95,
  });
  assert.equal(rec.image_w, 2000);
  assert.equal(rec.image_h, 1500);
  assert.equal(rec.file_path, 'leaf1.jpg');
});

test('history is capped and newest first', () => {
  const list = [];
  for (let i = 1; i <= HISTORY_MAX + 3; i++) pushHistory(list, entry(i, 16));
  assert.equal(list.length, HISTORY_MAX);
  assert.equal(list[0].id, HISTORY_MAX + 3);
  assert.ok(list.every((h) => !('rgb' in h.image)));
});

test('slimImage tolerates missing image', () => {
  assert.equal(slimImage(undefined), undefined);
});

test('history drops unused lo/hi/confidence masks while keeping leaf, mid, and lesionProb', () => {
  const list = [];
  const leaf = new Uint8Array(16).fill(1);
  const mid = new Uint8Array(16);
  const lo = new Uint8Array(16);
  const hi = new Uint8Array(16);
  const confidence = new Float32Array(16).fill(0.9);
  const lesionProb = new Uint8Array(16).fill(128);
  const e = entry(1, 16);
  e.result.masks = { leaf, mid, lo, hi, confidence, lesionProb };
  const slim = pushHistory(list, e);
  assert.deepEqual(Object.keys(slim.result.masks).sort(), ['leaf', 'lesionProb', 'mid']);
  assert.equal(slim.result.masks.leaf, leaf);
  assert.equal(slim.result.masks.mid, mid);
  assert.equal(slim.result.masks.lesionProb, lesionProb);
  assert.equal(e.result.masks.confidence, confidence);
});
