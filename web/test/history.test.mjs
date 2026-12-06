import { test } from 'node:test';
import assert from 'node:assert/strict';
import { HISTORY_MAX, pushHistory, slimImage } from '../src/history.js';

function entry(id, px = 2000 * 1500) {
  return {
    id,
    image: { rgb: new Uint8Array(px * 3), width: 2000, height: 1500, name: `leaf${id}.jpg`, sha256: 'a'.repeat(64) },
    result: { quant: { status: 'ok', ratio_pct: 6.3 } },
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
