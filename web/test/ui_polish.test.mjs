// 시연 전 UI 마무리 회귀 점검: 윤곽선 좌표·스타일, 민감도 축, 인쇄 리포트 구조.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as P from '../src/pipeline.js';
import { COLORS, DEFAULT_ALPHA, OUTLINE_ALPHA, renderOverlay } from '../src/overlay.js';
import { sparklinePath, sparklinePoint, sparklineY } from '../src/sensitivity.js';

// 가짜 모델: 레터박스·축소된 입력에서 초록 화소를 잎으로 내면, 작업 크기로 되돌린 잎 마스크가
// 원래 잎 자리와 겹쳐야 한다(좌표 매핑이 밀리면 IoU·무게중심이 어긋난다).
function mappedLeaf(w, h, box, S = P.UNET_INPUT_SIZE) {
  const rgb = new Uint8Array(w * h * 3).fill(220);
  const truth = new Uint8Array(w * h);
  for (let y = box[1]; y < box[3]; y++) {
    for (let x = box[0]; x < box[2]; x++) {
      const i = y * w + x;
      truth[i] = 1;
      rgb[i * 3] = 40; rgb[i * 3 + 1] = 160; rgb[i * 3 + 2] = 40;
    }
  }
  const lb = P.letterboxRgb(rgb, w, h, S, S);
  const r = P.resizeAreaInt(lb.rgb, lb.w, lb.h, S, S);
  const probs = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S; i++) {
    const g = r[i * 3 + 1] > 100 && r[i * 3] < 130;
    probs[i] = g ? 0 : 1;
    probs[S * S + i] = g ? 1 : 0;
  }
  const m = P.decodeMasks(probs, S, S, h, w);
  let inter = 0, uni = 0, sx0 = 0, sx1 = 0, sy0 = 0, sy1 = 0, n0 = 0, n1 = 0;
  for (let i = 0; i < w * h; i++) {
    inter += truth[i] & m.leaf[i];
    uni += truth[i] | m.leaf[i];
    if (truth[i]) { sx0 += i % w; sy0 += Math.floor(i / w); n0++; }
    if (m.leaf[i]) { sx1 += i % w; sy1 += Math.floor(i / w); n1++; }
  }
  return { iou: inter / uni, dx: sx1 / n1 - sx0 / n0, dy: sy1 / n1 - sy0 / n0 };
}

test('letterboxed leaf masks map back onto the leaf (no coordinate shift)', () => {
  for (const [w, h, box] of [[300, 200, [200, 20, 280, 180]], [200, 300, [10, 220, 190, 290]], [1024, 768, [700, 60, 1000, 700]]]) {
    const r = mappedLeaf(w, h, box);
    const cell = Math.max(w, h) / P.UNET_INPUT_SIZE;
    assert.ok(r.iou > 0.97, `${w}x${h} IoU ${r.iou}`);
    assert.ok(Math.abs(r.dx) <= cell && Math.abs(r.dy) <= cell, `${w}x${h} shift ${r.dx},${r.dy} > ${cell}`);
  }
});

test('leaf outline is a soft blend, can be switched off, and never paints over lesion pixels', () => {
  const w = 5, h = 5, n = w * h;
  const rgb = new Uint8Array(n * 3).fill(100);
  const leaf = new Uint8Array(n), mid = new Uint8Array(n);
  for (let y = 1; y <= 3; y++) for (let x = 1; x <= 3; x++) leaf[y * w + x] = 1;
  mid[1 * w + 2] = 1; // 위쪽 가장자리 병반
  const on = renderOverlay(rgb, { leaf, mid }, w, h, { mode: 'overlay' });
  const off = renderOverlay(rgb, { leaf, mid }, w, h, { mode: 'overlay', outline: false });
  const edge = (1 * w + 1) * 4;
  const lesionEdge = (1 * w + 2) * 4;
  // 윤곽선은 순색이 아니라 섞인 색이고, 끄면 잎 칠하기 색만 남는다
  assert.notDeepEqual([...on.slice(edge, edge + 3)], COLORS.outline);
  assert.ok(on[edge] > off[edge], 'outline brightens the edge');
  const expect = (c) => Math.trunc(off[edge + c] + (COLORS.outline[c] - off[edge + c]) * OUTLINE_ALPHA);
  for (let c = 0; c < 3; c++) assert.ok(Math.abs(on[edge + c] - expect(c)) <= 1);
  // 가장자리 병반 칸은 윤곽선과 상관없이 병반 색
  assert.deepEqual([...on.slice(lesionEdge, lesionEdge + 4)], [...off.slice(lesionEdge, lesionEdge + 4)]);
  assert.ok(on[lesionEdge] > on[lesionEdge + 1], 'lesion stays pink');
  // 기본 진하기는 화면 슬라이더 기본값과 같다
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  assert.match(html, new RegExp(`id="alpha"[^>]*value="${Math.round(DEFAULT_ALPHA * 100)}"`));
  assert.match(html, /id="outline" type="checkbox" checked/);
});

test('sensitivity axis includes the record value so its dashed line stays inside the chart', () => {
  const curve = [{ thrPct: 5, ratioPct: 2 }, { thrPct: 50, ratioPct: 1.5 }, { thrPct: 95, ratioPct: 1 }];
  // 기록값(argmax) 4%가 곡선 최댓값보다 크면 축이 4%까지 늘어난다
  assert.equal(sparklineY(curve, 4, 48, 2, 4), 2);
  assert.ok(sparklineY(curve, 2, 48, 2, 4) > 2);
  assert.notEqual(sparklinePath(curve, 240, 48, 2, 4), sparklinePath(curve, 240, 48));
  assert.equal(sparklinePoint(curve, 50, 240, 48, 2, 4).y, sparklineY(curve, 1.5, 48, 2, 4));
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  assert.doesNotMatch(html, /기록값은 항상 50% 기준/);
  assert.match(html, /id="sensRec"/);
});

test('single print keeps one page block; batch summary only from the batch print button', () => {
  const css = readFileSync(new URL('../public/app.css', import.meta.url), 'utf8');
  assert.match(css, /data-col="ts_utc"\] dd \{ white-space: nowrap/);
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.match(main, /\$\('printReport'\)\.addEventListener\('click', \(\) => printReport\(false\)\)/);
  assert.match(main, /\$\('batchPrint'\)\.addEventListener\('click', \(\) => printReport\(true\)\)/);
});
