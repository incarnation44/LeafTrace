import { test } from 'node:test';
import assert from 'node:assert/strict';
import { analyzeRgb } from '../src/analyze.js';
import { pickThreads, resolveConfig, sameOriginUrl } from '../src/config.js';
import { fetchWithProgress, resolveInputHW } from '../src/engine.js';
import { renderOverlay } from '../src/overlay.js';
import { createJsBackend, isBackend, loadPostprocessBackend } from '../src/postprocess.js';
import { buildRecord, summaryText } from '../src/record.js';
import { headersFor, parseHeaders } from '../scripts/serve.mjs';
import { readFileSync } from 'node:fs';

const BASE = 'https://leaftrace.example/app/';

test('config only accepts same-origin model urls', () => {
  assert.equal(sameOriginUrl('https://evil.example/m.onnx', BASE), null);
  assert.equal(sameOriginUrl('./m.onnx', BASE), 'https://leaftrace.example/app/m.onnx');
  const cfg = resolveConfig({ modelSha256: 'A'.repeat(64) }, '?model=https://evil.example/x.onnx&threads=99', BASE);
  assert.equal(cfg.modelUrl, 'https://leaftrace.example/app/model/leaftrace_unet.onnx');
  assert.equal(cfg.modelSha256, 'a'.repeat(64));
  assert.equal(cfg.numThreads, 0);
  const cfg2 = resolveConfig({ modelSha256: 'a'.repeat(64) }, '?model=./other.onnx', BASE);
  assert.equal(cfg2.modelUrl, 'https://leaftrace.example/app/other.onnx');
  assert.equal(cfg2.modelSha256, null);
  assert.equal(resolveConfig({ postprocess: 'gpu' }, '', BASE).postprocess, 'js');
});

test('threads fall back to 1 without isolation', () => {
  assert.equal(pickThreads(0, 12, false), 1);
  assert.equal(pickThreads(0, 12, true), 6);
  assert.equal(pickThreads(0, 4, true), 4);
  assert.equal(pickThreads(2, 12, true), 2);
});

test('input size comes from fixed model metadata', () => {
  assert.deepEqual(resolveInputHW({ shape: [1, 3, 384, 384] }), [384, 384]);
  assert.deepEqual(resolveInputHW({ shape: [1, 3, 'height', 'width'] }), [256, 256]);
  assert.deepEqual(resolveInputHW({ shape: [1, 'c', 256, 256] }), [256, 256]);
  assert.deepEqual(resolveInputHW(undefined), [256, 256]);
  assert.throws(() => resolveInputHW({ shape: [1, 256, 256, 3] }), /NCHW 3채널/);
  assert.throws(() => resolveInputHW({ shape: [1, 3, 256] }), /4차원/);
});

test('fetchWithProgress ignores compressed content-length and caps unknown totals', async () => {
  const makeStreamRes = (headersObj, chunks) => {
    let i = 0;
    return {
      ok: true,
      headers: { get: (k) => headersObj[k.toLowerCase()] ?? null },
      body: {
        getReader: () => ({
          read: async () => (i < chunks.length ? { done: false, value: new Uint8Array(chunks[i++]) } : { done: true }),
        }),
      },
    };
  };

  const p1 = [];
  const b1 = await fetchWithProgress('x', (g, t) => p1.push([g, t]), async () => makeStreamRes({ 'content-length': '6' }, [2, 4]));
  assert.equal(b1.byteLength, 6);
  assert.deepEqual(p1, [[2, 6], [6, 6]]);

  const p2 = [];
  const b2 = await fetchWithProgress('x', (g, t) => p2.push([g, t]), async () => makeStreamRes({ 'content-encoding': 'br', 'content-length': '4' }, [3, 3]));
  assert.equal(b2.byteLength, 6);
  assert.deepEqual(p2, [[3, 0], [6, 0]]);

  const p3 = [];
  const b3 = await fetchWithProgress('x', (g, t) => p3.push([g, t]), async () => makeStreamRes({ 'content-length': '4' }, [3, 3]));
  assert.equal(b3.byteLength, 6);
  assert.deepEqual(p3, [[3, 4], [6, 0]]);
});

test('wasm backend falls back to js with a reason', async () => {
  const bad = await loadPostprocessBackend({ postprocess: 'wasm', wasmModuleUrl: 'x' }, async () => { throw new Error('404'); });
  assert.equal(bad.backend.name, 'js');
  assert.equal(bad.fallbackReason, '404');
  const shape = await loadPostprocessBackend({ postprocess: 'wasm', wasmModuleUrl: 'x' }, async () => ({
    createPostprocessBackend: async () => ({ name: 'half' }),
  }));
  assert.equal(shape.fallbackReason, 'backend shape mismatch');
  const fake = { ...createJsBackend(), name: 'rust_wasm test' };
  const good = await loadPostprocessBackend({ postprocess: 'wasm', wasmModuleUrl: 'x' }, async () => ({
    createPostprocessBackend: async () => fake,
  }));
  assert.equal(good.backend, fake);
  assert.ok(isBackend(createJsBackend()));
});

test('analyzeRgb runs end to end with a fake model', async () => {
  const w = 300, h = 200;
  const rgb = new Uint8Array(w * h * 3).fill(120);
  // 가운데 원은 잎, 그 안 작은 원은 병반이라고 답하는 가짜 모델
  const runModel = async (x, inH, inW) => {
    assert.equal(x.length, 3 * inH * inW);
    const hw = inH * inW;
    const out = new Float32Array(3 * hw);
    for (let y = 0; y < inH; y++) {
      for (let xx = 0; xx < inW; xx++) {
        const r = Math.hypot(y - inH / 2, xx - inW / 2);
        const i = y * inW + xx;
        out[i] = r > 80 ? 5 : -5;
        out[hw + i] = r <= 80 ? 5 : -5;
        out[2 * hw + i] = r <= 20 ? 9 : -9;
      }
    }
    return out;
  };
  const res = await analyzeRgb({ rgb, width: w, height: h }, { backend: createJsBackend(), runModel, inputHW: [256, 256] });
  assert.equal(res.workW, 300);
  assert.equal(res.quant.status, 'ok');
  assert.equal(res.quant.lesion_count, 1);
  // 면적비는 원 넓이 비(20/80)^2 = 6.25% 근처
  assert.ok(Math.abs(res.quant.ratio_pct - 6.25) < 0.6, String(res.quant.ratio_pct));
  assert.match(summaryText(res.quant), /약 6\.\d%/);

  const rec = buildRecord({
    file: { name: 'a.jpg', sha256: 'f'.repeat(64) },
    image: { width: w, height: h },
    result: res,
    engine: { modelSha256: 'e'.repeat(64), threads: 4, isolated: true, ortVersion: '1.31.1', inputHW: [256, 256] },
    backendName: 'js',
    meanConfidence: 0.9876543,
  });
  assert.equal(rec.engine, 'wasm_unet');
  assert.equal(rec.disclaimer_code, 'NON_DIAGNOSTIC_V1');
  assert.equal(rec.extra.mean_confidence, 0.9877);
  assert.equal(rec.qc_flags, null);
  assert.equal(rec.extra.qc_flags_available, false);
  assert.equal(rec.extra.qc_flags_missing.length, 9);
  assert.match(rec.ts_utc, /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$/);

  const rgba = renderOverlay(res.work, res.masks, res.workW, res.workH, { mode: 'mask' });
  const c = (100 * 300 + 150) * 4; // 가운데 화소는 병반 색
  assert.deepEqual([...rgba.slice(c, c + 4)], [255, 40, 160, 255]);
  assert.equal(summaryText({ status: 'no_leaf' }).startsWith('잎을 찾지 못했습니다'), true);
});

test('_headers enables cross-origin isolation on every path', () => {
  const rules = parseHeaders(readFileSync(new URL('../public/_headers', import.meta.url), 'utf8'));
  for (const p of ['/', '/index.html', '/ort/ort.wasm.min.mjs', '/model/leaftrace_unet.onnx']) {
    const hd = headersFor(rules, p);
    assert.equal(hd['Cross-Origin-Opener-Policy'], 'same-origin');
    assert.equal(hd['Cross-Origin-Embedder-Policy'], 'require-corp');
    assert.equal(hd['Cross-Origin-Resource-Policy'], 'same-origin');
    assert.match(hd['Content-Security-Policy'], /style-src 'self'/);
  }
  assert.match(headersFor(rules, '/ort/x.wasm')['Cache-Control'], /immutable/);
  assert.equal(headersFor(rules, '/sw.js')['Cache-Control'], 'no-cache');
  const pubCfg = JSON.parse(readFileSync(new URL('../public/config.json', import.meta.url), 'utf8'));
  assert.equal(pubCfg.postprocess, 'js');
});

test('ui text keeps the non-diagnostic notice', () => {
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  assert.match(html, /진단 도구가 아닙니다/);
  assert.match(html, /품질 점검 9종/);
  assert.match(html, /lang="ko"/);
  assert.doesNotMatch(html, /https?:\/\//); // 외부 출처 리소스 없음(COEP)
});

test('gauge maps grade edges to equal-width segments', async () => {
  const { ratioToGaugePct } = await import('../src/gauge.js');
  assert.equal(ratioToGaugePct(0), 0);
  assert.equal(ratioToGaugePct(1), 20);
  assert.equal(ratioToGaugePct(5), 40);
  assert.equal(ratioToGaugePct(15), 60);
  assert.equal(ratioToGaugePct(30), 80);
  assert.equal(ratioToGaugePct(100), 100);
  assert.equal(ratioToGaugePct(3), 30);
  assert.equal(ratioToGaugePct(150), 100);
  assert.equal(ratioToGaugePct(null), null);
});

test('ui keeps ids used by e2e and has no inline styles or handlers', () => {
  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const css = readFileSync(new URL('../public/app.css', import.meta.url), 'utf8');
  for (const id of ['pickFile', 'fileInput', 'status', 'ratio', 'summary', 'engineInfo', 'saveJson', 'savePng', 'history']) {
    assert.match(html, new RegExp(`id="${id}"`), id);
  }
  assert.doesNotMatch(html, /\sstyle=/i); // CSP style-src 'self'
  assert.doesNotMatch(html, /<style[\s>]/i);
  assert.doesNotMatch(html, /\son[a-z]+\s*=/i); // 인라인 이벤트 핸들러 없음
  assert.doesNotMatch(html, /<script(?![^>]*\ssrc=)/i); // 인라인 스크립트 없음
  assert.doesNotMatch(css, /https?:\/\//i); // 외부 CDN 없음
});

test('sw.js runtime cache guards status 200 and awaits via waitUntil', () => {
  const sw = readFileSync(new URL('../public/sw.js', import.meta.url), 'utf8');
  assert.match(sw, /res\.status === 200/);
  assert.match(sw, /event\.waitUntil\(cache\.put\(/);
});

test('decodeImageFile closes ImageBitmap when OffscreenCanvas context fails', async () => {
  const { decodeImageFile, ImageError } = await import('../src/image.js');
  let closed = false;
  const origCreate = globalThis.createImageBitmap;
  const origCanvas = globalThis.OffscreenCanvas;
  globalThis.createImageBitmap = async () => ({
    width: 128,
    height: 128,
    close() { closed = true; },
  });
  globalThis.OffscreenCanvas = class {
    getContext() { return null; }
  };
  try {
    const fakeFile = { name: 'x.png', type: 'image/png', arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer };
    await assert.rejects(() => decodeImageFile(fakeFile), (err) => err instanceof ImageError && err.code === 'ERR_DECODE_FAILED');
    assert.equal(closed, true);
  } finally {
    globalThis.createImageBitmap = origCreate;
    globalThis.OffscreenCanvas = origCanvas;
  }
});

test('renderOverlay xray mode dims background and moves white contour with threshold', () => {
  const w = 5, h = 5, n = w * h;
  const rgb = new Uint8Array(n * 3).fill(100);
  const leaf = new Uint8Array(n);
  const mid = new Uint8Array(n);
  const lesionProb = new Uint8Array(n);
  // 중앙 3x3 잎(확률 0.45), 정중앙 1px은 높은 병반 확률(0.85)
  for (let y = 1; y <= 3; y++) {
    for (let x = 1; x <= 3; x++) {
      const idx = y * w + x;
      leaf[idx] = 1;
      lesionProb[idx] = (x === 2 && y === 2) ? 217 : 115;
    }
  }
  const masks = { leaf, mid, lesionProb };
  const loose = renderOverlay(rgb, masks, w, h, { mode: 'xray', alpha: 0.6, threshold: 0.35 });
  const strict = renderOverlay(rgb, masks, w, h, { mode: 'xray', alpha: 0.6, threshold: 0.65 });

  // 배경(0,0)은 어둡게 눌림
  assert.equal(loose[0], 32);
  // 기준 0.35: (1,1)이 활성 경계이므로 흰색 [255,255,255,255], (2,2)는 내부라 히트맵 색
  const corner = (1 * w + 1) * 4;
  const center = (2 * w + 2) * 4;
  assert.deepEqual([...loose.slice(corner, corner + 4)], [255, 255, 255, 255]);
  assert.notDeepEqual([...loose.slice(center, center + 4)], [255, 255, 255, 255]);
  // 기준 0.65: 정중앙 (2,2)만 활성이 되어 흰 경계가 중앙으로 수축
  assert.deepEqual([...strict.slice(center, center + 4)], [255, 255, 255, 255]);
  assert.notDeepEqual([...strict.slice(corner, corner + 4)], [255, 255, 255, 255]);

  const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  for (const id of ['xrayBar', 'xrayThr', 'xrayThrVal', 'xrayReadout']) {
    assert.match(html, new RegExp(`id="${id}"`), id);
  }
});
