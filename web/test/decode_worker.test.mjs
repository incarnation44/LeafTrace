// 사진 디코드·작업 크기 축소를 Worker로 옮긴 경로 시험.
// - Worker 축소 결과는 pipeline.resizeAreaInt와 같다.
// - 축소된 사진으로 analyzeRgb를 돌려도 원본으로 돌린 결과(마스크·정량·32열 기록 값)와 같다.
// - Worker는 RGB 버퍼를 Transferable로 넘긴다.
// - Worker가 없거나 실패하면 메인 스레드 디코드로 돌아간다.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { analyzeRgb } from '../src/analyze.js';
import { createDecoder } from '../src/decode_client.js';
import { handleDecodeMessage } from '../src/decode_worker.js';
import { ImageError, reduceToWork } from '../src/image.js';
import { resizeAreaInt, workSize } from '../src/pipeline.js';
import { createJsBackend } from '../src/postprocess.js';
import { createCoreBackend, instantiateCore } from '../src/core_wasm.js';
import { buildRecord, toRecord32 } from '../src/record.js';

const WASM = fileURLToPath(new URL('../../rust/target/wasm32-unknown-unknown/release/lt_core.wasm', import.meta.url));

function bigLeaf(w = 2100, h = 1500) {
  const rgb = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      const r = Math.hypot((x - w / 2) / (w * 0.35), (y - h / 2) / (h * 0.35));
      const spot = Math.hypot(x - w * 0.45, y - h * 0.5) < w * 0.05;
      if (r > 1) { rgb[i] = 235; rgb[i + 1] = 232; rgb[i + 2] = 228; }
      else if (spot) { rgb[i] = 120; rgb[i + 1] = 80; rgb[i + 2] = 40; }
      else { rgb[i] = 60 + (x % 7); rgb[i + 1] = 140 + (y % 5); rgb[i + 2] = 50; }
    }
  }
  return { rgb, width: w, height: h, name: 'big.png', sha256: 'f'.repeat(64) };
}

const fakeModel = async (x, H, W) => {
  const hw = H * W, o = new Float32Array(3 * hw);
  for (let y = 0; y < H; y++) for (let z = 0; z < W; z++) {
    const r = Math.hypot((y - H / 2) / 0.35, (z - W / 2) / 0.35) / H, i = y * W + z;
    o[i] = r > 1 ? 5 : -5; o[hw + i] = r <= 1 ? 5 : -5;
    o[2 * hw + i] = Math.hypot(y - H / 2, z - W * 0.45) < 10 ? 9 : -9;
  }
  return o;
};

const TIMING_COLS = ['decode_resize_ms', 'preprocess_ms', 'ort_infer_ms', 'analyze_ms', 'ts_utc', 'result_id', 'run_id', 'extra_json'];
const stripTimings = (r) => Object.fromEntries(Object.entries(r).filter(([k]) => !TIMING_COLS.includes(k)));

test('reduceToWork matches resizeAreaInt and keeps the original size', () => {
  const img = bigLeaf();
  const [tw, th] = workSize(img.width, img.height);
  const red = reduceToWork(img, () => 0);
  assert.equal(red.width, img.width);
  assert.equal(red.height, img.height);
  assert.equal(red.workW, tw);
  assert.equal(red.workH, th);
  assert.deepEqual(red.rgb, resizeAreaInt(img.rgb, img.width, img.height, tw, th));
  assert.equal(red.name, img.name);
  assert.equal(red.sha256, img.sha256);
  assert.equal(typeof red.resizeMs, 'number');
  // 이미 작업 크기면 복사 없이 그대로
  const small = { rgb: new Uint8Array(30 * 20 * 3), width: 30, height: 20 };
  const s = reduceToWork(small);
  assert.equal(s.rgb, small.rgb);
  assert.equal(s.workW, 30);
});

test('analyzeRgb on a pre-reduced image equals the full image result (js backend)', async () => {
  const img = bigLeaf();
  const full = await analyzeRgb(img, { backend: createJsBackend(), runModel: fakeModel, inputHW: [256, 256] });
  const red = reduceToWork(img);
  const pre = await analyzeRgb(red, { backend: createJsBackend(), runModel: fakeModel, inputHW: [256, 256] });
  assert.equal(pre.workW, full.workW);
  assert.equal(pre.workH, full.workH);
  assert.deepEqual(pre.work, full.work);
  for (const k of ['leaf', 'lo', 'mid', 'hi']) assert.deepEqual(pre.masks[k], full.masks[k], k);
  assert.deepEqual(pre.quant, full.quant);
  assert.equal(pre.timings.resize_ms, red.resizeMs);
  const engine = { modelSha256: 'e'.repeat(64), threads: 4, isolated: true, ortVersion: '1.31.1', inputHW: [256, 256] };
  const rec = (image, result) => stripTimings(toRecord32(buildRecord({
    file: { name: image.name, sha256: image.sha256 }, image, result, engine, backendName: 'js', meanConfidence: 0.9,
    now: new Date('2026-12-10T00:00:00Z'),
  }), { resultId: 'a'.repeat(16), runId: 'b'.repeat(12) }));
  const a = rec(img, full), b = rec(red, pre);
  assert.equal(b.image_w, img.width);
  assert.equal(b.image_h, img.height);
  assert.deepEqual(b, a);
});

test('analyzeRgb on a pre-reduced image keeps the 32-column record (rust wasm backend)', { skip: !existsSync(WASM) && 'lt_core.wasm not built' }, async () => {
  const ex = await instantiateCore(readFileSync(WASM));
  const backend = createCoreBackend(ex);
  const img = bigLeaf();
  const meta = { file_path: img.name, file_sha256: img.sha256, model_sha: 'e'.repeat(64), result_id: 'c'.repeat(16), run_id: 'd'.repeat(12), ts_utc: '2026-12-10T00:00:00+00:00' };
  const full = await analyzeRgb(img, { backend, runModel: fakeModel, inputHW: [256, 256], meta });
  const pre = await analyzeRgb(reduceToWork(img), { backend, runModel: fakeModel, inputHW: [256, 256], meta });
  assert.equal(pre.record32.image_w, img.width);
  assert.equal(pre.record32.image_h, img.height);
  assert.deepEqual(stripTimings(pre.record32), stripTimings(full.record32));
  assert.deepEqual(pre.qcFlags, full.qcFlags);
});

test('worker handler transfers the RGB buffer and reports decode errors by code', async () => {
  const posted = [];
  const post = (msg, transfer) => posted.push({ msg, transfer });
  const rgb = new Uint8Array(12);
  const decode = async () => ({ rgb, width: 2, height: 2, workW: 2, workH: 2, name: 'a.png', sha256: '0'.repeat(64), resizeMs: 0 });
  await handleDecodeMessage({ id: 7, file: {} }, { decode, post });
  assert.equal(posted[0].msg.id, 7);
  assert.equal(posted[0].msg.ok, true);
  assert.equal(posted[0].msg.image.rgb, rgb);
  assert.deepEqual(posted[0].transfer, [rgb.buffer]);
  await handleDecodeMessage({ id: 8, file: {} }, { decode: async () => { throw new ImageError('ERR_IMAGE_TOO_LARGE'); }, post });
  assert.deepEqual(posted[1].msg, { id: 8, ok: false, code: 'ERR_IMAGE_TOO_LARGE' });
  assert.deepEqual(posted[1].transfer, []);
  await handleDecodeMessage({ id: 9, file: {} }, { decode: async () => { throw new Error('boom'); }, post });
  assert.equal(posted[2].msg.code, 'ERR_DECODE_FAILED');
});

class FakeWorker {
  constructor(reply) { this.reply = reply; this.listeners = {}; this.sent = []; this.terminated = false; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  postMessage(msg) {
    this.sent.push(msg);
    queueMicrotask(() => this.reply(this, msg));
  }
  emit(type, ev) { for (const fn of this.listeners[type] || []) fn(ev); }
  terminate() { this.terminated = true; }
}

const localImage = { rgb: new Uint8Array(3), width: 1, height: 1, workW: 1, workH: 1, name: 'local', sha256: '1'.repeat(64), resizeMs: 0 };

test('decoder uses the worker and maps error codes back to ImageError', async () => {
  const w = new FakeWorker((self, msg) => {
    if (msg.file.name === 'bad') self.emit('message', { data: { id: msg.id, ok: false, code: 'ERR_DECODE_FAILED' } });
    else self.emit('message', { data: { id: msg.id, ok: true, image: { ...localImage, name: msg.file.name } } });
  });
  const dec = createDecoder({ makeWorker: () => w, localDecode: async () => assert.fail('local decode must not run') });
  const img = await dec.decode({ name: 'ok.png' });
  assert.equal(img.name, 'ok.png');
  assert.equal(dec.mode, 'worker');
  await assert.rejects(() => dec.decode({ name: 'bad' }), (e) => e instanceof ImageError && e.code === 'ERR_DECODE_FAILED');
});

test('decoder falls back to main-thread decode when the worker cannot start or crashes', async () => {
  const noWorker = createDecoder({ makeWorker: () => { throw new Error('no Worker'); }, localDecode: async () => localImage });
  assert.equal(await noWorker.decode({ name: 'x' }), localImage);
  assert.equal(noWorker.mode, 'main');

  const crash = new FakeWorker((self) => self.emit('error', new Event('error')));
  let localCalls = 0;
  const dec = createDecoder({ makeWorker: () => crash, localDecode: async () => { localCalls++; return localImage; } });
  assert.equal(await dec.decode({ name: 'y' }), localImage);
  assert.equal(crash.terminated, true);
  assert.equal(dec.mode, 'main');
  // 한 번 실패하면 다음부터는 바로 메인 스레드
  assert.equal(await dec.decode({ name: 'z' }), localImage);
  assert.equal(localCalls, 2);
});
