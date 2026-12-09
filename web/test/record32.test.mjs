import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { analyzeRgb } from '../src/analyze.js';
import { createCoreBackend, instantiateCore } from '../src/core_wasm.js';
import { createJsBackend } from '../src/postprocess.js';
import { buildRecord, COLS, csvCell, newId, toCsv, toJsonl, toRecord32 } from '../src/record.js';

const WASM = fileURLToPath(new URL('../../rust/target/wasm32-unknown-unknown/release/lt_core.wasm', import.meta.url));
const ENGINE = { modelSha256: 'e'.repeat(64), threads: 4, isolated: true, ortVersion: '1.31.1', inputHW: [256, 256] };

// 가운데 원은 잎, 그 안 작은 원은 병반이라고 답하는 가짜 모델
function fakeModel(leafR = 80, lesionR = 20) {
  return async (x, inH, inW) => {
    const hw = inH * inW;
    const out = new Float32Array(3 * hw);
    for (let y = 0; y < inH; y++) {
      for (let xx = 0; xx < inW; xx++) {
        const r = Math.hypot(y - inH / 2, xx - inW / 2);
        const i = y * inW + xx;
        out[i] = r > leafR ? 5 : -5;
        out[hw + i] = r <= leafR ? 5 : -5;
        out[2 * hw + i] = r <= lesionR ? 9 : -9;
      }
    }
    return out;
  };
}

function grayImage(w = 300, h = 200) {
  return { rgb: new Uint8Array(w * h * 3).fill(120), width: w, height: h };
}

test('COLS has the 32 columns in constants.py order', () => {
  assert.equal(COLS.length, 32);
  assert.equal(COLS[0], 'schema_version');
  assert.equal(COLS[27], 'extra_json');
  assert.equal(COLS[31], 'model_sha');
});

test('newId gives lowercase hex of the asked length', () => {
  assert.match(newId(16), /^[0-9a-f]{16}$/);
  assert.match(newId(12), /^[0-9a-f]{12}$/);
});

test('csvCell guards formulas, quotes separators and writes None as empty', () => {
  assert.equal(csvCell(null), '');
  assert.equal(csvCell(undefined), '');
  assert.equal(csvCell('=SUM(A1)'), "'=SUM(A1)");
  assert.equal(csvCell('+1'), "'+1");
  assert.equal(csvCell('-x'), "'-x");
  assert.equal(csvCell('@a'), "'@a");
  assert.equal(csvCell('=x', false), '=x');
  assert.equal(csvCell('a,b'), '"a,b"');
  assert.equal(csvCell('say "hi"'), '"say ""hi"""');
  assert.equal(csvCell('l1\nl2'), '"l1\nl2"');
  assert.equal(csvCell(6.25), '6.25');
  assert.equal(csvCell(0), '0');
});

test('js fallback: 32-column record, honest QC state, CSV and JSONL', async () => {
  const image = grayImage();
  const res = await analyzeRgb(image, { backend: createJsBackend(), runModel: fakeModel(), inputHW: [256, 256] });
  assert.equal(res.qcFlags, null);
  assert.equal(res.record32, null);
  const rec = buildRecord({
    file: { name: 'a.jpg', sha256: 'f'.repeat(64) }, image, result: res, engine: ENGINE,
    backendName: 'js', meanConfidence: 0.9,
  });
  const r32 = toRecord32(rec, { resultId: 'a'.repeat(16), runId: 'b'.repeat(12), sampleId: '=S1' });
  assert.deepEqual(Object.keys(r32), [...COLS]);
  assert.equal(r32.qc_flags, '');
  assert.equal(r32.px_per_cm, null);
  assert.equal(r32.params_hash, '21128d3a782ada10');
  const extra = JSON.parse(r32.extra_json);
  assert.equal(extra.qc_flags_available, false);
  assert.equal(extra.qc_flags_missing.length, 9);

  const csv = toCsv([r32]);
  assert.notEqual(csv.charCodeAt(0), 0xfeff);
  assert.ok(csv.startsWith(`${COLS.join(',')}\r\n`));
  assert.ok(csv.includes(",'=S1,"));
  const jsonl = toJsonl([r32]);
  assert.deepEqual(JSON.parse(jsonl.trim()), r32);
});

test('no leaf keeps ratios and grade null, not zero', async () => {
  const res = await analyzeRgb(grayImage(), { backend: createJsBackend(), runModel: fakeModel(0, 0), inputHW: [256, 256] });
  assert.equal(res.quant.status, 'no_leaf');
  const rec = buildRecord({
    file: { name: 'b.jpg', sha256: 'f'.repeat(64) }, image: grayImage(), result: res, engine: ENGINE,
    backendName: 'js', meanConfidence: 0.5,
  });
  const r32 = toRecord32(rec);
  for (const k of ['ratio_pct', 'ratio_lo', 'ratio_hi', 'grade']) assert.equal(r32[k], null, k);
  const row = toCsv([r32]).split('\r\n')[1].split(',');
  assert.equal(row[COLS.indexOf('ratio_pct')], '');
});

test('analyzeRgb hands timings and caller meta to analyzeUnet', async () => {
  let seen = null;
  const backend = {
    ...createJsBackend(),
    analyzeUnet(logits, inH, inW, work, w, h, meta) {
      seen = meta;
      const r = createJsBackend().analyzeUnet(logits, inH, inW, work, w, h);
      return { ...r, qcFlags: ['BLUR'], record32: { engine: 'wasm_unet' } };
    },
  };
  const res = await analyzeRgb(grayImage(), {
    backend, runModel: fakeModel(), inputHW: [256, 256], meta: { model_sha: 'e'.repeat(64), file_path: 'a.jpg' },
  });
  assert.deepEqual(res.qcFlags, ['BLUR']);
  assert.equal(res.record32.engine, 'wasm_unet');
  assert.equal(seen.image_w, 300);
  assert.equal(seen.image_h, 200);
  assert.equal(seen.model_sha, 'e'.repeat(64));
  for (const k of ['preprocess_ms', 'ort_infer_ms', 'decode_resize_ms']) assert.ok(Number.isFinite(seen[k]), k);
  const rec = buildRecord({
    file: { name: 'a.jpg', sha256: 'f'.repeat(64) }, image: grayImage(), result: res, engine: ENGINE,
    backendName: 'rust', meanConfidence: 0.9,
  });
  assert.equal(rec.qc_flags, 'BLUR');
  assert.equal(rec.extra.qc_flags_available, true);
  assert.equal(rec.extra.qc_flags_missing, undefined);
});

test('rust core lt_unet_post fills QC, masks and the 32-column record', { skip: !existsSync(WASM) && 'lt_core.wasm not built' }, async () => {
  const backend = createCoreBackend(await instantiateCore(readFileSync(WASM)));
  const image = grayImage();
  const meta = {
    model_sha: 'e'.repeat(64), file_path: 'a.jpg', file_sha256: 'f'.repeat(64), result_id: 'a'.repeat(16),
    run_id: 'b'.repeat(12), ts_utc: '2026-12-09T00:00:00+00:00', wasm_threads: 4, cross_origin_isolated: true,
    ort_web_version: '1.31.1',
  };
  const res = await analyzeRgb(image, { backend, runModel: fakeModel(), inputHW: [256, 256], meta });
  const js = await analyzeRgb(image, { backend: createJsBackend(), runModel: fakeModel(), inputHW: [256, 256] });
  assert.ok(Array.isArray(res.qcFlags));
  assert.deepEqual(Object.keys(res.record32), [...COLS]);
  assert.equal(res.record32.engine, 'wasm_unet');
  assert.equal(res.record32.model_sha, 'e'.repeat(64));
  assert.equal(res.record32.image_w, 300);
  assert.equal(res.record32.qc_flags, res.qcFlags.join(','));
  const extra = JSON.parse(res.record32.extra_json);
  for (const k of ['grade_ambig', 'ort_infer_ms', 'decode_resize_ms', 'mean_confidence', 'model_sha16', 'postprocess',
    'wasm_threads', 'cross_origin_isolated', 'ort_web_version', 'unet_input_hw', 'qc_flags_available',
    'profile_version', 'specular_ratio', 'multi_leaf_count']) assert.ok(k in extra, k);
  assert.equal(extra.qc_flags_available, true);
  // 같은 logits면 JS 경로와 마스크·정량이 같다(같은 float32 식)
  for (const k of ['leaf', 'lo', 'mid', 'hi', 'lesionProb']) assert.deepEqual(res.masks[k], js.masks[k], k);
  assert.deepEqual(res.masks.confidence, js.masks.confidence);
  assert.deepEqual(res.quant, js.quant);
});
