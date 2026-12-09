import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildReportModel } from '../src/report.js';
import { makeSampleLeaf, SAMPLE_NAME } from '../src/sample.js';
import { clampView, zoomAt } from '../src/zoom.js';
import { COLS } from '../src/record.js';
import { instantiateCore } from '../src/core_wasm.js';
import { analyzeRule } from '../src/rule_engine.js';
import { workSize } from '../src/pipeline.js';
import { buildRecord, toCsv, toJsonl, toRecord32 } from '../src/record.js';
import { analyzeRgb } from '../src/analyze.js';
import { createCoreBackend } from '../src/core_wasm.js';
import { createJsBackend } from '../src/postprocess.js';
import { qcItems } from '../src/qc_text.js';

const WEB = fileURLToPath(new URL('..', import.meta.url));
const WASM = fileURLToPath(new URL('../../rust/target/wasm32-unknown-unknown/release/lt_core.wasm', import.meta.url));

// ── 비진단 금지어 검사(목록: nondiag_words.mjs) ─────────────────────
import { scanText } from './nondiag_words.mjs';

function listFiles(dir, re = /\.(js|mjs|html|css|json|webmanifest|svg)$/) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) out.push(...listFiles(p, re));
    else if (re.test(name)) out.push(p);
  }
  return out;
}

const RUST_SRC = fileURLToPath(new URL('../../rust/lt_core/src/', import.meta.url));

test('web/public, web/src and Rust core strings contain no diagnosis, disease, pest or treatment wording', () => {
  const files = [...listFiles(join(WEB, 'public')), ...listFiles(join(WEB, 'src'))];
  // Rust 코어에서 화면·기록으로 넘어오는 문구(QC 이름, 오류 문구, 기록 값)도 같은 기준
  if (existsSync(RUST_SRC)) files.push(...listFiles(RUST_SRC, /\.rs$/));
  const hits = [];
  for (const file of files) for (const w of scanText(readFileSync(file, 'utf8'))) hits.push(`${file}: ${w}`);
  assert.ok(files.some((f) => f.endsWith('.rs')), 'Rust 소스도 검사 대상');
  assert.deepEqual(hits, []);
});

test('the scanner itself catches forbidden words but not the negating notices', () => {
  assert.deepEqual(scanText('이 잎은 역병입니다. 살균제를 뿌리세요.').sort(), ['병입니다', '살균제', '역병'].sort());
  assert.deepEqual(scanText('진단 결과: 중증'), ['진단 결과', '중증', '진단']);
  assert.deepEqual(scanText('진단 도구가 아닙니다. 병명을 알려 주거나 방제 방법을 권하지 않습니다.'), []);
});

// ── 내장 합성 샘플 ────────────────────────────────────────────────
test('synthetic sample leaf is deterministic, in bounds and has leaf, lesion and paper colours', async () => {
  const a = await makeSampleLeaf();
  const b = await makeSampleLeaf();
  assert.equal(a.name, SAMPLE_NAME);
  assert.equal(a.rgb.length, a.width * a.height * 3);
  assert.ok(a.width >= 64 && a.height >= 64 && Math.max(a.width, a.height) <= 8192);
  assert.equal(a.sha256, b.sha256);
  assert.match(a.sha256, /^[0-9a-f]{64}$/);
  const px = (x, y) => Array.from(a.rgb.subarray((y * a.width + x) * 3, (y * a.width + x) * 3 + 3));
  const [r0, g0] = px(5, 5); // 종이
  assert.ok(r0 > 180 && g0 > 180);
  const [r1, g1, b1] = px(a.width >> 1, a.height >> 1); // 잎 가운데(초록이 가장 큼)
  assert.ok(g1 > r1 && g1 > b1);
});

// ── 줌·팬 계산 ───────────────────────────────────────────────────
test('zoom keeps the point under the cursor fixed and pan stays inside the image', () => {
  const v = zoomAt({ scale: 1, x: 0, y: 0 }, 2, 100, 50, 400, 300);
  assert.equal(v.scale, 2);
  // 화면 (100, 50) 아래 내용 좌표가 그대로
  assert.equal((100 - v.x) / v.scale, 100);
  assert.equal((50 - v.y) / v.scale, 50);
  assert.deepEqual(zoomAt({ scale: 1, x: 0, y: 0 }, 0.2, 10, 10, 400, 300), { scale: 1, x: 0, y: 0 }); // 1배 아래로 안 줄임
  assert.equal(zoomAt({ scale: 6, x: 0, y: 0 }, 4, 0, 0, 400, 300).scale, 8); // 최대 8배
  assert.deepEqual(clampView({ scale: 2, x: 50, y: -900 }, 400, 300), { scale: 2, x: 0, y: -300 });
});

// ── 인쇄 리포트 모델 ──────────────────────────────────────────────
test('report model carries time, SHA-256s, QC nine, 32-column summary and the non-diagnostic notice', () => {
  const record32 = Object.fromEntries(COLS.map((c) => [c, null]));
  Object.assign(record32, {
    schema_version: 2, result_id: 'a'.repeat(16), run_id: 'b'.repeat(12), ts_utc: '2026-12-09T06:00:00+00:00',
    file_path: 'leaf.jpg', file_sha256: 'f'.repeat(64), params_hash: '21128d3a782ada10', status: 'ok', ratio_pct: 12.5,
    ratio_lo: 10.1, ratio_hi: 14.2, lesion_count: 3, grade: 'G2', qc_flags: 'BLUR,MULTI_LEAF', disclaimer_code: 'NON_DIAGNOSTIC_V1',
    engine: 'wasm_unet', model_sha: 'e'.repeat(64), leaf_px: 1000, lesion_px: 125, image_w: 1200, image_h: 900, work_w: 1024, work_h: 768,
    extra_json: JSON.stringify({ profile_version: 'tomato_v1', qc_flags_available: true }),
  });
  const m = buildReportModel({ record32, qcFlags: ['BLUR', 'MULTI_LEAF'], gate: null });
  assert.equal(m.disclaimerCode, 'NON_DIAGNOSTIC_V1');
  assert.match(m.notice, /진단 도구가 아닙니다/);
  assert.equal(m.modelSha, 'e'.repeat(64));
  assert.equal(m.fileSha, 'f'.repeat(64));
  assert.equal(m.paramsHash, '21128d3a782ada10');
  assert.equal(m.profileVersion, 'tomato_v1');
  assert.equal(m.qc.length, 9);
  assert.equal(m.verdict, 'exclude');
  assert.ok(m.summary.some(([k, v]) => k === 'ratio_pct' && v === '12.5'));
  assert.ok(m.summary.every(([k]) => COLS.includes(k)));
  assert.match(m.measuredAt, /2026-12-09/);
  const off = buildReportModel({ record32: { ...record32, extra_json: '{"qc_flags_available":false}' }, qcFlags: null, gate: null });
  assert.equal(off.verdict, 'off');
});

// ── 규칙 엔진(모델 없을 때) ─────────────────────────────────────────
test('rule engine fallback: lt_analyze gives a 32-column wasm_rule record and work-size masks', { skip: !existsSync(WASM) && 'lt_core.wasm not built' }, async () => {
  const ex = await instantiateCore(readFileSync(WASM));
  const image = await makeSampleLeaf();
  const r = analyzeRule(ex, image, { file_path: image.name, file_sha256: image.sha256, result_id: 'c'.repeat(16), run_id: 'd'.repeat(12), ts_utc: '2026-12-09T06:00:00+00:00' });
  const [tw, th] = workSize(image.width, image.height);
  assert.equal(r.workW, tw);
  assert.equal(r.workH, th);
  assert.equal(r.work.length, tw * th * 3);
  for (const k of ['leaf', 'lo', 'mid', 'hi']) assert.equal(r.masks[k].length, tw * th, k);
  assert.equal(r.masks.confidence, null);
  assert.deepEqual(Object.keys(r.record32), [...COLS]);
  assert.equal(r.record32.engine, 'wasm_rule');
  assert.ok(Array.isArray(r.qcFlags));
  assert.equal(r.quant.status, r.record32.status);
  assert.equal(r.quant.status, 'ok');
  assert.ok(r.quant.ratio_pct > 0);
});

// ── 실제로 만들어지는 내보내기·리포트 문구(앱 생성 출력) 비진단 검사 ─────────────
async function generatedOutputs(backend, ex = null) {
  const image = await makeSampleLeaf();
  const runModel = async (x, H, W) => {
    const hw = H * W, o = new Float32Array(3 * hw);
    for (let y = 0; y < H; y++) for (let z = 0; z < W; z++) {
      const r = Math.hypot((y - H / 2) / 0.38, (z - W / 2) / 0.3) / H, i = y * W + z;
      o[i] = r > 1 ? 5 : -5; o[hw + i] = r <= 1 ? 5 : -5; o[2 * hw + i] = Math.hypot(y - H / 2, z - W / 2) < 12 ? 9 : -9;
    }
    return o;
  };
  const res = await analyzeRgb(image, { backend, runModel, inputHW: [256, 256], meta: { file_path: image.name, model_sha: 'e'.repeat(64) } });
  const engine = { modelSha256: 'e'.repeat(64), threads: 4, isolated: true, ortVersion: '1.31.1', inputHW: [256, 256] };
  const rec = buildRecord({ file: { name: image.name, sha256: image.sha256 }, image, result: res, engine, backendName: backend.name, meanConfidence: 0.9 });
  const r32 = res.record32 || toRecord32(rec);
  const model = buildReportModel({ record32: r32, qcFlags: res.qcFlags, gate: null });
  const out = [JSON.stringify(rec), toCsv([r32]), toJsonl([r32]), JSON.stringify(model), JSON.stringify(qcItems(res.qcFlags)), JSON.stringify(qcItems([
    'BLUR', 'OVEREXP', 'LOW_CHROMA', 'SPECULAR', 'MULTI_LEAF', 'BG_NONUNIFORM', 'LEAF_TOUCHES_BORDER', 'GRADE_AMBIG', 'GATE_ZEROED']))];
  if (ex) out.push(JSON.stringify(analyzeRule(ex, image, { file_path: image.name }).record32));
  return out.join(String.fromCharCode(10));
}

test('generated exports and report text (JS fallback) pass the non-diagnostic scan', async () => {
  assert.deepEqual(scanText(await generatedOutputs(createJsBackend())), []);
});

test('generated exports and report text (Rust core, U-Net and rule engine) pass the non-diagnostic scan', { skip: !existsSync(WASM) && 'lt_core.wasm not built' }, async () => {
  const ex = await instantiateCore(readFileSync(WASM));
  assert.deepEqual(scanText(await generatedOutputs(createCoreBackend(ex), ex)), []);
});
