// Python 대조 시험용 진입점. tests/test_web_parity.py가 호출한다.
// 사용법: node parity_cli.mjs <작업 폴더>
//   <폴더>/spec.json 의 cases를 차례로 계산해 결과를 <폴더>/out_<id>_<이름>.bin 과 out.json으로 쓴다.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import * as P from '../src/pipeline.js';
import { createCoreBackend, instantiateCore, unetPost } from '../src/core_wasm.js';
import { createJsBackend } from '../src/postprocess.js';
import { buildRecord, COLS, PARAMS_HASH, PROFILE_VERSION, toCsv, toJsonl, toRecord32 } from '../src/record.js';

const dir = process.argv[2];
if (!dir) {
  console.error('usage: node parity_cli.mjs <dir>');
  process.exit(2);
}
const spec = JSON.parse(readFileSync(join(dir, 'spec.json'), 'utf8'));

// spec.wasm(lt_core.wasm 경로)이 있으면 Rust 코어 연산(unet_post)도 돌린다.
const core = spec.wasm ? await instantiateCore(readFileSync(spec.wasm)) : null;

const TYPES = { u8: Uint8Array, f32: Float32Array };
const load = (name, dtype) => {
  const buf = readFileSync(join(dir, name));
  const T = TYPES[dtype];
  return new T(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const save = (id, name, arr) => writeFileSync(join(dir, `out_${id}_${name}.bin`), Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));

const results = {
  constants: {
    WORK_LONG_SIDE_PX: P.WORK_LONG_SIDE_PX,
    MIN_SHORT_SIDE_PX: P.MIN_SHORT_SIDE_PX,
    MAX_LONG_SIDE_PX: P.MAX_LONG_SIDE_PX,
    MIN_LEAF_AREA_RATIO: P.MIN_LEAF_AREA_RATIO,
    GRADE_EDGES: P.GRADE_EDGES,
    GRADE_LABELS: P.GRADE_LABELS,
    UNET_INPUT_SIZE: P.UNET_INPUT_SIZE,
    IMAGENET_MEAN: P.IMAGENET_MEAN,
    IMAGENET_STD: P.IMAGENET_STD,
    LESION_LO_THR: P.LESION_LO_THR,
    LESION_HI_THR: P.LESION_HI_THR,
    COLS,
    PARAMS_HASH,
    PROFILE_VERSION,
  },
  cases: {},
};

for (const c of spec.cases) {
  const a = c.args || {};
  switch (c.op) {
    case 'work_size':
      results.cases[c.id] = a.dims.map(([w, h]) => P.workSize(w, h));
      break;
    case 'letterbox':
      results.cases[c.id] = a.dims.map(([h, w, oh, ow]) => {
        const b = P.letterboxBox(h, w, oh, ow);
        return [b.padH, b.padW, b.top, b.left];
      });
      break;
    case 'border_fill':
      results.cases[c.id] = P.borderFill(load(c.input, 'u8'), a.w, a.h);
      break;
    case 'round6':
      results.cases[c.id] = a.values.map((v) => P.roundPy6(v));
      break;
    case 'resize_area_int':
      save(c.id, 'rgb', P.resizeAreaInt(load(c.input, 'u8'), a.src_w, a.src_h, a.w, a.h));
      break;
    case 'preprocess':
      save(c.id, 'x', P.preprocess(load(c.input, 'u8'), a.src_w, a.src_h, a.out_h, a.out_w));
      break;
    case 'softmax':
      save(c.id, 'p', P.softmax(load(c.input, 'f32'), a.h, a.w));
      break;
    case 'decode': {
      const m = P.decodeMasks(load(c.input, 'f32'), a.in_h, a.in_w, a.out_h, a.out_w);
      for (const k of ['leaf', 'lo', 'mid', 'hi']) save(c.id, k, m[k]);
      save(c.id, 'confidence', m.confidence);
      break;
    }
    case 'quantify': {
      const n = a.w * a.h;
      const all = load(c.input, 'u8');
      const part = (i) => all.subarray(i * n, (i + 1) * n);
      results.cases[c.id] = P.quantifyMasks(part(0), part(1), part(2), part(3), a.w, a.h);
      break;
    }
    case 'pipeline': {
      // 원본 RGB → 작업 크기 → 입력 텐서. 모델 출력(logits)은 Python이 미리 계산해 넘긴다.
      const rgb = load(c.input, 'u8');
      const [tw, th] = P.workSize(a.src_w, a.src_h);
      const work = P.resizeAreaInt(rgb, a.src_w, a.src_h, tw, th);
      save(c.id, 'x', P.preprocess(work, tw, th, a.in_h, a.in_w));
      const probs = P.softmax(load(c.logits, 'f32'), a.in_h, a.in_w);
      const m = P.decodeMasks(probs, a.in_h, a.in_w, th, tw);
      results.cases[c.id] = {
        work: [tw, th],
        ...P.quantifyMasks(m.leaf, m.lo, m.mid, m.hi, tw, th),
        mean_confidence: P.meanConfidence(m.confidence, m.leaf),
      };
      save(c.id, 'mid', m.mid);
      break;
    }
    case 'unet_post': {
      // 작업 RGB + logits → Rust lt_unet_post. 마스크·확률은 파일로, 기록·정량·QC는 JSON으로.
      if (!core) throw new Error('unet_post needs spec.wasm');
      const r = unetPost(core, load(c.logits, 'f32'), a.in_h, a.in_w, load(c.input, 'u8'), a.w, a.h, a.meta || {});
      for (const k of ['leaf', 'lo', 'mid', 'hi', 'confidence']) save(c.id, k, r.masks[k]);
      results.cases[c.id] = { record: r.record32, quant: r.quant, qc_flags: r.qcFlags };
      break;
    }
    case 'record_csv': {
      // 웹이 만드는 32열 기록(JS 후처리, 있으면 Rust 코어)을 CSV(안전/원본)·JSONL로 쓴다.
      const work = load(c.input, 'u8');
      const logits = load(c.logits, 'f32');
      const image = { width: a.w, height: a.h };
      const engine = { modelSha256: 'e'.repeat(64), threads: 4, isolated: true, ortVersion: '1.31.1', inputHW: [a.in_h, a.in_w] };
      const backends = [createJsBackend()];
      if (core) backends.push(createCoreBackend(core));
      const recs = [];
      for (const [k, row] of a.rows.entries()) {
        const backend = backends[k % backends.length];
        const lg = row.no_leaf ? logits.map((v, i) => (i < a.in_h * a.in_w ? 9 : -9)) : logits;
        const out = backend.analyzeUnet(lg, a.in_h, a.in_w, work, a.w, a.h, {
          result_id: row.result_id, run_id: a.run_id, ts_utc: '2026-12-09T00:00:00+00:00', file_path: row.file_path,
          file_sha256: 'f'.repeat(64), sample_id: row.sample_id, leaf_id: row.leaf_id, condition: row.condition,
          model_sha: engine.modelSha256, ort_infer_ms: 1.25, preprocess_ms: 0.5, decode_resize_ms: 0, wasm_threads: 4,
          cross_origin_isolated: true, ort_web_version: '1.31.1', image_w: a.w, image_h: a.h,
        });
        if (out.record32) {
          recs.push(out.record32);
          continue;
        }
        const result = { ...out, workW: a.w, workH: a.h, timings: { analyze_ms: 2.5, ort_infer_ms: 1.25, resize_ms: 0 } };
        const rec = buildRecord({
          file: { name: row.file_path, sha256: 'f'.repeat(64) }, image, result, engine, backendName: backend.name,
          meanConfidence: P.meanConfidence(out.masks.confidence, out.masks.leaf), now: new Date('2026-12-09T00:00:00Z'),
        });
        recs.push(toRecord32(rec, { resultId: row.result_id, runId: a.run_id, sampleId: row.sample_id, leafId: row.leaf_id, condition: row.condition }));
      }
      writeFileSync(join(dir, `out_${c.id}_safe.csv`), toCsv(recs));
      writeFileSync(join(dir, `out_${c.id}_raw.csv`), toCsv(recs, { spreadsheetSafe: false }));
      writeFileSync(join(dir, `out_${c.id}.jsonl`), toJsonl(recs));
      results.cases[c.id] = { n: recs.length, engines: recs.map((r) => JSON.parse(r.extra_json).postprocess) };
      break;
    }
    default:
      throw new Error(`unknown op ${c.op}`);
  }
}
writeFileSync(join(dir, 'out.json'), JSON.stringify(results));
