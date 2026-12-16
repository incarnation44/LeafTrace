// 배포 폴더(dist/)를 만든다.
//   node scripts/build.mjs [--model <모델.onnx 경로>] [--wasm <lt_core.wasm 경로>] [--out <폴더>]
// 모델은 저장소에 넣지 않는다. --model(또는 LEAFTRACE_WEB_MODEL)을 주면 dist/model/로 복사하고
// config.json에 SHA-256을 적는다. 주지 않으면 config.json의 modelUrl을 그대로 쓴다.
// public/config.json에 고정한 배포 모델 해시(ADR-015)와 다르면 멈춘다. 실험용 다른 모델은 --allow-other-model.
// --wasm(또는 LEAFTRACE_CORE_WASM)을 주면 Rust 코어를 dist/wasm/에 넣고 후처리를 'wasm'(QC 9종)으로
// 켠다. 주지 않으면 JS 후처리(QC 미계산)로 빌드한다(Rust 없는 CI web job도 그대로 통과).
import { createHash } from 'node:crypto';
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MAX_ASSET_BYTES = 25 * 1024 * 1024; // Cloudflare 정적 자산 파일당 한도
const ORT_FILES = ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];
const MODEL_REL = 'model/leaftrace_unet.onnx';

function arg(name) {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : undefined;
}

const out = resolve(arg('--out') || join(ROOT, 'dist'));
const modelPath = arg('--model') || process.env.LEAFTRACE_WEB_MODEL;
const wasmPath = arg('--wasm') || process.env.LEAFTRACE_CORE_WASM;
const CORE_WASM_REL = 'wasm/lt_core.wasm';

const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');

function listFiles(dir) {
  const res = [];
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) res.push(...listFiles(p));
    else res.push(p);
  }
  return res;
}

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
cpSync(join(ROOT, 'public'), out, { recursive: true });
cpSync(join(ROOT, 'src'), join(out, 'src'), { recursive: true });

const ortDist = join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const ortVersion = JSON.parse(readFileSync(join(ROOT, 'node_modules', 'onnxruntime-web', 'package.json'), 'utf8')).version;
const ortRelDir = `ort/${ortVersion}`;
mkdirSync(join(out, ortRelDir), { recursive: true });
for (const f of ORT_FILES) cpSync(join(ortDist, f), join(out, ortRelDir, f));

const config = JSON.parse(readFileSync(join(ROOT, 'public', 'config.json'), 'utf8'));
config.ortBaseUrl = `./${ortRelDir}/`;
// 모델 해시는 public/config.json의 배포 모델 고정값과 대조한다(다르면 중단).
// Rust WASM 코어 해시는 빌드 산출물 기록용이다: 이 빌드에 넣은 파일의 해시를
// config.json에 기록해 브라우저 로드 시 대조하지만, 배포 기록 기준 해시와의 일치 여부는
// 별도로 dist/wasm/lt_core.wasm과 config.json coreWasmSha256을 계산해 확인한다.
if (modelPath) {
  const buf = readFileSync(modelPath);
  const got = sha256(buf);
  if (config.modelSha256 && config.modelSha256 !== got && !process.argv.includes('--allow-other-model')) {
    console.error(`배포 모델 해시가 다릅니다: 고정 ${config.modelSha256.slice(0, 16)}…, 받은 파일 ${got.slice(0, 16)}…`);
    console.error('실험용 다른 모델이면 --allow-other-model을 붙이세요(public/config.json, ADR-015).');
    process.exit(1);
  }
  mkdirSync(join(out, 'model'), { recursive: true });
  writeFileSync(join(out, MODEL_REL), buf);
  config.modelUrl = `./${MODEL_REL}`;
  config.modelSha256 = sha256(buf);
}
if (wasmPath) {
  const buf = readFileSync(wasmPath);
  mkdirSync(join(out, 'wasm'), { recursive: true });
  writeFileSync(join(out, CORE_WASM_REL), buf);
  config.postprocess = 'wasm';
  config.wasmModuleUrl = './src/core_wasm.js';
  config.coreWasmUrl = `./${CORE_WASM_REL}`;
  config.coreWasmSha256 = sha256(buf);
}
writeFileSync(join(out, 'config.json'), `${JSON.stringify(config, null, 2)}\n`);

// 서비스 워커 미리 받기 목록과 버전(모든 파일 해시로 정함)
const files = listFiles(out)
  .map((p) => relative(out, p).split(sep).join('/'))
  .filter((p) => p !== 'sw.js' && p !== '_headers')
  .sort();
const h = createHash('sha256');
for (const f of files) h.update(f).update(readFileSync(join(out, f)));
const version = h.digest('hex').slice(0, 16);
const precache = ['./', ...files.map((f) => `./${f}`)];
const swPath = join(out, 'sw.js');
writeFileSync(swPath, readFileSync(swPath, 'utf8')
  .replace("'__BUILD_VERSION__'", JSON.stringify(version))
  .replace('__PRECACHE_LIST__', JSON.stringify(precache, null, 2)));

const sums = [];
for (const f of [...files, 'sw.js', '_headers']) {
  const p = join(out, f);
  const size = statSync(p).size;
  if (size > MAX_ASSET_BYTES) throw new Error(`${f} is ${size} bytes, over the 25 MiB asset limit`);
  sums.push(`${sha256(readFileSync(p))}  ${f}`);
}
writeFileSync(join(out, 'SHA256SUMS.txt'), `${sums.join('\n')}\n`);

console.log(JSON.stringify({
  out,
  version,
  ort_web: ortVersion,
  files: files.length + 2,
  model: modelPath ? { path: MODEL_REL, sha256: config.modelSha256 } : { url: config.modelUrl, bundled: false },
  postprocess: wasmPath ? { engine: 'wasm', path: CORE_WASM_REL, sha256: config.coreWasmSha256 } : { engine: 'js', qc: false },
}, null, 2));
