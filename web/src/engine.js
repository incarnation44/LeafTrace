// onnxruntime-web(wasm 전용 빌드) 세션 준비와 실행.

import { pickThreads } from './config.js';
import { UNET_INPUT_SIZE } from './pipeline.js';

export function toHex(buf) {
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
}

export async function sha256Hex(buf) {
  return toHex(await crypto.subtle.digest('SHA-256', buf));
}

/** 진행률을 알리며 받는다. onProgress(받은 바이트, 전체 바이트 또는 0) */
export async function fetchWithProgress(url, onProgress = () => {}, fetchImpl = fetch) {
  const res = await fetchImpl(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const ce = (res.headers?.get?.('content-encoding') || '').trim().toLowerCase();
  const compressed = ce !== '' && ce !== 'identity';
  const rawTotal = compressed ? 0 : (Number(res.headers?.get?.('content-length')) || 0);
  const total = rawTotal > 0 ? rawTotal : 0;
  if (!res.body || !res.body.getReader) {
    const buf = await res.arrayBuffer();
    onProgress(buf.byteLength, total && buf.byteLength <= total ? total : buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.byteLength;
    onProgress(got, total && got <= total ? total : 0);
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out.buffer;
}

/** 모델 입력 크기. 4차원 NCHW([N, 3, H, W])만 허용하며, 고정 [1,3,H,W]면 그대로, 기호 축이면 256. */
export function resolveInputHW(meta) {
  if (!meta || meta.shape === undefined || meta.shape === null) return [UNET_INPUT_SIZE, UNET_INPUT_SIZE];
  const shape = meta.shape;
  if (!Array.isArray(shape) || shape.length !== 4) {
    throw new Error(`예상과 다른 모델 입력 모양(4차원 [N, 3, H, W] 필요): ${JSON.stringify(shape)}`);
  }
  if (Number.isInteger(shape[1]) && shape[1] > 0 && shape[1] !== 3) {
    throw new Error(`예상과 다른 모델 입력 채널(NCHW 3채널 필요): ${JSON.stringify(shape)}`);
  }
  const dim = (v) => (Number.isInteger(v) && v > 0 ? v : UNET_INPUT_SIZE);
  return [dim(shape[2]), dim(shape[3])];
}

/**
 * ORT를 불러오고 세션을 만든다.
 * 돌려주는 값: { run(x, inH, inW) → Float32Array logits, inputHW, modelSha256, threads, isolated, ortVersion }
 */
export async function createEngine(cfg, { onProgress = () => {}, importer = (u) => import(u) } = {}) {
  const ort = await importer(new URL('ort.wasm.min.mjs', cfg.ortBaseUrl).href);
  const isolated = globalThis.crossOriginIsolated === true;
  const threads = pickThreads(cfg.numThreads, globalThis.navigator?.hardwareConcurrency, isolated);
  ort.env.wasm.wasmPaths = cfg.ortBaseUrl;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';

  const modelBuf = await fetchWithProgress(cfg.modelUrl, onProgress);
  const modelSha256 = await sha256Hex(modelBuf);
  if (cfg.modelSha256 && cfg.modelSha256 !== modelSha256) {
    throw new Error(`모델 해시가 다릅니다: 기대 ${cfg.modelSha256.slice(0, 16)}…, 받은 파일 ${modelSha256.slice(0, 16)}…`);
  }
  const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const inputHW = resolveInputHW(session.inputMetadata?.[0]);

  async function run(x, inH, inW) {
    const feeds = { [inputName]: new ort.Tensor('float32', x, [1, 3, inH, inW]) };
    const out = await session.run(feeds);
    const t = out[outputName];
    if (!t || t.dims.length !== 4 || t.dims[1] !== 3 || t.dims[2] !== inH || t.dims[3] !== inW) {
      throw new Error(`예상과 다른 모델 출력 모양: ${t ? JSON.stringify(t.dims) : '없음'}`);
    }
    return t.data;
  }

  return {
    run,
    inputHW,
    modelSha256,
    modelBytes: modelBuf.byteLength,
    threads,
    isolated,
    ortVersion: ort.env.versions?.web || '',
  };
}
