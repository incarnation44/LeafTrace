// 화면 연결부. 계산은 analyze.js / pipeline.js, 모델은 engine.js가 맡는다.

import { analyzeRgb } from './analyze.js';
import { resolveConfig } from './config.js';
import { createEngine } from './engine.js';
import { decodeImageFile, IMAGE_ERROR_TEXT } from './image.js';
import { renderOverlay } from './overlay.js';
import { meanConfidence } from './pipeline.js';
import { loadPostprocessBackend } from './postprocess.js';
import { buildRecord, formatMs, formatPct, GRADE_RANGES, summaryText } from './record.js';

const $ = (id) => document.getElementById(id);
const state = { engine: null, backend: null, last: null, busy: false };

function setStatus(text, kind = 'info') {
  const el = $('status');
  el.textContent = text;
  el.dataset.kind = kind;
}

function showError(text) {
  const el = $('error');
  el.textContent = text;
  el.hidden = !text;
}

async function loadConfig() {
  let fileCfg = {};
  try {
    const res = await fetch(new URL('config.json', location.href));
    if (res.ok) fileCfg = await res.json();
  } catch {
    // 설정 파일이 없으면 기본값
  }
  return resolveConfig(fileCfg, location.search, location.href);
}

async function init() {
  if ('serviceWorker' in navigator && !new URLSearchParams(location.search).has('nosw')) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }
  const cfg = await loadConfig();
  const { backend, fallbackReason } = await loadPostprocessBackend(cfg);
  state.backend = backend;
  if (fallbackReason) $('backendNote').textContent = `Rust 후처리를 불러오지 못해 JS 후처리를 씁니다 (${fallbackReason}).`;

  setStatus('측정 모델을 불러오는 중입니다…');
  try {
    state.engine = await createEngine(cfg, {
      onProgress: (got, total) => {
        const mb = (v) => (v / 1048576).toFixed(1);
        setStatus(total ? `측정 모델을 받는 중… ${mb(got)} / ${mb(total)} MB` : `측정 모델을 받는 중… ${mb(got)} MB`);
      },
    });
  } catch (err) {
    setStatus(`측정 모델을 불러오지 못했습니다: ${err.message || err}`, 'error');
    return;
  }
  const e = state.engine;
  setStatus(`준비됨. 사진을 고르거나 찍어 주세요.`, 'ok');
  $('engineInfo').textContent = [
    `모델 ${e.modelSha256.slice(0, 16)}`,
    `wasm 스레드 ${e.threads}`,
    e.isolated ? '교차 출처 격리 켜짐' : '교차 출처 격리 꺼짐(1스레드로 느릴 수 있음)',
    `후처리 ${state.backend.name}`,
  ].join(' · ');
  for (const id of ['pickFile', 'pickCamera']) $(id).disabled = false;
}

async function onFile(file) {
  if (!file || state.busy || !state.engine) return;
  state.busy = true;
  showError('');
  setStatus('측정 중…');
  try {
    const image = await decodeImageFile(file);
    const result = await analyzeRgb(image, {
      backend: state.backend,
      runModel: state.engine.run,
      inputHW: state.engine.inputHW,
    });
    const mc = meanConfidence(result.masks.confidence, result.masks.leaf);
    state.last = { image, result, mc };
    showResult();
    setStatus('측정이 끝났습니다.', 'ok');
  } catch (err) {
    const text = IMAGE_ERROR_TEXT[err.code] || `측정하지 못했습니다: ${err.message || err}`;
    showError(text);
    setStatus('준비됨. 다른 사진으로 다시 해 보세요.', 'ok');
  } finally {
    state.busy = false;
  }
}

function drawCanvas() {
  if (!state.last) return;
  const { result } = state.last;
  const canvas = $('view');
  canvas.width = result.workW;
  canvas.height = result.workH;
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const alpha = Number($('alpha').value) / 100;
  const rgba = renderOverlay(result.work, result.masks, result.workW, result.workH, { mode, alpha });
  canvas.getContext('2d').putImageData(new ImageData(rgba, result.workW, result.workH), 0, 0);
}

function showResult() {
  const { result } = state.last;
  const q = result.quant;
  $('result').hidden = false;
  $('summary').textContent = summaryText(q);
  const ok = q.status === 'ok';
  $('ratio').textContent = ok ? formatPct(q.ratio_pct) : '-';
  $('range').textContent = ok ? `${formatPct(q.ratio_lo)} ~ ${formatPct(q.ratio_hi)}` : '-';
  $('count').textContent = ok ? `${q.lesion_count}개` : '-';
  $('grade').textContent = ok ? `${q.grade} (${GRADE_RANGES[q.grade]})${q.grade_ambig ? ', 경계 근처' : ''}` : '-';
  $('leafPx').textContent = `${q.leaf_px.toLocaleString('ko-KR')} 픽셀 (작업 크기 ${result.workW}×${result.workH})`;
  $('timing').textContent = `추론 ${formatMs(result.timings.ort_infer_ms)}, 전체 ${formatMs(result.timings.total_ms)}`;
  $('saveJson').disabled = false;
  drawCanvas();
}

function saveJson() {
  if (!state.last) return;
  const { image, result, mc } = state.last;
  const rec = buildRecord({
    file: { name: image.name, sha256: image.sha256 },
    image,
    result,
    engine: state.engine,
    backendName: state.backend.name,
    meanConfidence: mc,
  });
  const blob = new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `leaftrace_${image.sha256.slice(0, 12)}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function wire() {
  $('pickFile').addEventListener('click', () => $('fileInput').click());
  $('pickCamera').addEventListener('click', () => $('cameraInput').click());
  for (const id of ['fileInput', 'cameraInput']) {
    $(id).addEventListener('change', (ev) => {
      const f = ev.target.files && ev.target.files[0];
      ev.target.value = '';
      onFile(f);
    });
  }
  for (const r of document.querySelectorAll('input[name="mode"]')) r.addEventListener('change', drawCanvas);
  $('alpha').addEventListener('input', drawCanvas);
  $('saveJson').addEventListener('click', saveJson);
  const drop = $('drop');
  drop.addEventListener('dragover', (ev) => { ev.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (ev) => {
    ev.preventDefault();
    drop.classList.remove('over');
    onFile(ev.dataTransfer.files && ev.dataTransfer.files[0]);
  });
  window.addEventListener('online', () => $('offline').hidden = true);
  window.addEventListener('offline', () => $('offline').hidden = false);
  $('offline').hidden = navigator.onLine;
}

wire();
init();
// 자동 점검(scripts/e2e.mjs)에서 결과를 읽을 수 있게 둔다.
window.__leaftrace = state;
