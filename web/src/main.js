// 화면 연결부. 계산은 analyze.js / pipeline.js, 모델은 engine.js가 맡는다.

import { analyzeRgb } from './analyze.js';
import { resolveConfig } from './config.js';
import { createEngine } from './engine.js';
import { ratioToGaugePct } from './gauge.js';
import { decodeImageFile, IMAGE_ERROR_TEXT } from './image.js';
import { renderOverlay } from './overlay.js';
import { meanConfidence, thresholdLesionStats } from './pipeline.js';
import { loadPostprocessBackend } from './postprocess.js';
import { pushHistory } from './history.js';
import { buildRecord, DISCLAIMER_CODE, formatMs, formatPct, GRADE_RANGES, summaryText } from './record.js';

const $ = (id) => document.getElementById(id);
// e2e.mjs가 읽는 상태: engine, backend, last{image,result,mc}, busy
const state = { engine: null, backend: null, last: null, busy: false, history: [], seq: 0 };

function setBadge(id, text, kind) {
  const el = $(id);
  el.dataset.state = kind;
  el.querySelector('.badge-text').textContent = text;
}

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
        const pct = total ? ` ${Math.round((got / total) * 100)}%` : '';
        setBadge('badgeModel', `모델 받는 중${pct}`, 'busy');
        setStatus(total ? `측정 모델을 받는 중… ${mb(got)} / ${mb(total)} MB` : `측정 모델을 받는 중… ${mb(got)} MB`);
      },
    });
  } catch (err) {
    setBadge('badgeModel', '모델 오류', 'err');
    setStatus(`측정 모델을 불러오지 못했습니다: ${err.message || err}`, 'error');
    return;
  }
  const e = state.engine;
  setBadge('badgeModel', '준비됨', 'ok');
  setBadge('badgeThreads', `wasm ${e.threads}스레드`, e.isolated ? 'ok' : 'warn');
  $('badgeThreads').title = e.isolated ? '교차 출처 격리 켜짐' : '교차 출처 격리 꺼짐: 1스레드로 느릴 수 있음';
  setStatus('준비됨. 사진을 고르거나 찍어 주세요.', 'ok');
  $('engineInfo').textContent = [
    `모델 ${e.modelSha256.slice(0, 16)}`,
    `wasm 스레드 ${e.threads}`,
    e.isolated ? '교차 출처 격리 켜짐' : '교차 출처 격리 꺼짐(1스레드로 느릴 수 있음)',
    `후처리 ${state.backend.name}`,
    `onnxruntime-web ${e.ortVersion}`,
    `입력 ${e.inputHW[0]}×${e.inputHW[1]}`,
  ].join(' · ');
  for (const id of ['pickFile', 'pickCamera']) $(id).disabled = false;
}

async function onFile(file) {
  if (!file || state.busy || !state.engine) return;
  state.busy = true;
  showError('');
  setStatus('계측 중…');
  $('stageBusy').hidden = false;
  try {
    const image = await decodeImageFile(file);
    const result = await analyzeRgb(image, {
      backend: state.backend,
      runModel: state.engine.run,
      inputHW: state.engine.inputHW,
    });
    const mc = meanConfidence(result.masks.confidence, result.masks.leaf);
    const entry = { id: ++state.seq, image, result, mc, at: new Date() };
    state.last = entry;
    showResult();
    addHistory(entry);
    setStatus('계측이 끝났습니다.', 'ok');
  } catch (err) {
    const text = IMAGE_ERROR_TEXT[err.code] || `계측하지 못했습니다: ${err.message || err}`;
    showError(text);
    setStatus('준비됨. 다른 사진으로 다시 해 보세요.', 'ok');
  } finally {
    $('stageBusy').hidden = true;
    state.busy = false;
  }
}

function currentMode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function currentThreshold() {
  return Number($('xrayThr').value) / 100;
}

function updateXrayUI() {
  const isXray = currentMode() === 'xray' && Boolean(state.last);
  $('xrayBar').hidden = !isXray;
  if (!isXray) return;
  const thrPct = Number($('xrayThr').value);
  $('xrayThrVal').textContent = `${thrPct}%`;
  for (const btn of document.querySelectorAll('#xrayBar .chip')) {
    btn.setAttribute('aria-pressed', Number(btn.dataset.thr) === thrPct ? 'true' : 'false');
  }
  const { result } = state.last;
  const stats = thresholdLesionStats(result.masks.leaf, result.masks.lesionProb, thrPct / 100);
  if (stats.ratioPct === null) {
    $('xrayReadout').textContent = '탐색: 잎 영역 없음';
    return;
  }
  const base = result.quant.status === 'ok' ? result.quant.ratio_pct : null;
  let deltaText = '';
  if (base !== null) {
    const diff = stats.ratioPct - base;
    const sign = diff > 0.005 ? '+' : '';
    deltaText = ` · 정본 대비 ${sign}${diff.toFixed(1)}%p`;
  }
  $('xrayReadout').textContent = `탐색 면적 ${formatPct(stats.ratioPct)} (${stats.grade})${deltaText} · 재추론 0ms`;
}

function putRgba(canvas, rgba, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  canvas.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0);
}

function drawBase() {
  if (!state.last) return;
  const { result } = state.last;
  const { workW: w, workH: h } = result;
  putRgba($('viewBase'), renderOverlay(result.work, result.masks, w, h, { mode: 'original' }), w, h);
}

function drawStage() {
  if (!state.last) return;
  const { result } = state.last;
  const { workW: w, workH: h } = result;
  const mode = currentMode();
  const alpha = Number($('alpha').value) / 100;
  const threshold = currentThreshold();
  const renderMode = mode === 'mask' ? 'mask' : mode === 'xray' ? 'xray' : 'overlay';
  const top = renderOverlay(result.work, result.masks, w, h, { mode: renderMode, alpha, threshold });
  putRgba($('view'), top, w, h);
  applySplit();
  updateXrayUI();
}

function applySplit() {
  const split = currentMode() === 'split';
  const pos = Number($('split').value);
  for (const id of ['split', 'splitLine', 'splitTagL', 'splitTagR']) $(id).hidden = !split;
  $('view').style.clipPath = split ? `inset(0 0 0 ${pos}%)` : '';
  $('splitLine').style.left = `${pos}%`;
}

function setGauge(q) {
  const marker = $('gaugeMarker');
  const band = $('gaugeBand');
  const ok = q && q.status === 'ok';
  marker.hidden = !ok;
  band.hidden = !ok;
  if (!ok) return;
  const m = ratioToGaugePct(q.ratio_pct);
  const lo = ratioToGaugePct(q.ratio_lo);
  const hi = ratioToGaugePct(q.ratio_hi);
  const w = Math.max(0.6, hi - lo);
  marker.style.left = `${m}%`;
  band.style.left = `${Math.min(lo, 100 - w)}%`;
  band.style.width = `${w}%`;
  $('gauge').title = `현재 ${formatPct(q.ratio_pct)}, 범위 ${formatPct(q.ratio_lo)} ~ ${formatPct(q.ratio_hi)}`;
}

function showResult() {
  const { image, result, mc } = state.last;
  const q = result.quant;
  const ok = q.status === 'ok';
  $('stageEmpty').hidden = true;
  $('stageView').hidden = false;
  $('drop').classList.add('has-image');
  $('viewControls').hidden = false;
  $('fileName').textContent = image.name;
  $('fileName').title = image.name;
  $('summary').textContent = summaryText(q);
  $('ratio').textContent = ok ? formatPct(q.ratio_pct) : '-';
  $('grade').textContent = ok
    ? `면적 구간 ${q.grade} · ${GRADE_RANGES[q.grade]}${q.grade_ambig ? ' · 구간 경계 근처' : ''}`
    : '면적 구간 -';
  $('range').textContent = ok ? `${formatPct(q.ratio_lo)} ~ ${formatPct(q.ratio_hi)}` : '-';
  $('count').textContent = ok ? `${q.lesion_count}개` : '-';
  $('confidence').textContent = `${(mc * 100).toFixed(1)}%`;
  $('timing').textContent = formatMs(result.timings.ort_infer_ms);
  $('timingSub').textContent = `추론 / 전체 ${formatMs(result.timings.total_ms)}`;
  $('leafPx').textContent = `${q.leaf_px.toLocaleString('ko-KR')} px`;
  $('workSize').textContent = `${result.workW}×${result.workH}`;
  $('workSrc').textContent = `원본 ${image.width}×${image.height}`;
  setGauge(q);
  $('saveJson').disabled = false;
  $('savePng').disabled = false;
  drawBase();
  drawStage();
  markHistory();
}

function makeThumb(entry, size = 160) {
  const { result } = entry;
  const src = document.createElement('canvas');
  putRgba(src, renderOverlay(result.work, result.masks, result.workW, result.workH, { mode: 'overlay', alpha: 0.6 }), result.workW, result.workH);
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const s = Math.max(size / result.workW, size / result.workH);
  const dw = result.workW * s, dh = result.workH * s;
  ctx.drawImage(src, (size - dw) / 2, (size - dh) / 2, dw, dh);
  return c.toDataURL('image/jpeg', 0.8);
}

function addHistory(entry) {
  entry.thumb = makeThumb(entry);
  // 원본 RGB는 지금 보고 있는 결과(state.last)만 들고, 목록에는 넣지 않는다
  pushHistory(state.history, entry);
  renderHistory();
}

function renderHistory() {
  const ol = $('history');
  ol.replaceChildren();
  for (const h of state.history) {
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.id = String(h.id);
    const q = h.result.quant;
    const label = q.status === 'ok' ? formatPct(q.ratio_pct) : '잎 없음';
    b.title = `${h.image.name} · ${label}`;
    const img = document.createElement('img');
    img.src = h.thumb;
    img.alt = `${h.image.name} 계측 결과`;
    const span = document.createElement('span');
    span.className = 'h-ratio';
    span.textContent = label;
    b.append(img, span);
    b.addEventListener('click', () => {
      if (state.busy) return;
      showError('');
      state.last = h;
      showResult();
    });
    li.append(b);
    ol.append(li);
  }
  markHistory();
}

function markHistory() {
  for (const b of $('history').querySelectorAll('button')) {
    b.setAttribute('aria-current', state.last && b.dataset.id === String(state.last.id) ? 'true' : 'false');
  }
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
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
  download(new Blob([JSON.stringify(rec, null, 2)], { type: 'application/json' }), `leaftrace_${image.sha256.slice(0, 12)}.json`);
}

/** 겹쳐 보기 이미지 아래에 계측값 띠를 붙인 PNG. */
function savePng() {
  if (!state.last) return;
  const { image, result, at } = state.last;
  const { workW: w, workH: h } = result;
  const q = result.quant;
  const scale = Math.max(1, w / 900);
  const band = Math.round(76 * scale);
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h + band;
  const ctx = c.getContext('2d');
  const overlay = document.createElement('canvas');
  const isXray = currentMode() === 'xray';
  const thrPct = Number($('xrayThr').value);
  putRgba(
    overlay,
    renderOverlay(result.work, result.masks, w, h, {
      mode: isXray ? 'xray' : 'overlay',
      alpha: Number($('alpha').value) / 100,
      threshold: thrPct / 100,
    }),
    w,
    h,
  );
  ctx.drawImage(overlay, 0, 0);
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, h, w, band);
  const font = 'system-ui, "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans KR", sans-serif';
  const pad = Math.round(16 * scale);
  const maxTextW = Math.max(1, w - pad * 2);
  ctx.fillStyle = '#ffffff';
  ctx.font = `700 ${Math.round(22 * scale)}px ${font}`;
  ctx.textBaseline = 'top';
  const xraySuffix = isXray ? ` · X-Ray 기준 ${thrPct}%` : '';
  const main = q.status === 'ok'
    ? `병반 면적 비율 ${formatPct(q.ratio_pct)}  (범위 ${formatPct(q.ratio_lo)} ~ ${formatPct(q.ratio_hi)}, 병반 ${q.lesion_count}개, ${q.grade})${xraySuffix}`
    : '잎을 찾지 못했습니다';
  ctx.fillText(main, pad, h + Math.round(12 * scale), maxTextW);
  ctx.fillStyle = '#94a3b8';
  ctx.font = `400 ${Math.round(13 * scale)}px ${font}`;
  const stamp = at.toISOString().replace('T', ' ').slice(0, 19);
  ctx.fillText(`LeafTrace · 비진단 측정 기록 ${DISCLAIMER_CODE} · ${image.name} · ${stamp} UTC · 모델 ${state.engine.modelSha256.slice(0, 16)}`, pad, h + Math.round(46 * scale), maxTextW);
  c.toBlob((blob) => blob && download(blob, `leaftrace_${image.sha256.slice(0, 12)}.png`), 'image/png');
}

function setOnline() {
  const on = navigator.onLine;
  $('offline').hidden = on;
  setBadge('badgeNet', on ? '온라인' : '오프라인', on ? 'ok' : 'warn');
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
  for (const r of document.querySelectorAll('input[name="mode"]')) r.addEventListener('change', drawStage);
  $('alpha').addEventListener('input', drawStage);
  $('xrayThr').addEventListener('input', drawStage);
  for (const btn of document.querySelectorAll('#xrayBar .chip')) {
    btn.addEventListener('click', () => {
      $('xrayThr').value = btn.dataset.thr;
      drawStage();
    });
  }
  $('split').addEventListener('input', applySplit);
  $('saveJson').addEventListener('click', saveJson);
  $('savePng').addEventListener('click', savePng);
  const drop = $('drop');
  drop.addEventListener('dragover', (ev) => { ev.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (ev) => {
    ev.preventDefault();
    drop.classList.remove('over');
    onFile(ev.dataTransfer.files && ev.dataTransfer.files[0]);
  });
  window.addEventListener('online', setOnline);
  window.addEventListener('offline', setOnline);
  setOnline();
}

wire();
init();
// 자동 점검(scripts/e2e.mjs)에서 결과를 읽을 수 있게 둔다.
window.__leaftrace = state;
