// 화면 연결부. 계산은 analyze.js / pipeline.js, 모델은 engine.js가 맡는다.

import { analyzeRgb } from './analyze.js';
import { resolveConfig } from './config.js';
import { createEngine } from './engine.js';
import { ratioToGaugePct } from './gauge.js';
import { IMAGE_ERROR_TEXT } from './image.js';
import { createDecoder } from './decode_client.js';
import { DEFAULT_ALPHA, renderOverlay } from './overlay.js';
import { meanConfidence, thresholdLesionStats } from './pipeline.js';
import { loadPostprocessBackend } from './postprocess.js';
import { pushHistory } from './history.js';
import { parsePrefs, PREF_KEY, PREF_MODES, serializePrefs } from './prefs.js';
import { batchCsv, createBatchQueue, filterItems, itemVerdict, sortItems } from './batch.js';
import { applyGates } from './gate.js';
import { sensitivityCurve, sparklinePath, sparklinePoint, sparklineY } from './sensitivity.js';
import { buildReportModel, renderReport } from './report.js';
import { makeSampleLeaf } from './sample.js';
import { clampView, panBy, zoomAt } from './zoom.js';
import { qcItems, qcVerdict } from './qc_text.js';
import { TRIAGE_TEXT, triageCounts, triageItem } from './triage.js';
import {
  buildRecord, DISCLAIMER_CODE, formatMs, formatPct, GRADE_RANGES, newId, summaryText, toCsv, toJsonl, toRecord32, toRecordJson, toTsv,
} from './record.js';

const $ = (id) => document.getElementById(id);
// e2e.mjs가 읽는 상태: engine, backend, last{image,result,mc}, busy
// last.record32 = 32열 정본 기록(CSV/JSONL 내보내기). runId는 이 화면을 연 동안 하나.
// gates: 안전 게이트 확장점(gate.js). 기본은 비어 있다(아무것도 막지 않음).
// batch: 여러 장 계측 표 상태. 항목에는 수치와 파일 핸들만 남긴다.
const state = {
  engine: null, backend: null, last: null, busy: false, sampleBusy: false, history: [], seq: 0, runId: newId(12),
  gates: [], batch: { items: [], sort: 'idx', dir: 'asc', filter: 'all', queue: null },
  // engineMode: 'unet'(모델) | 'rule'(모델을 못 받아 규칙 엔진으로) | null(준비 전)
  engineMode: null, cfg: null, view: { scale: 1, x: 0, y: 0 },
};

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
  const noSw = new URLSearchParams(location.search).has('nosw');
  if ('serviceWorker' in navigator) {
    if (noSw) {
      navigator.serviceWorker.getRegistrations()
        .then((regs) => Promise.all(regs.map((r) => r.unregister())))
        .catch(() => {});
    } else {
      // 새 배포의 서비스 워커가 넘겨받으면 유휴 상태일 때만 한 번 새로고침하고, 작업 중이면 배너로 알린다.
      const hadController = Boolean(navigator.serviceWorker.controller);
      let reloaded = false;
      navigator.serviceWorker.addEventListener('controllerchange', () => {
        if (!hadController || reloaded) return;
        const hasWork = state.busy || Boolean(state.last) || state.history.length > 0 || state.batch.items.length > 0;
        if (hasWork) {
          $('swUpdate').hidden = false;
          return;
        }
        reloaded = true;
        location.reload();
      });
      navigator.serviceWorker.register('./sw.js').catch(() => {});
    }
  }
  const cfg = await loadConfig();
  const { backend, fallbackReason } = await loadPostprocessBackend(cfg);
  state.backend = backend;
  if (fallbackReason) $('backendNote').textContent = `Rust 후처리를 불러오지 못해 JS 후처리를 씁니다 (${fallbackReason}).`;
  $('qcNote').textContent = backend.qcAvailable
    ? '사진 품질 점검 9종(초점, 노출, 색, 반사광, 잎 수, 배경, 가장자리, 구간 경계, 게이트)을 함께 계산합니다. 점검은 촬영 품질만 보며 잎 상태를 판정하지 않습니다.'
    : '지금은 사진 품질 점검 9종을 계산하지 않습니다(Rust 코어 없음). 흐리거나 반사가 심한 사진에서도 경고 없이 값이 나오므로 내보낸 기록은 정본으로 쓰지 마세요.';

  state.cfg = cfg;
  await loadModel();
}

const INPUT_BUTTONS = ['pickFile', 'pickCamera', 'pickSample', 'emptyPick', 'emptySample'];

function setModelBox(kind, msg, progress = null) {
  $('modelBox').dataset.state = kind;
  $('modelMsg').textContent = msg;
  $('modelBar').hidden = progress === null;
  if (progress !== null) $('modelBar').value = progress;
  $('modelActions').hidden = kind !== 'error';
  $('useRule').hidden = !(kind === 'error' && state.backend && typeof state.backend.analyzeRule === 'function');
}

/** 모델 받기(처음·다시 받기). 실패하면 원인과 복구 버튼을 보여 준다. */
async function loadModel() {
  const cfg = state.cfg;
  for (const id of INPUT_BUTTONS) $(id).disabled = true;
  setBadge('badgeModel', '모델 준비 중', 'busy');
  setStatus('측정 모델을 불러오는 중입니다…');
  setModelBox('loading', '측정 모델을 불러오는 중입니다.', 0);
  try {
    state.engine = await createEngine(cfg, {
      onProgress: (got, total) => {
        const mb = (v) => (v / 1048576).toFixed(1);
        const known = total > 0 && got <= total;
        const ratio = known ? Math.min(1, got / total) : null;
        const pct = ratio !== null ? ` ${Math.round(ratio * 100)}%` : '';
        setBadge('badgeModel', `모델 받는 중${pct}`, 'busy');
        const text = known ? `측정 모델을 받는 중… ${mb(got)} / ${mb(total)} MB` : `측정 모델을 받는 중… ${mb(got)} MB`;
        setStatus(text);
        setModelBox('loading', text, ratio ?? 0);
      },
    });
  } catch (err) {
    state.engine = null;
    const offline = typeof navigator !== 'undefined' && navigator.onLine === false;
    const why = offline ? '오프라인이라 모델을 받지 못했습니다' : /해시/.test(String(err.message)) ? '받은 모델 파일이 손상됐거나 다른 파일입니다' : '측정 모델을 불러오지 못했습니다';
    setBadge('badgeModel', '모델 오류', 'err');
    setStatus(`${why}: ${err.message || err}`, 'error');
    setModelBox('error', `${why}. 다시 받거나${state.backend && state.backend.analyzeRule ? ', 모델 없이 규칙 엔진으로 계측할 수 있습니다' : ' 잠시 뒤 새로 고쳐 주세요'}.`);
    return;
  }
  const e = state.engine;
  state.engineMode = 'unet';
  setBadge('badgeModel', '준비됨', 'ok');
  setBadge('badgeThreads', `wasm ${e.threads}스레드`, e.isolated ? 'ok' : 'warn');
  $('badgeThreads').title = e.isolated ? '교차 출처 격리 켜짐' : '교차 출처 격리 꺼짐: 1스레드로 느릴 수 있음';
  setStatus('준비됨. 사진을 고르거나 찍어 주세요.', 'ok');
  setModelBox('ok', `모델 준비됨 · SHA-256 ${e.modelSha256.slice(0, 16)}…`);
  $('engineInfo').textContent = [
    `모델 ${e.modelSha256.slice(0, 16)}`,
    `wasm 스레드 ${e.threads}`,
    e.isolated ? '교차 출처 격리 켜짐' : '교차 출처 격리 꺼짐(1스레드로 느릴 수 있음)',
    `후처리 ${state.backend.name}`,
    `onnxruntime-web ${e.ortVersion}`,
    `입력 ${e.inputHW[0]}×${e.inputHW[1]}`,
  ].join(' · ');
  for (const id of INPUT_BUTTONS) $(id).disabled = false;
}

/** 모델 없이 규칙 엔진(lt_core.wasm lt_analyze)으로 계측한다. */
function useRuleEngine() {
  if (!state.backend || typeof state.backend.analyzeRule !== 'function') return;
  state.engineMode = 'rule';
  setBadge('badgeModel', '규칙 엔진', 'warn');
  setModelBox('rule', '모델 없이 규칙 엔진(wasm_rule)으로 계측합니다. 확신도·X-Ray·민감도는 표시하지 않습니다.');
  setStatus('준비됨(규칙 엔진). 사진을 고르거나 합성 그림으로 흐름을 보세요.', 'ok');
  for (const id of INPUT_BUTTONS) $(id).disabled = false;
}

// 디코드·작업 크기 축소는 Worker에서 한다(못 쓰면 메인 스레드). 결과 rgb는 작업 크기, width·height는 원본.
const decoder = createDecoder();
state.decoder = decoder; // e2e가 decoder.mode('worker' | 'main')를 읽는다

/** 사진 한 장 계측(화면 갱신 없음). 돌려주는 값: { image, result, mc, at, record32, gate } */
async function measure(file) {
  return measureImage(await decoder.decode(file));
}

async function measureImage(image) {
  const at = new Date();
  const e = state.engine;
  const ids = { resultId: newId(16), runId: state.runId };
  const baseMeta = {
    result_id: ids.resultId,
    run_id: ids.runId,
    ts_utc: at.toISOString().replace(/\.\d{3}Z$/, '+00:00'),
    file_path: image.name,
    file_sha256: image.sha256,
  };
  if (state.engineMode === 'rule') {
    // 미리 줄인 사진이면 작업 크기 그대로 넘기고 원본 크기는 기록 값(image_w·image_h)으로 준다
    const result = image.workW > 0
      ? state.backend.analyzeRule({ rgb: image.rgb, width: image.workW, height: image.workH },
        { ...baseMeta, image_w: image.width, image_h: image.height })
      : state.backend.analyzeRule(image, baseMeta);
    const gate = await applyGates(state.gates, result);
    return { image, result, mc: null, at, record32: result.record32, gate };
  }
  const result = await analyzeRgb(image, {
    backend: state.backend,
    runModel: e.run,
    inputHW: e.inputHW,
    meta: {
      ...baseMeta,
      model_sha: e.modelSha256,
      wasm_threads: e.threads,
      cross_origin_isolated: e.isolated,
      ort_web_version: e.ortVersion,
    },
  });
  const mc = meanConfidence(result.masks.confidence, result.masks.leaf);
  const record32 = result.record32 || toRecord32(buildRecord({
    file: { name: image.name, sha256: image.sha256 }, image, result, engine: e,
    backendName: state.backend.name, meanConfidence: mc, now: at,
  }), ids);
  const gate = await applyGates(state.gates, { ...result, record32 });
  return { image, result, mc, at, record32, gate };
}

const nextTask = () => new Promise((resolve) => setTimeout(resolve, 0));

function ready() {
  return state.engineMode === 'rule' || Boolean(state.engine);
}

async function onFile(file, decoded = null) {
  if ((!file && !decoded) || state.busy || !ready()) return;
  state.busy = true;
  showError('');
  setStatus('계측 중…');
  $('stageBusy').hidden = false;
  try {
    const m = decoded ? await measureImage(decoded) : await measure(file);
    // 계측과 화면 그리기를 긴 작업 하나로 묶지 않는다(큰 사진에서 입력이 멈추지 않게)
    await nextTask();
    const entry = { id: ++state.seq, ...m };
    state.last = entry;
    showResult({ deferSens: true });
    if (window.matchMedia && window.matchMedia('(max-width: 960px)').matches) {
      $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    await nextTask();
    if (state.last === entry) showSensitivity();
    await nextTask();
    const reuseView = currentMode() === 'overlay'
      && Number($('alpha').value) === Math.round(DEFAULT_ALPHA * 100)
      && $('outline').checked ? $('view') : null;
    addHistory(entry, reuseView);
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

/** 여러 장이면 배치, 한 장이면 기존 단건 흐름. */
function onFiles(fileList) {
  const files = Array.from(fileList || []).filter(Boolean);
  if (files.length <= 1) return onFile(files[0]);
  return runBatch(files);
}

const VERDICT_SHORT = {
  ok: '✓ 통과', warn: '! 주의', exclude: '× 제외 권장', off: '○ 점검 꺼짐', no_leaf: '– 잎 없음',
  error: '× 읽기 실패', canceled: '– 멈춤', pending: '… 대기', running: '… 계측 중',
};

async function onSample() {
  if (state.busy || state.sampleBusy || !ready()) return;
  state.sampleBusy = true;
  showError('');
  setStatus('합성 샘플 잎을 만드는 중…');
  let sample;
  try {
    sample = await makeSampleLeaf();
  } catch (err) {
    showError(`합성 샘플을 만들지 못했습니다: ${err && err.message ? err.message : err}`);
    setStatus('준비됨. 다른 사진으로 다시 해 보세요.', 'ok');
    return;
  } finally {
    state.sampleBusy = false;
  }
  await onFile(null, sample);
}

async function runBatch(files) {
  if (state.busy || !ready()) return;
  const b = state.batch;
  const queue = createBatchQueue({
    analyzeFile: async (file) => {
      const m = await measure(file);
      // 표·리포트용 작은 썸네일(JPEG 수 KB)만 남기고 픽셀은 버린다
      return { record32: m.record32, quant: m.result.quant, qcFlags: m.result.qcFlags, timings: m.result.timings, gate: m.gate, mc: m.mc, thumb: makeThumb(m, 96) };
    },
    onProgress: ({ done, total, current }) => {
      $('batchBar').max = total;
      $('batchBar').value = done;
      $('batchProgress').textContent = current ? `${done + 1} / ${total} · ${current}` : `${done} / ${total}`;
      b.items = queue.items;
      renderBatch();
    },
  });
  showError('');
  state.busy = true;
  b.queue = queue;
  b.items = [];
  $('batch').hidden = false;
  $('batchCancel').disabled = false;
  $('batchCsv').disabled = true;
  $('batchPrint').disabled = true;
  setStatus(`${files.length}장을 차례로 계측합니다…`);
  try {
    b.items = await queue.run(files);
    const done = b.items.filter((i) => i.status === 'done').length;
    setStatus(`여러 장 계측이 끝났습니다(${done} / ${files.length}장).`, 'ok');
  } catch (err) {
    showError(err.message || String(err));
    setStatus('준비됨.', 'ok');
  } finally {
    state.busy = false;
    b.queue = null;
    $('batchCancel').disabled = true;
    $('batchCsv').disabled = !b.items.some((i) => i.status === 'done');
    syncBatchPrint();
    renderBatch();
  }
}

function renderBatch() {
  const b = state.batch;
  const rows = sortItems(filterItems(b.items, b.filter), b.sort, b.dir);
  const tbody = $('batchRows');
  tbody.replaceChildren();
  const tc = triageCounts(b.items);
  $('batchTriage').textContent = tc.auto + tc.review + tc.retake ? `자동 확정 ${tc.auto} · 검토 필요 ${tc.review} · 재촬영 권고 ${tc.retake}` : '';
  for (const it of rows) {
    const tr = document.createElement('tr');
    const v = itemVerdict(it);
    const t = triageItem(it);
    tr.dataset.state = v;
    if (t) tr.dataset.triage = t;
    tr.tabIndex = it.status === 'done' ? 0 : -1;
    const q = it.quant;
    const ok = q && q.status === 'ok';
    const flags = it.qcFlags || [];
    const cells = [
      String(it.idx + 1),
      it.name,
      ok ? formatPct(q.ratio_pct) : '-',
      ok ? q.grade : '-',
      (t ? `[${TRIAGE_TEXT[t]}] ` : '') + VERDICT_SHORT[v] + (flags.length ? ` (${flags.join(', ')})` : '') + (it.gate && !it.gate.allow ? ` · ${it.gate.reasons.join(', ')}` : '') + (it.error ? ` · ${it.error}` : ''),
      formatMs(it.ms),
    ];
    cells.forEach((text, k) => {
      const td = document.createElement('td');
      td.textContent = text;
      if (k === 2 || k === 5) td.className = 'num';
      tr.append(td);
    });
    if (it.status === 'done') {
      const open = () => { b.cursor = it; onFile(it.file); };
      tr.addEventListener('click', open);
      tr.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') open(); });
    }
    tbody.append(tr);
  }
  for (const btn of document.querySelectorAll('.batch-table th button')) {
    const on = btn.dataset.sort === b.sort;
    btn.closest('th').setAttribute('aria-sort', on ? (b.dir === 'asc' ? 'ascending' : 'descending') : 'none');
  }
}

function saveBatchCsv() {
  const items = state.batch.items;
  if (!items.some((i) => i.status === 'done')) return;
  download(new Blob([batchCsv(items)], { type: 'text/csv' }), `leaftrace_batch_${state.runId}.csv`);
}

// 요약 인쇄는 여러 장 계측이 끝나고 끝난 항목이 있으면 켠다. 보고 있는 단건 결과가 있으면 첫 쪽에 함께 싣는다.
function syncBatchPrint() {
  $('batchPrint').disabled = !(!state.batch.queue && state.batch.items.some((i) => i.status === 'done'));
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
  updateSensDot();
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
  const outline = $('outline').checked;
  const top = renderOverlay(result.work, result.masks, w, h, { mode: renderMode, alpha, threshold, outline });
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

// 한 장 결과의 Smart Triage 배지(여러 장 표와 같은 규칙). 촬영·계측 품질 분류일 뿐 잎 상태 판정이 아니다.
const TRIAGE_MARK = { auto: '✓', review: '!', retake: '↻' };
function showTriage() {
  const { result, mc, gate, record32 } = state.last;
  const t = triageItem({ status: 'done', quant: result.quant, qcFlags: result.qcFlags, gate, mc, record32 });
  const el = $('triage');
  el.hidden = !t;
  if (!t) return;
  el.dataset.triage = t;
  el.querySelector('.triage-mark').textContent = TRIAGE_MARK[t];
  $('triageText').textContent = TRIAGE_TEXT[t];
}

function showResult({ deferSens = false } = {}) {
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
  $('grade').dataset.grade = ok ? q.grade : '';
  showTriage();
  $('range').textContent = ok ? `${formatPct(q.ratio_lo)} ~ ${formatPct(q.ratio_hi)}` : '-';
  $('count').textContent = ok ? `${q.lesion_count}개` : '-';
  $('confidence').textContent = mc === null ? '-' : `${(mc * 100).toFixed(1)}%`;
  $('timing').textContent = formatMs(result.timings.ort_infer_ms);
  $('timingSub').textContent = `추론 / 전체 ${formatMs(result.timings.total_ms)}`;
  $('leafPx').textContent = `${q.leaf_px.toLocaleString('ko-KR')} px`;
  $('workSize').textContent = `${result.workW}×${result.workH}`;
  $('workSrc').textContent = `원본 ${image.width}×${image.height}`;
  setGauge(q);
  showQc(result.qcFlags, state.last.gate, state.last.record32 && state.last.record32.engine === 'wasm_rule');
  if (!deferSens) showSensitivity();
  for (const id of ['saveJson', 'savePng', 'saveCsv', 'saveJsonl', 'copyTsv', 'printReport']) $(id).disabled = false;
  syncBatchPrint();
  const hasProb = Boolean(result.masks.lesionProb);
  const xr = document.querySelector('input[name="mode"][value="xray"]');
  xr.disabled = !hasProb;
  if (!hasProb && xr.checked) document.querySelector('input[name="mode"][value="overlay"]').checked = true;
  $('stageView').style.setProperty('--ar', String(result.workW / result.workH));
  resetZoom();
  drawBase();
  drawStage();
  markHistory();
}

const QC_MARK = { pass: '✓', warn: '!', exclude: '×', note: 'i', na: '–', off: '○' };
const VERDICT_TEXT = {
  ok: '품질 점검 통과',
  warn: '품질 주의: 값은 기록하되 촬영 조건을 확인하세요',
  exclude: '기록 제외 권장: 다시 찍어 주세요',
  off: '품질 점검 꺼짐(Rust 코어 없음)',
};

const SENS_W = 240, SENS_H = 48;

function showSensitivity() {
  const { result } = state.last;
  if (!result.masks.lesionProb) {
    state.last.sens = null;
    $('sens').hidden = true;
    return;
  }
  const curve = sensitivityCurve(result.masks.leaf, result.masks.lesionProb);
  state.last.sens = curve;
  const d = sparklinePath(curve, SENS_W, SENS_H, 2, sensRecord());
  $('sens').hidden = !d;
  $('sensPath').setAttribute('d', d);
  const rec = sensRecord();
  const ry = rec === null ? -10 : sparklineY(curve, rec, SENS_H, 2, rec);
  for (const k of ['y1', 'y2']) $('sensRec').setAttribute(k, ry);
  updateSensDot();
}

/** 기록값(32열 ratio_pct, 픽셀마다 확률이 가장 큰 분류 = argmax). 잎이 없으면 null. */
function sensRecord() {
  const q = state.last && state.last.result.quant;
  return q && q.status === 'ok' ? q.ratio_pct : null;
}

function updateSensDot() {
  const curve = state.last && state.last.sens;
  if (!curve) return;
  const thr = Number($('xrayThr').value);
  const rec = sensRecord();
  const p = sparklinePoint(curve, thr, SENS_W, SENS_H, 2, rec);
  const dot = $('sensDot');
  dot.setAttribute('cx', p ? p.x : -10);
  dot.setAttribute('cy', p ? p.y : -10);
  const lo = curve.find((c) => c.thrPct === 35), hi = curve.find((c) => c.thrPct === 65), cur = curve.find((c) => c.thrPct === Math.round(thr / 5) * 5);
  const recText = rec === null ? '' : `기록값 ${formatPct(rec)} · `;
  $('sensReadout').textContent = cur && cur.ratioPct !== null
    ? `${recText}기준 ${thr}% → ${formatPct(cur.ratioPct)} · 35~65% ${formatPct(hi.ratioPct)} ~ ${formatPct(lo.ratioPct)}`
    : '-';
}

function showQc(flags, gate = null, rule = false) {
  const verdict = gate && gate.allow === false ? 'exclude' : qcVerdict(flags);
  $('qcVerdict').textContent = gate && gate.allow === false
    ? `측정 보류: ${gate.reasons.join(', ') || '입력 조건 확인 필요'}`
    : VERDICT_TEXT[verdict];
  $('qcVerdict').dataset.state = verdict;
  const ul = $('qcList');
  ul.replaceChildren();
  for (const it of qcItems(flags, { rule })) {
    const li = document.createElement('li');
    li.dataset.state = it.state;
    li.title = it.guide || it.text;
    const mark = document.createElement('span');
    mark.className = 'qc-mark';
    mark.setAttribute('aria-hidden', 'true');
    mark.textContent = QC_MARK[it.state];
    const name = document.createElement('span');
    name.className = 'qc-name';
    name.textContent = it.name;
    const text = document.createElement('span');
    text.className = 'qc-text';
    text.textContent = it.guide ? `${it.text} · ${it.guide}` : it.text;
    li.append(mark, name, text);
    ul.append(li);
  }
}

// ── 분석 뷰 확대·이동 ───────────────────────────────────
function stageSize() {
  const r = $('drop').getBoundingClientRect();
  return [r.width, r.height];
}

function applyView() {
  const v = state.view;
  $('stageView').style.transform = v.scale === 1 ? '' : `translate(${v.x}px, ${v.y}px) scale(${v.scale})`;
  $('zoomVal').textContent = `${Math.round(v.scale * 100)}%`;
  $('drop').classList.toggle('zoomed', v.scale > 1);
}

function resetZoom() {
  state.view = { scale: 1, x: 0, y: 0 };
  applyView();
}

function zoomBy(factor, cx = null, cy = null) {
  const [w, h] = stageSize();
  state.view = zoomAt(state.view, factor, cx ?? w / 2, cy ?? h / 2, w, h);
  applyView();
}

function wireZoom() {
  const drop = $('drop');
  $('zoomIn').addEventListener('click', () => zoomBy(1.5));
  $('zoomOut').addEventListener('click', () => zoomBy(1 / 1.5));
  $('zoomFit').addEventListener('click', resetZoom);
  drop.addEventListener('wheel', (ev) => {
    if (!state.last) return;
    ev.preventDefault();
    const r = drop.getBoundingClientRect();
    zoomBy(ev.deltaY < 0 ? 1.2 : 1 / 1.2, ev.clientX - r.left, ev.clientY - r.top);
  }, { passive: false });
  const pts = new Map();
  let pinch = null;
  drop.addEventListener('pointerdown', (ev) => {
    if (ev.target && ev.target.closest && ev.target.closest('#xrayBar')) return;
    if (!state.last || currentMode() === 'split') return;
    pts.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pts.size === 2) {
      const [a, b] = [...pts.values()];
      pinch = Math.hypot(a.x - b.x, a.y - b.y);
    }
    if (state.view.scale > 1 || pts.size === 2) drop.setPointerCapture(ev.pointerId);
  });
  drop.addEventListener('pointermove', (ev) => {
    const prev = pts.get(ev.pointerId);
    if (!prev) return;
    const cur = { x: ev.clientX, y: ev.clientY };
    pts.set(ev.pointerId, cur);
    const [w, h] = stageSize();
    if (pts.size === 2 && pinch) {
      const [a, b] = [...pts.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const r = drop.getBoundingClientRect();
      state.view = zoomAt(state.view, d / pinch, (a.x + b.x) / 2 - r.left, (a.y + b.y) / 2 - r.top, w, h);
      pinch = d;
    } else if (state.view.scale > 1) {
      state.view = panBy(state.view, cur.x - prev.x, cur.y - prev.y, w, h);
    }
    applyView();
  });
  const end = (ev) => {
    pts.delete(ev.pointerId);
    if (pts.size < 2) pinch = null;
  };
  drop.addEventListener('pointerup', end);
  drop.addEventListener('pointercancel', end);
  window.addEventListener('resize', () => {
    const [w, h] = stageSize();
    state.view = clampView(state.view, w, h);
    applyView();
  });
}

// ── 인쇄 리포트 ─────────────────────────────────────────
function canvasUrl(canvas, maxSide = 900) {
  const s = Math.min(1, maxSide / Math.max(canvas.width, canvas.height));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(canvas.width * s));
  c.height = Math.max(1, Math.round(canvas.height * s));
  c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height);
  const url = c.toDataURL('image/jpeg', 0.85);
  c.width = 0;
  c.height = 0;
  return url;
}

// 단건 인쇄는 결과 1장만. 여러 장 요약은 여러 장 표의 '요약 인쇄'에서만 붙인다(2쪽부터).
function batchRows() {
  return state.batch.items.filter((i) => i.status === 'done').map((i) => ({
    thumb: i.thumb,
    name: i.name,
    ratio: i.quant.status === 'ok' ? formatPct(i.quant.ratio_pct) : '-',
    grade: i.quant.status === 'ok' ? i.quant.grade : '-',
    verdict: VERDICT_SHORT[itemVerdict(i)] + (i.qcFlags && i.qcFlags.length ? ` (${i.qcFlags.join(', ')})` : ''),
  }));
}

function buildReport(withBatch = false) {
  if (!state.last) {
    // 단건 계측 없이 여러 장만 돌렸으면 요약 표만 싣는다
    if (withBatch) renderReport(document, $('report'), null, null, batchRows());
    return;
  }
  const { result, record32, gate } = state.last;
  const { workW: w, workH: h } = result;
  const over = document.createElement('canvas');
  putRgba(over, renderOverlay(result.work, result.masks, w, h, { mode: 'overlay', alpha: DEFAULT_ALPHA }), w, h);
  const images = { original: canvasUrl($('viewBase')), overlay: canvasUrl(over) };
  over.width = 0;
  over.height = 0;
  const batch = withBatch ? batchRows() : null;
  renderReport(document, $('report'), buildReportModel({ record32, qcFlags: result.qcFlags, gate }), images, batch);
}

function printReport(withBatch = false) {
  state.printBatch = withBatch;
  buildReport(withBatch);
  window.print();
  state.printBatch = false;
}

function makeThumb(entry, size = 160, sourceCanvas = null) {
  const { result } = entry;
  let src = sourceCanvas;
  let ownedSrc = false;
  if (!src || src.width <= 0 || src.height <= 0) {
    src = document.createElement('canvas');
    putRgba(src, renderOverlay(result.work, result.masks, result.workW, result.workH, { mode: 'overlay', alpha: DEFAULT_ALPHA }), result.workW, result.workH);
    ownedSrc = true;
  }
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const s = Math.max(size / result.workW, size / result.workH);
  const dw = result.workW * s, dh = result.workH * s;
  ctx.drawImage(src, (size - dw) / 2, (size - dh) / 2, dw, dh);
  const url = c.toDataURL('image/jpeg', 0.8);
  c.width = 0;
  c.height = 0;
  if (ownedSrc) { src.width = 0; src.height = 0; }
  return url;
}

function addHistory(entry, sourceCanvas = null) {
  entry.thumb = makeThumb(entry, 160, sourceCanvas);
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

/** 기록 JSON: CSV·JSONL과 같은 32열 정본 한 건(측정 시점 그대로). 규칙 엔진 폴백에서도 그대로 저장된다. */
function saveJson() {
  if (!state.last) return;
  const { image, record32 } = state.last;
  download(new Blob([toRecordJson(record32)], { type: 'application/json' }), `leaftrace_${image.sha256.slice(0, 12)}.json`);
}

/** 32열 정본 CSV(UTF-8, BOM 없음, 수식 시작 문자 앞 작은따옴표). */
function saveCsv() {
  if (!state.last) return;
  const { image, record32 } = state.last;
  download(new Blob([toCsv([record32])], { type: 'text/csv' }), `leaftrace_${image.sha256.slice(0, 12)}.csv`);
}

/** 32열을 탭 구분으로 클립보드에 복사(엑셀·시트에 붙여 넣기). 파일 CSV는 그대로 둔다. */
async function copyTsv() {
  if (!state.last) return;
  const text = toTsv([state.last.record32]);
  try {
    await navigator.clipboard.writeText(text);
    setStatus('32열 표를 복사했습니다. 엑셀·시트에 붙여 넣으세요.', 'ok');
  } catch {
    setStatus('클립보드에 쓰지 못했습니다. 32열 CSV를 내려받아 주세요.', 'error');
  }
}

function saveJsonl() {
  if (!state.last) return;
  const { image, record32 } = state.last;
  download(new Blob([toJsonl([record32])], { type: 'application/x-ndjson' }), `leaftrace_${image.sha256.slice(0, 12)}.jsonl`);
}

/** 겹쳐 보기 이미지 아래에 계측값 띠를 붙인 PNG. */
function savePng() {
  if (!state.last) return;
  const { image, result, at, record32 } = state.last;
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
      outline: $('outline').checked,
    }),
    w,
    h,
  );
  ctx.drawImage(overlay, 0, 0);
  overlay.width = 0;
  overlay.height = 0;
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
  const engineLabel = record32 && record32.model_sha
    ? `모델 ${record32.model_sha.slice(0, 16)}`
    : record32 && record32.engine === 'wasm_rule'
      ? '규칙 엔진 wasm_rule'
      : state.engine
        ? `모델 ${state.engine.modelSha256.slice(0, 16)}`
        : '규칙 엔진 wasm_rule';
  ctx.fillText(`LeafTrace · 비진단 측정 기록 ${DISCLAIMER_CODE} · ${image.name} · ${stamp} UTC · ${engineLabel}`, pad, h + Math.round(46 * scale), maxTextW);
  c.toBlob((blob) => {
    c.width = 0;
    c.height = 0;
    if (blob) download(blob, `leaftrace_${image.sha256.slice(0, 12)}.png`);
  }, 'image/png');
}

function setOnline() {
  const on = navigator.onLine;
  $('offline').hidden = on;
  setBadge('badgeNet', on ? '온라인' : '오프라인', on ? 'ok' : 'warn');
}

// ── 화면 설정 기억: 보기 방식·진하기·윤곽선만(다크 모드는 theme.js). 사진·픽셀·결과는 저장하지 않는다 ──

function loadPrefs() {
  let p = {};
  try { p = parsePrefs(localStorage.getItem(PREF_KEY)); } catch { /* 저장소 막힘 */ }
  if (p.mode) document.querySelector(`input[name="mode"][value="${p.mode}"]`).checked = true;
  if (p.alpha !== undefined) $('alpha').value = String(p.alpha);
  if (p.outline !== undefined) $('outline').checked = p.outline;
}

function savePrefs() {
  const p = { mode: currentMode(), alpha: Number($('alpha').value), outline: $('outline').checked };
  try { localStorage.setItem(PREF_KEY, serializePrefs(p)); } catch { /* 무시 */ }
}

function setMode(mode) {
  const r = document.querySelector(`input[name="mode"][value="${mode}"]`);
  if (!r || r.disabled) return;
  r.checked = true;
  drawStage();
  savePrefs();
}

/** ←/→: 여러 장 표(보이는 순서)가 있으면 그 안에서, 없으면 최근 계측 안에서 넘긴다. */
function step(dir) {
  if (state.busy) return;
  const b = state.batch;
  const rows = $('batch').hidden ? [] : sortItems(filterItems(b.items, b.filter), b.sort, b.dir).filter((i) => i.status === 'done');
  if (rows.length) {
    const cur = rows.findIndex((i) => i === b.cursor);
    const next = rows[Math.min(rows.length - 1, Math.max(0, cur < 0 ? 0 : cur + dir))];
    if (next === b.cursor && cur >= 0) return;
    b.cursor = next;
    onFile(next.file);
    return;
  }
  const h = state.history;
  if (!h.length) return;
  const cur = h.findIndex((e) => state.last && e.id === state.last.id);
  const k = Math.min(h.length - 1, Math.max(0, cur + dir));
  if (k === cur) return;
  showError('');
  state.last = h[k];
  showResult();
}

function setPresent(on) {
  document.body.classList.toggle('present', on);
  window.dispatchEvent(new Event('resize'));
}

function setPeek(on) {
  $('stageView').classList.toggle('peek', on);
}

function wireKeys() {
  const typing = (t) => t && (t.isContentEditable || /^(TEXTAREA|SELECT)$/.test(t.tagName)
    || (t.tagName === 'INPUT' && !['radio', 'checkbox', 'button'].includes(t.type)));
  window.addEventListener('keydown', (ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey || typing(ev.target)) return;
    const k = ev.key;
    if (k === 'Escape' && document.body.classList.contains('present')) { setPresent(false); return; }
    if (!state.last) return;
    if (k >= '1' && k <= '4') { setMode(PREF_MODES[Number(k) - 1]); ev.preventDefault(); return; }
    if (k === 'o' || k === 'O') { $('outline').checked = !$('outline').checked; drawStage(); savePrefs(); return; }
    if (k === 'p' || k === 'P') { setPresent(!document.body.classList.contains('present')); return; }
    if (k === 'ArrowLeft' || k === 'ArrowRight') {
      if (ev.target && ev.target.tagName === 'INPUT') return; // 라디오·체크는 원래 동작
      step(k === 'ArrowLeft' ? -1 : 1);
      ev.preventDefault();
      return;
    }
    if (k === ' ' && !(ev.target && /^(BUTTON|SUMMARY|INPUT)$/.test(ev.target.tagName))) {
      ev.preventDefault();
      if (!ev.repeat) setPeek(true);
    }
  });
  window.addEventListener('keyup', (ev) => { if (ev.key === ' ') setPeek(false); });
  window.addEventListener('blur', () => setPeek(false));
}

/** 창 어디에 놓아도, Ctrl+V로 붙여 넣어도 바로 계측한다(사진 파일만). */
function wireGlobalInput() {
  const imagesOf = (list) => Array.from(list || []).filter((f) => f && /^image\//.test(f.type));
  const hasFiles = (ev) => ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes('Files');
  let depth = 0;
  window.addEventListener('dragenter', (ev) => {
    if (!hasFiles(ev)) return;
    depth += 1;
    document.body.classList.add('dragging');
  });
  window.addEventListener('dragleave', () => {
    depth = Math.max(0, depth - 1);
    if (!depth) document.body.classList.remove('dragging');
  });
  window.addEventListener('dragover', (ev) => { if (hasFiles(ev)) ev.preventDefault(); });
  window.addEventListener('drop', (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    depth = 0;
    document.body.classList.remove('dragging');
    const fs = imagesOf(ev.dataTransfer.files);
    if (fs.length) onFiles(fs);
  });
  window.addEventListener('paste', (ev) => {
    const t = ev.target;
    if (t && (t.isContentEditable || /^(TEXTAREA|INPUT)$/.test(t.tagName))) return;
    const fs = imagesOf(ev.clipboardData && ev.clipboardData.files);
    if (!fs.length) return;
    ev.preventDefault();
    onFiles(fs);
  });
}

function wire() {
  $('pickFile').addEventListener('click', () => $('fileInput').click());
  $('pickCamera').addEventListener('click', () => $('cameraInput').click());
  for (const id of ['fileInput', 'cameraInput']) {
    $(id).addEventListener('change', (ev) => {
      const fs = ev.target.files ? Array.from(ev.target.files) : [];
      ev.target.value = '';
      onFiles(fs);
    });
  }
  loadPrefs();
  for (const r of document.querySelectorAll('input[name="mode"]')) r.addEventListener('change', () => { drawStage(); savePrefs(); });
  $('alpha').addEventListener('input', drawStage);
  $('alpha').addEventListener('change', savePrefs);
  $('outline').addEventListener('change', () => { drawStage(); savePrefs(); });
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
  $('saveCsv').addEventListener('click', saveCsv);
  $('saveJsonl').addEventListener('click', saveJsonl);
  $('copyTsv').addEventListener('click', copyTsv);
  $('batchCsv').addEventListener('click', saveBatchCsv);
  $('printReport').addEventListener('click', () => printReport(false));
  $('batchPrint').addEventListener('click', () => printReport(true));
  window.addEventListener('beforeprint', () => buildReport(Boolean(state.printBatch)));
  $('pickSample').addEventListener('click', onSample);
  $('emptySample').addEventListener('click', onSample);
  $('emptyPick').addEventListener('click', () => $('fileInput').click());
  $('retryModel').addEventListener('click', loadModel);
  $('useRule').addEventListener('click', useRuleEngine);
  $('swReload').addEventListener('click', () => location.reload());
  wireZoom();
  $('batchCancel').addEventListener('click', () => state.batch.queue && state.batch.queue.cancel());
  $('batchFilter').addEventListener('change', (ev) => { state.batch.filter = ev.target.value; renderBatch(); });
  for (const btn of document.querySelectorAll('.batch-table th button')) {
    btn.addEventListener('click', () => {
      const b = state.batch;
      b.dir = b.sort === btn.dataset.sort && b.dir === 'asc' ? 'desc' : 'asc';
      b.sort = btn.dataset.sort;
      renderBatch();
    });
  }
  wireGlobalInput();
  wireKeys();
  window.addEventListener('online', setOnline);
  window.addEventListener('offline', setOnline);
  setOnline();
}

wire();
init();
// 자동 점검(scripts/e2e.mjs)에서 결과를 읽을 수 있게 둔다.
window.__leaftrace = state;
