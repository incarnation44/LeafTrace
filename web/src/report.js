// 인쇄·공유용 정량 리포트. buildReportModel은 순수 함수(Node 시험), renderReport가 DOM을 채운다.
// 리포트는 측정값과 촬영 품질만 적는다. 잎 상태를 판정하지 않는다.

import { qcItems, qcVerdict } from './qc_text.js';
import { DISCLAIMER_CODE, GRADE_RANGES } from './record.js';

export const REPORT_NOTICE = '진단 도구가 아닙니다. 사진 속 잎 면적 중 병반처럼 보이는 영역의 비율을 재서 기록한 측정값이며, '
  + '잎의 상태를 판정하거나 관리 방법을 권하지 않습니다. 면적 구간 G0~G4는 비율을 나눈 기록용 구간입니다.';

// 32열 중 리포트에 싣는 핵심 열(순서대로)
export const REPORT_COLS = Object.freeze([
  'file_path', 'status', 'ratio_pct', 'ratio_lo', 'ratio_hi', 'grade', 'lesion_count', 'leaf_px', 'lesion_px',
  'qc_flags', 'image_w', 'image_h', 'work_w', 'work_h', 'engine', 'leaf_method', 'params_hash', 'result_id', 'run_id',
  'ts_utc', 'disclaimer_code',
]);

const show = (v) => (v === null || v === undefined || v === '' ? '-' : String(v));

function parseExtra(text) {
  try { return JSON.parse(text || '{}'); } catch { return {}; }
}

/** @param {{record32: object, qcFlags: string[]|null, gate: object|null}} entry */
export function buildReportModel({ record32: r, qcFlags, gate }) {
  const extra = parseExtra(r.extra_json);
  const blocked = gate && gate.allow === false;
  return {
    title: 'LeafTrace 정량 측정 리포트',
    measuredAt: r.ts_utc ? `${r.ts_utc.replace('T', ' ').replace('+00:00', '')} UTC` : '-',
    fileName: show(r.file_path),
    fileSha: show(r.file_sha256),
    modelSha: show(r.model_sha),
    paramsHash: show(r.params_hash),
    profileVersion: show(extra.profile_version),
    engine: show(r.engine),
    postprocess: show(extra.postprocess),
    disclaimerCode: r.disclaimer_code || DISCLAIMER_CODE,
    notice: REPORT_NOTICE,
    ratio: r.status === 'ok' ? `${Number(r.ratio_pct).toFixed(1)}%` : '잎을 찾지 못함',
    range: r.status === 'ok' ? `${Number(r.ratio_lo).toFixed(1)}% ~ ${Number(r.ratio_hi).toFixed(1)}%` : '-',
    grade: r.grade ? `${r.grade} (${GRADE_RANGES[r.grade]})` : '-',
    verdict: blocked ? 'exclude' : qcVerdict(qcFlags),
    gateReasons: blocked ? gate.reasons : [],
    qc: qcItems(qcFlags, { rule: r.engine === 'wasm_rule' }),
    summary: REPORT_COLS.map((c) => [c, show(r[c])]),
  };
}

const VERDICT = {
  ok: '품질 점검 통과', warn: '품질 주의(값은 기록, 촬영 조건 확인)', exclude: '기록 제외 권장(다시 촬영)', off: '품질 점검 꺼짐(Rust 코어 없음)',
};

function el(doc, tag, attrs = {}, text = null) {
  const e = doc.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== null) e.textContent = text;
  return e;
}

/**
 * #report 요소를 채운다. images = { original, overlay } (data URL),
 * batch = [{ thumb, name, ratio, grade, verdict }, …] 또는 null
 */
export function renderReport(doc, root, model, images, batch = null) {
  root.replaceChildren();
  if (!model) {
    // 단건 결과 없이 여러 장만 계측했을 때: 요약 표만 첫 쪽부터
    if (batch && batch.length) root.append(batchSection(doc, batch, DISCLAIMER_CODE, REPORT_NOTICE, true));
    return;
  }
  // 결과 1건은 A4 한 쪽 안에 묶는다. 여러 장 요약은 그 뒤 다음 쪽부터
  const top = root;
  root = el(doc, 'div', { class: 'rep-single' });
  top.append(root);
  root.append(el(doc, 'h1', {}, model.title));
  const meta = el(doc, 'dl', { class: 'rep-meta' });
  for (const [k, v] of [
    ['측정 일시', model.measuredAt], ['파일', model.fileName], ['파일 SHA-256', model.fileSha], ['모델 SHA-256', model.modelSha],
    ['프로파일', `${model.profileVersion} · params_hash ${model.paramsHash}`], ['엔진', `${model.engine} · 후처리 ${model.postprocess}`],
  ]) {
    meta.append(el(doc, 'dt', {}, k), el(doc, 'dd', {}, v));
  }
  root.append(meta);
  const figs = el(doc, 'div', { class: 'rep-figs' });
  for (const [cap, src] of [['원본', images.original], ['겹쳐 보기(병반 자홍·잎 하늘색)', images.overlay]]) {
    const f = el(doc, 'figure');
    if (src) f.append(el(doc, 'img', { src, alt: cap }));
    f.append(el(doc, 'figcaption', {}, cap));
    figs.append(f);
  }
  root.append(figs);
  // 핵심 한 줄: 큰 숫자(비율) 하나와 보조 값 둘로 나눠 읽기 쉽게
  const kv = el(doc, 'p', { class: 'rep-hero' });
  kv.append(
    el(doc, 'span', {}, '병반 면적 비율 '), el(doc, 'b', {}, model.ratio),
    el(doc, 'span', {}, `불확실 범위 ${model.range}`), el(doc, 'span', {}, `면적 구간 ${model.grade}`),
  );
  root.append(kv);
  root.append(el(doc, 'h2', {}, `사진 품질 점검 9종 · ${VERDICT[model.verdict] || model.verdict}`));
  if (model.gateReasons.length) root.append(el(doc, 'p', {}, `측정 보류: ${model.gateReasons.join(', ')}`));
  // 한 장에 들어가도록 표 대신 3열 격자
  const qg = el(doc, 'ul', { class: 'rep-grid rep-qc' });
  for (const it of model.qc) {
    const li = el(doc, 'li', { 'data-state': it.state });
    li.append(el(doc, 'b', {}, `${it.flag} · ${it.name}`), el(doc, 'span', {}, it.guide ? `${it.text} · ${it.guide}` : it.text));
    qg.append(li);
  }
  root.append(qg);
  root.append(el(doc, 'h2', {}, '32열 기록 핵심'));
  const sg = el(doc, 'dl', { class: 'rep-grid rep-cols' });
  for (const [k, v] of model.summary) {
    const d = el(doc, 'div', { 'data-col': k });
    d.append(el(doc, 'dt', {}, k), el(doc, 'dd', {}, v));
    sg.append(d);
  }
  root.append(sg);
  root.append(el(doc, 'p', { class: 'rep-notice' }, `${model.disclaimerCode} · ${model.notice}`));
  if (batch && batch.length) top.append(batchSection(doc, batch, model.disclaimerCode, model.notice, false));
}

/** 여러 장 요약 표(행마다 작은 썸네일). first면 첫 쪽부터, 아니면 다음 쪽부터. */
function batchSection(doc, batch, code, notice, first) {
  const sec = el(doc, 'section', { class: first ? 'rep-batch rep-batch-first' : 'rep-batch' });
  sec.append(el(doc, 'h2', {}, `여러 장 계측 요약(${batch.length}장)`));
  const bt = el(doc, 'table', { class: 'rep-table' });
  const head = el(doc, 'tr');
  for (const h of ['겹쳐 보기', '파일', '병반 비율', '구간', '품질 점검']) head.append(el(doc, 'th', {}, h));
  bt.append(head);
  for (const row of batch) {
    const tr = el(doc, 'tr');
    const td = el(doc, 'td', { class: 'rep-thumb' });
    if (row.thumb) td.append(el(doc, 'img', { src: row.thumb, alt: row.name }));
    tr.append(td);
    for (const c of [row.name, row.ratio, row.grade, row.verdict]) tr.append(el(doc, 'td', {}, c));
    bt.append(tr);
  }
  sec.append(bt);
  sec.append(el(doc, 'p', { class: 'rep-notice' }, `${code} · ${notice}`));
  return sec;
}
