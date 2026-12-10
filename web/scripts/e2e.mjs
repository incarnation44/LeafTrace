// 실제 브라우저(헤드리스 Chromium 계열) 점검. 모델을 넣어 빌드한 배포 폴더가 있어야 한다.
//   node scripts/e2e.mjs <사진 경로> [--dist <배포 폴더>] [--out <결과 폴더>] [--repeat N] [--offline]
//                        [--mobile] [--batch <사진 폴더>] [--model-fail] [--freeze <큰 사진>]
// Playwright가 필요하다(저장소 의존성에는 넣지 않음). 저장소 밖 폴더에 설치하고 NODE_PATH로 알려 준다.
//   예) NODE_PATH=<작업 폴더>/e2e_tools/node_modules PW_CHANNEL=msedge node scripts/e2e.mjs <사진>
// 결과 JSON(e2e_report.json)과 화면 캡처를 남긴다. 읽는 상태는 window.__leaftrace(engine, backend, last, busy).
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { startServer } from './serve.mjs';

const require = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = require('playwright'));
} catch {
  console.error('playwright를 찾지 못했습니다. 저장소 밖 폴더에 설치한 뒤 NODE_PATH=<그 폴더>/node_modules 로 다시 실행하세요.');
  process.exit(2);
}

const argv = process.argv.slice(2);
const image = argv[0];
if (!image || image.startsWith('--')) {
  console.error('usage: node scripts/e2e.mjs <image> [--dist dir] [--out dir] [--repeat N] [--offline] [--mobile] [--batch dir] [--model-fail] [--freeze image]');
  process.exit(2);
}
const opt = (name) => { const i = argv.indexOf(name); return i > 0 ? argv[i + 1] : undefined; };
const outDir = resolve(opt('--out') || 'e2e_out');
const distDir = resolve(opt('--dist') || 'dist');
const repeat = Math.max(3, Number(opt('--repeat') || 12));
const checkOffline = argv.includes('--offline');
mkdirSync(outDir, { recursive: true });

/** 정렬 후 ceil(0.95n)번째 값(작은 표본에서 보수적인 P95). */
export function p95(values) {
  const v = [...values].sort((a, b) => a - b);
  return v[Math.min(v.length - 1, Math.ceil(0.95 * v.length) - 1)];
}
const stats = (values) => {
  const v = [...values].sort((a, b) => a - b);
  const r = (x) => Math.round(x * 10) / 10;
  return { n: v.length, min: r(v[0]), median: r(v[Math.floor(v.length / 2)]), p95: r(p95(v)), max: r(v[v.length - 1]) };
};

const port = 8800 + Math.floor(Math.random() * 100);
const server = await startServer(distDir, port);
const url = `http://127.0.0.1:${port}/`;
let browser;
try {
  browser = await chromium.launch(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {});
  const context = await browser.newContext({ viewport: { width: 1100, height: 1300 } });
  const page = await context.newPage();
  const logs = [];
  page.on('console', (m) => logs.push(`${m.type()}: ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));

  async function measure(tag, p = page) {
    await p.waitForFunction(() => !document.getElementById('pickFile').disabled, null, { timeout: 120000 });
    const status = await p.textContent('#status');
    await p.setInputFiles('#fileInput', image);
    await p.waitForFunction(() => window.__leaftrace?.last && !window.__leaftrace.busy, null, { timeout: 120000 });
    const res = await p.evaluate(() => {
      const s = window.__leaftrace;
      const { result } = s.last;
      let mid = 0;
      for (const v of result.masks.mid) mid += v;
      return {
        quant: result.quant,
        qc_flags: result.qcFlags,
        record_engine: s.last.record32?.engine,
        work: [result.workW, result.workH],
        timings: result.timings,
        mid_px: mid,
        engine: { threads: s.engine.threads, isolated: s.engine.isolated, sha: s.engine.modelSha256, ort: s.engine.ortVersion, inputHW: s.engine.inputHW },
        cross_origin_isolated: self.crossOriginIsolated === true,
        backend: s.backend.name,
        ui: {
          ratio: document.getElementById('ratio').textContent,
          summary: document.getElementById('summary').textContent,
          engineInfo: document.getElementById('engineInfo').textContent,
        },
      };
    });
    // 같은 사진을 여러 번 돌려 추론·후처리 시간 분포를 잰다(앞 2번은 데우기라 뺀다)
    const times = [];
    for (let i = 0; i < repeat + 2; i++) {
      times.push(await p.evaluate(async () => {
        const s = window.__leaftrace;
        const { analyzeRgb } = await import('./src/analyze.js');
        const r = await analyzeRgb(s.last.image, { backend: s.backend, runModel: s.engine.run, inputHW: s.engine.inputHW });
        return r.timings;
      }));
    }
    res.repeat_timings = times.slice(2);
    const t = res.repeat_timings;
    res.timing_stats_ms = {
      ort_infer: stats(t.map((x) => x.ort_infer_ms)),
      postprocess: stats(t.map((x) => x.postprocess_ms)),
      infer_plus_post: stats(t.map((x) => x.ort_infer_ms + x.postprocess_ms)),
      analyze: stats(t.map((x) => x.analyze_ms)),
      total_with_resize: stats(t.map((x) => x.total_ms)),
    };
    res.status_before = status;
    await p.screenshot({ path: join(outDir, `${tag}.png`), fullPage: true });
    return res;
  }

  const report = { url, image, dist: distDir, browser: browser.version(), repeat, online: await (async () => { await page.goto(url); return measure('online'); })() };
  if (checkOffline) {
    // 서비스 워커가 캐시를 채운 뒤 네트워크를 끊고 다시 연다(새로 고침 뒤에도 계측까지 되는지)
    await page.evaluate(async () => { await navigator.serviceWorker.ready; });
    await page.reload();
    await page.waitForFunction(() => !document.getElementById('pickFile').disabled, null, { timeout: 120000 });
    report.sw_controlled = await page.evaluate(() => Boolean(navigator.serviceWorker.controller));
    await context.setOffline(true);
    server.close();
    await page.reload();
    report.offline = await measure('offline');
    report.offline.navigator_online = await page.evaluate(() => navigator.onLine);
    report.offline.offline_bar_visible = await page.evaluate(() => !document.getElementById('offline').hidden);
  }
  report.console = logs;

  // 아래 점검은 새 서버·새 컨텍스트에서 한다(오프라인 점검이 서버를 닫았을 수 있음)
  const extra = await startServer(distDir, port + 100);
  const xurl = `http://127.0.0.1:${port + 100}/`;
  try {
    if (argv.includes('--mobile')) {
      const ctx = await browser.newContext({ viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true });
      const p = await ctx.newPage();
      const ml = [];
      p.on('console', (m) => { if (m.type() === 'error') ml.push(m.text()); });
      await p.goto(`${xurl}?nosw`);
      const r = await measure('mobile', p);
      report.mobile = {
        quant: r.quant, threads: r.engine.threads, cross_origin_isolated: r.cross_origin_isolated,
        h_scroll: await p.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth),
        console_errors: ml,
      };
      await ctx.close();
    }
    if (argv.includes('--model-fail')) {
      const ctx = await browser.newContext({ viewport: { width: 1100, height: 900 } });
      const p = await ctx.newPage();
      await p.goto(`${xurl}?nosw&model=./model/does_not_exist.onnx`);
      await p.waitForFunction(() => document.getElementById('modelBox').dataset.state === 'error', null, { timeout: 60000 });
      const before = await p.evaluate(() => ({
        msg: document.getElementById('modelMsg').textContent,
        retry: !document.getElementById('modelActions').hidden,
        rule: !document.getElementById('useRule').hidden,
        pick_disabled: document.getElementById('pickFile').disabled,
      }));
      await p.click('#useRule');
      await p.setInputFiles('#fileInput', image);
      await p.waitForFunction(() => window.__leaftrace?.last && !window.__leaftrace.busy, null, { timeout: 60000 });
      const after = await p.evaluate(() => ({ engine: window.__leaftrace.last.record32.engine, status: window.__leaftrace.last.record32.status, ratio: window.__leaftrace.last.record32.ratio_pct }));
      await p.screenshot({ path: join(outDir, 'model_fail_recovered.png') });
      report.model_fail = { before, after };
      await ctx.close();
    }
    const batchDir = opt('--batch');
    if (batchDir) {
      const files = readdirSync(batchDir).sort().slice(0, 50).map((f) => join(batchDir, f));
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 1000 } });
      const p = await ctx.newPage();
      const bl = [];
      p.on('console', (m) => { if (m.type() === 'error') bl.push(m.text()); });
      await p.goto(`${xurl}?nosw`);
      await p.waitForFunction(() => !document.getElementById('pickFile').disabled, null, { timeout: 120000 });
      const t0 = Date.now();
      await p.setInputFiles('#fileInput', files);
      await p.waitForFunction((n) => window.__leaftrace.batch.items.length === n && !window.__leaftrace.busy, files.length, { timeout: 600000 });
      report.batch = await p.evaluate(() => {
        const it = window.__leaftrace.batch.items;
        const c = (s) => it.filter((i) => i.status === s).length;
        return { files: it.length, done: c('done'), error: c('error'), errors: it.filter((i) => i.error).map((i) => `${i.name}:${i.error}`), rows: document.querySelectorAll('#batchRows tr').length };
      });
      report.batch.wall_ms = Date.now() - t0;
      report.batch.console_errors = bl;
      await p.screenshot({ path: join(outDir, 'batch.png'), fullPage: true });
      await ctx.close();
    }
    const freezeImage = opt('--freeze');
    if (freezeImage) {
      // 큰 사진 한 장 계측 중 메인 스레드가 막힌 시간(Long Task 합·최대, 50ms 타이머 최대 간격)
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 1000 } });
      const p = await ctx.newPage();
      await p.goto(`${xurl}?nosw`);
      await p.waitForFunction(() => !document.getElementById('pickFile').disabled, null, { timeout: 120000 });
      const runs = [];
      for (let k = 0; k < 4; k++) {
        await p.evaluate(() => {
          window.__lt = { tasks: [], gap: 0, last: performance.now() };
          window.__po = new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__lt.tasks.push(e.duration); });
          window.__po.observe({ type: 'longtask' });
          window.__ti = setInterval(() => { const t = performance.now(); window.__lt.gap = Math.max(window.__lt.gap, t - window.__lt.last); window.__lt.last = t; }, 50);
          window.__leaftrace.last = null;
        });
        const t0 = Date.now();
        await p.setInputFiles('#fileInput', freezeImage);
        await p.waitForFunction(() => window.__leaftrace.last && !window.__leaftrace.busy, null, { timeout: 120000 });
        const wall = Date.now() - t0;
        await p.waitForTimeout(200);
        runs.push(await p.evaluate((w) => {
          clearInterval(window.__ti);
          window.__po.disconnect();
          const tk = window.__lt.tasks;
          const s = window.__leaftrace.last;
          return {
            wall_ms: w, image: [s.image.width, s.image.height], long_tasks: tk.length,
            long_task_max_ms: Math.round(Math.max(0, ...tk)), long_task_sum_ms: Math.round(tk.reduce((a, b) => a + b, 0)),
            timer_max_gap_ms: Math.round(window.__lt.gap), timings: s.result.timings,
            decode_mode: window.__leaftrace.decoder ? window.__leaftrace.decoder.mode : null,
          };
        }, wall));
      }
      report.freeze = { image: freezeImage, runs: runs.slice(1), note: '첫 회는 데우기로 빼고 3회' };
      await ctx.close();
    }
  } finally {
    extra.close();
  }
  writeFileSync(join(outDir, 'e2e_report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({
    online: report.online.quant, offline: report.offline?.quant, threads: report.online.engine.threads,
    isolated: report.online.engine.isolated, p95_infer_plus_post_ms: report.online.timing_stats_ms.infer_plus_post.p95,
  }, null, 1));
} finally {
  if (browser) await browser.close();
  server.close();
}
