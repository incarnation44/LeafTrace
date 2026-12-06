// 실제 브라우저(헤드리스 Chromium) 점검. 모델을 넣어 빌드한 dist/가 있어야 한다.
//   node scripts/e2e.mjs <사진 경로> [--out <결과 폴더>] [--offline]
// Playwright가 필요하다(저장소 의존성에는 넣지 않음). 결과 JSON과 화면 캡처를 남긴다.
import { mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { startServer } from './serve.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const image = process.argv[2];
if (!image) {
  console.error('usage: node scripts/e2e.mjs <image> [--out dir] [--offline]');
  process.exit(2);
}
const outIdx = process.argv.indexOf('--out');
const outDir = resolve(outIdx > 0 ? process.argv[outIdx + 1] : 'e2e_out');
const checkOffline = process.argv.includes('--offline');
mkdirSync(outDir, { recursive: true });

const port = 8800 + Math.floor(Math.random() * 100);
const server = await startServer(resolve('dist'), port);
const url = `http://127.0.0.1:${port}/`;
let browser;
try {
  browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1100, height: 1300 } });
  const page = await context.newPage();
  const logs = [];
  page.on('console', (m) => logs.push(`${m.type()}: ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));

  async function measure(tag) {
    await page.waitForFunction(() => !document.getElementById('pickFile').disabled, null, { timeout: 120000 });
    const status = await page.textContent('#status');
    await page.setInputFiles('#fileInput', image);
    await page.waitForFunction(() => window.__leaftrace?.last && !window.__leaftrace.busy, null, { timeout: 120000 });
    const res = await page.evaluate(() => {
      const s = window.__leaftrace;
      const { result } = s.last;
      let mid = 0;
      for (const v of result.masks.mid) mid += v;
      return {
        quant: result.quant,
        work: [result.workW, result.workH],
        timings: result.timings,
        mid_px: mid,
        engine: { threads: s.engine.threads, isolated: s.engine.isolated, sha: s.engine.modelSha256, ort: s.engine.ortVersion, inputHW: s.engine.inputHW },
        backend: s.backend.name,
        ui: {
          ratio: document.getElementById('ratio').textContent,
          summary: document.getElementById('summary').textContent,
          engineInfo: document.getElementById('engineInfo').textContent,
        },
      };
    });
    // 같은 사진을 여러 번 돌려 추론 시간 분포를 잰다
    const times = [];
    for (let i = 0; i < 12; i++) {
      times.push(await page.evaluate(async () => {
        const s = window.__leaftrace;
        const { analyzeRgb } = await import('./src/analyze.js');
        const r = await analyzeRgb(s.last.image, { backend: s.backend, runModel: s.engine.run, inputHW: s.engine.inputHW });
        return r.timings;
      }));
    }
    res.repeat_timings = times.slice(2);
    res.status_before = status;
    await page.screenshot({ path: join(outDir, `${tag}.png`), fullPage: true });
    return res;
  }

  const report = { url, image, online: await (async () => { await page.goto(url); return measure('online'); })() };
  if (checkOffline) {
    // 서비스 워커가 캐시를 채운 뒤 네트워크를 끊고 다시 연다
    await page.evaluate(async () => { await navigator.serviceWorker.ready; });
    await page.reload();
    await page.waitForFunction(() => !document.getElementById('pickFile').disabled, null, { timeout: 120000 });
    await context.setOffline(true);
    server.close();
    await page.reload();
    report.offline = await measure('offline');
  }
  report.console = logs;
  writeFileSync(join(outDir, 'e2e_report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ online: report.online.quant, offline: report.offline?.quant, threads: report.online.engine.threads, isolated: report.online.engine.isolated }, null, 1));
} finally {
  if (browser) await browser.close();
  server.close();
}
