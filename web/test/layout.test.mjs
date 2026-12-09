/* global document, getComputedStyle */
// 좁은 화면 레이아웃 회귀 점검. Playwright와 빌드된 dist/가 있을 때만 돈다(없으면 건너뜀).
// 모델 없이도 화면 구조는 그대로 뜨므로 결과 칸에 긴 값을 넣고 잘림·겹침을 잰다.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { startServer } from '../scripts/serve.mjs';

const dist = fileURLToPath(new URL('../dist/', import.meta.url));
let chromium = null;
try {
  chromium = createRequire(import.meta.url)('playwright').chromium;
} catch {
  chromium = null;
}
const skip = !chromium ? 'playwright 없음' : !existsSync(`${dist}index.html`) ? 'dist 없음(npm run build 먼저)' : false;

test('narrow screens: no clipped values, one-line buttons, no tick or appbar overlap', { skip }, async () => {
  const port = 9100 + Math.floor(Math.random() * 100);
  const server = await startServer(dist, port);
  let browser;
  try {
    // PW_CHANNEL=msedge 처럼 설치된 브라우저를 쓸 수 있다(Playwright 브라우저 내려받기 없이)
    browser = await chromium.launch(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {});
    for (const width of [320, 360, 390, 561, 1280]) {
      for (const colorScheme of ['light', 'dark']) {
        const page = await browser.newPage({ viewport: { width, height: 800 }, colorScheme });
        await page.goto(`http://127.0.0.1:${port}/?nosw`);
        const m = await page.evaluate(() => {
          const set = (id, t) => { document.getElementById(id).textContent = t; };
          document.querySelector('#badgeModel .badge-text').textContent = '모델 받는 중 100%';
          document.querySelector('#badgeNet .badge-text').textContent = '오프라인';
          document.querySelector('#badgeThreads .badge-text').textContent = 'wasm 6스레드';
          document.getElementById('viewControls').hidden = false;
          set('fileName', 'IMG_20261206_143500_tomato_leaf_sample_0001_long_filename.jpg');
          set('range', '100.0% ~ 100.0%');
          set('count', '1,234개');
          set('confidence', '100.0%');
          set('timing', '1,234 ms');
          const clipped = [...document.querySelectorAll('.kpi-value')]
            .filter((el) => el.scrollWidth > el.clientWidth + 1)
            .map((el) => el.id);
          const btnLines = [...document.querySelectorAll('.actions .btn')]
            .map((b) => b.getBoundingClientRect().height);
          const ticks = [...document.querySelectorAll('.gauge-ticks span')].map((s) => {
            const r = document.createRange();
            r.selectNodeContents(s);
            const b = r.getBoundingClientRect();
            return [b.left, b.right];
          });
          const overlaps = [];
          for (let i = 1; i < ticks.length; i++) if (ticks[i][0] < ticks[i - 1][1] + 2) overlaps.push(i);
          const textRight = (sel) => {
            const el = document.querySelector(sel);
            if (!el || getComputedStyle(el).display === 'none') return 0;
            const r = document.createRange();
            r.selectNodeContents(el);
            return r.getBoundingClientRect().right;
          };
          const brandRight = Math.max(textRight('.brand-name'), textRight('.brand-sub'));
          const rightLeft = document.querySelector('.appbar-right').getBoundingClientRect().left;
          const de = document.documentElement;
          return { clipped, btnLines, overlaps, appbarOverlap: brandRight > rightLeft - 2, hScroll: de.scrollWidth > de.clientWidth };
        });
        const tag = `${width}px ${colorScheme}`;
        assert.deepEqual(m.clipped, [], `${tag}: 잘린 값 ${m.clipped}`);
        assert.ok(m.btnLines.every((h) => h <= 40), `${tag}: 버튼 줄바꿈 ${m.btnLines}`);
        assert.deepEqual(m.overlaps, [], `${tag}: 게이지 눈금 겹침`);
        assert.equal(m.appbarOverlap, false, `${tag}: 앱바 브랜드·배지 겹침`);
        assert.equal(m.hScroll, false, `${tag}: 가로 스크롤`);
        await page.close();
      }
    }
  } finally {
    if (browser) await browser.close();
    server.close();
  }
});
