// 옛 배포(C3) 방문자가 새 배포(학생)로 넘어가는지 같은 주소에서 재현
import http from 'node:http';
import { readFileSync, existsSync, statSync } from 'node:fs';
import { join, extname } from 'node:path';
import { chromium } from 'playwright';
const [oldDir, newDir] = process.argv.slice(2);
let root = oldDir;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.onnx': 'application/octet-stream', '.webmanifest': 'application/manifest+json' };
const srv = http.createServer((q, s) => {
  let p = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  if (p.endsWith('/')) p += 'index.html';
  const f = join(root, p);
  if (!existsSync(f) || !statSync(f).isFile()) { s.writeHead(404); return s.end(); }
  s.writeHead(200, { 'Content-Type': types[extname(f)] || 'application/octet-stream', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cross-Origin-Resource-Policy': 'same-origin', 'Cache-Control': p === '/sw.js' ? 'no-cache' : 'public, max-age=0, must-revalidate' });
  s.end(readFileSync(f));
}).listen(8791);
const b = await chromium.launch({ channel: 'msedge' });
const ctx = await b.newContext(); const pg = await ctx.newPage();
const sha = async () => { await pg.waitForFunction(() => /모델 ([0-9a-f]{16})/.test(document.getElementById('engineInfo')?.textContent || ''), null, { timeout: 90000 }); return pg.evaluate(() => document.getElementById('engineInfo').textContent.match(/모델 ([0-9a-f]{16})/)[1]); };
const swv = () => pg.evaluate(async () => (await caches.keys()).join(','));
const log = [];
await pg.goto('http://localhost:8791/'); log.push(['old visit', await sha()]);
await pg.waitForTimeout(3000); log.push(['caches', await swv()]);
root = newDir;
await pg.reload(); log.push(['after deploy, reload 1', await sha()]);
await pg.waitForTimeout(8000); log.push(['reload 1 + 8s, no manual reload', await sha()]); log.push(['caches', await swv()]);
await pg.reload(); log.push(['reload 2', await sha()]);
log.push(['caches', await swv()]);
console.log(JSON.stringify(log, null, 1));
await b.close(); srv.close();
