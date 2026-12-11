import { chromium } from 'playwright';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, relative } from 'node:path';
const base = 'https://leaftrace-web.leaftrace.workers.dev';
const dist = process.argv[2];
const walk = d => readdirSync(d).flatMap(f => { const p = join(d, f); return statSync(p).isDirectory() ? walk(p) : [p]; });
let same = 0, diff = [];
for (const p of walk(dist)) {
  let rel = relative(dist, p).replaceAll('\\', '/');
  const url = rel === 'index.html' ? base + '/' : base + '/' + rel;
  const r = await fetch(url); const b = Buffer.from(await r.arrayBuffer());
  const h = createHash('sha256').update(b).digest('hex');
  const l = createHash('sha256').update(readFileSync(p)).digest('hex');
  h === l ? same++ : diff.push(rel + ' ' + r.status);
}
const head = await fetch(base + '/');
const cfg = await (await fetch(base + '/config.json')).json();
const b = await chromium.launch({ channel: 'msedge' });
const pg = await b.newPage(); const errs = [], ext = [];
pg.on('console', m => m.type() === 'error' && errs.push(m.text()));
pg.on('pageerror', e => errs.push(String(e)));
pg.on('request', q => { if (!q.url().startsWith(base)) ext.push(q.url()); });
await pg.goto(base + '/', { waitUntil: 'load', timeout: 60000 });
await pg.waitForTimeout(20000);
const st = await pg.evaluate(() => ({ iso: crossOriginIsolated, txt: document.body.innerText.slice(0, 400) }));
await b.close();
console.log(JSON.stringify({ files: same + diff.length, same, diff, coop: head.headers.get('cross-origin-opener-policy'), coep: head.headers.get('cross-origin-embedder-policy'), modelSha256: cfg.modelSha256, coreWasm: cfg.coreWasmSha256, consoleErrors: errs, externalRequests: ext, ...st }, null, 1));
