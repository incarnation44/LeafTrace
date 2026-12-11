import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
import { startServer } from 'file:///D:/LeafTrace/web/scripts/serve.mjs';
const require = createRequire('D:/LeafTrace_work/e2e_tools/package.json');
const { chromium } = require('playwright');
const port = 8870 + Math.floor(Math.random() * 9);
const server = await startServer('D:/LeafTrace_work/v2_student/bench/' + process.argv[4] + '', port);
const b = await chromium.launch({ channel: 'msedge' });
const p = await b.newPage();
const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
await p.goto(`http://127.0.0.1:${port}/`);
try { await p.waitForFunction(() => window.__res, null, { timeout: +(process.argv[3] || 600000) }); } catch (e) { console.log('TIMEOUT', JSON.stringify(await p.evaluate(() => window.__log)), errs); await b.close(); server.close(); process.exit(1); }
const res = await p.evaluate(() => window.__res);
res.errors = errs; res.edge = await p.evaluate(() => navigator.userAgent.match(/Edg\/[\d.]+/)?.[0]);
writeFileSync('D:/LeafTrace_work/v2_student/bench/' + process.argv[2], JSON.stringify(res, null, 2));
console.log(JSON.stringify(res, null, 1));
await b.close(); server.close();
