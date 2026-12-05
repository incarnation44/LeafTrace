const { chromium } = require('playwright');
const [base, names, rounds, out] = [process.argv[2], process.argv[3].split(','), +process.argv[4], process.argv[5]];
(async () => {
  const all = [];
  for (let r = 1; r <= rounds; r++) for (const n of names) for (const t of (process.argv[6]||"1,4").split(",").map(Number)) {
    const b = await chromium.launch(); const p = await b.newPage();
    await p.goto(`${base}/${n}/?ep=wasm&threads=${t}&tag=${n}_t${t}`);
    await p.waitForFunction(() => window.__result, null, { timeout: 600000 });
    const res = await p.evaluate(() => window.__result); await b.close();
    const row = { round: r, backbone: n, threads: t, coi: res.env.crossOriginIsolated, summary: res.summary, model_bytes: res.model_bytes, fatal: res.fatal };
    all.push(row); console.log(JSON.stringify(row));
  }
  require('fs').writeFileSync(out, JSON.stringify(all, null, 2));
})();
