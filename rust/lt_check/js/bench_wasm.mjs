// Usage: node bench_wasm.mjs <lt_core.wasm> <bench_dir> [warmup] [repeats]
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { performance } from "node:perf_hooks";

const [wasmPath, dir, warmS = "3", repS = "20"] = process.argv.slice(2);
const warm = Number(warmS), reps = Number(repS);
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), { env: { lt_now_ms: () => performance.now() } });
const ex = instance.exports;
const enc = new TextEncoder(), dec = new TextDecoder();
const put = (b) => { const p = ex.lt_alloc(b.length); new Uint8Array(ex.memory.buffer, p, b.length).set(b); return p; };
const slot = (i) => new Uint8Array(ex.memory.buffer, ex.lt_slot_ptr(i), ex.lt_slot_len(i)).slice();
const pct = (v, q) => { const s = [...v].sort((a, b) => a - b); const x = (s.length - 1) * q / 100; const i = Math.floor(x); const g = x - i; return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * g : s[i]; };
const rows = [];
for (const line of readFileSync(join(dir, "inputs.tsv"), "utf8").trim().split(/\r?\n/).slice(1)) {
  const [name, h, w] = line.split("\t");
  const rgb = readFileSync(join(dir, `${name}.u8`));
  const pr = put(rgb);
  const meta = enc.encode(JSON.stringify({ file_path: `bench://${name}.png`, run_id: "bench" }));
  const pm = put(meta);
  const W = Number(w), H = Number(h);
  if (Math.max(W, H) > 1024) {
    const ts = [];
    for (let i = 0; i < warm + reps; i++) {
      const t0 = performance.now();
      if (ex.lt_int_area(pr, rgb.length, W, H) !== 0) throw new Error(`lt_int_area failed for ${name}`);
      const dt = performance.now() - t0;
      if (i >= warm) ts.push(dt);
    }
    rows.push({ input: name, op: "int_area", p50_ms: pct(ts, 50), p95_ms: pct(ts, 95), mean_ms: ts.reduce((a, b) => a + b) / ts.length, n: reps,
      out_sha256: createHash("sha256").update(slot(1)).digest("hex") });
  }
  const ts = [];
  let rec = null;
  for (let i = 0; i < warm + reps; i++) {
    if (ex.lt_analyze(pr, rgb.length, W, H, pm, meta.length) !== 0) throw new Error(dec.decode(slot(10)));
    rec = JSON.parse(dec.decode(slot(0)));
    if (i >= warm) ts.push(rec.analyze_ms);
  }
  rows.push({ input: name, op: "analyze", p50_ms: pct(ts, 50), p95_ms: pct(ts, 95), mean_ms: ts.reduce((a, b) => a + b) / ts.length, n: reps,
    leaf_px: rec.leaf_px, lesion_px: rec.lesion_px, ratio_pct: rec.ratio_pct, qc_flags: rec.qc_flags });
  ex.lt_free(pr, rgb.length);
  ex.lt_free(pm, meta.length);
}
console.log(JSON.stringify({ engine: "rust_wasm_node", node: process.version, rows }, null, 1));
