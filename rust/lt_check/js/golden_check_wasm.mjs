// Compare the wasm32 build of lt_core with a Python golden dump (Node 18+, no packages).
// Usage: node golden_check_wasm.mjs <lt_core.wasm> <golden_dir> [--split dev|holdout|all] [--json out.json]
import { readFileSync, writeFileSync } from "node:fs";
import { join, basename } from "node:path";
import { createHash } from "node:crypto";
import { performance } from "node:perf_hooks";

const [wasmPath, dir, ...rest] = process.argv.slice(2);
if (!wasmPath || !dir) {
  console.error("usage: node golden_check_wasm.mjs <lt_core.wasm> <golden_dir> [--split dev|holdout|all] [--json out]");
  process.exit(2);
}
let split = "all";
let jsonOut = null;
for (let i = 0; i < rest.length; i += 2) {
  if (rest[i] === "--split") split = rest[i + 1];
  else if (rest[i] === "--json") jsonOut = rest[i + 1];
  else throw new Error(`unknown arg ${rest[i]}`);
}

const wasmBytes = readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { lt_now_ms: () => performance.now() } });
const ex = instance.exports;
const enc = new TextEncoder();
const dec = new TextDecoder();

function put(bytes) {
  const p = ex.lt_alloc(bytes.length);
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
  return p;
}
function slot(i) {
  const p = ex.lt_slot_ptr(i);
  const n = ex.lt_slot_len(i);
  return new Uint8Array(ex.memory.buffer, p, n).slice();
}
function analyze(rgb, w, h, meta) {
  const m = enc.encode(JSON.stringify(meta));
  const pr = put(rgb);
  const pm = put(m);
  const rc = ex.lt_analyze(pr, rgb.length, w, h, pm, m.length);
  ex.lt_free(pr, rgb.length);
  ex.lt_free(pm, m.length);
  if (rc !== 0) throw new Error(`lt_analyze rc=${rc}: ${dec.decode(slot(10))}`);
}
const eq = (a, b) => a.length === b.length && Buffer.compare(Buffer.from(a), Buffer.from(b)) === 0;
function maskDiff(a, b) {
  if (a.length !== b.length) return Infinity;
  let n = 0;
  for (let i = 0; i < a.length; i++) if ((a[i] !== 0) !== (b[i] !== 0)) n++;
  return n;
}

const lines = readFileSync(join(dir, "cases.tsv"), "utf8").trim().split(/\r?\n/).slice(1);
let nCases = 0;
let nFail = 0;
const rows = [];
console.log("case\t1_int_area\t2_det_lab\t3_leaf_seg\t4_lesion\t5_quantify\t6_qc\t7_record");
lines.forEach((line, idx) => {
  const [cid, sh, sw, , , leafMethod = "border_mad16", profile = "tomato_v1"] = line.split("\t");
  const holdout = idx % 5 === 4;
  if ((split === "dev" && holdout) || (split === "holdout" && !holdout)) return;
  nCases++;
  const cdir = join(dir, cid);
  const rgb = readFileSync(join(cdir, "00_input_rgb.u8"));
  analyze(rgb, Number(sw), Number(sh), {
    file_path: `synth://${cid}.png`, sample_id: cid, run_id: "golden", engine: "python_rule", dump_stages: true, leaf_method: leafMethod, profile_variant: profile,
  });
  const g = (f) => readFileSync(join(cdir, f));
  const ok = [
    eq(slot(1), g("01_int_area_rgb.u8")),
    eq(slot(2), g("02_lab.f64le")),
    maskDiff(slot(3), g("03_leaf_mask.u8")) === 0,
    ["lo", "mid", "hi"].every((t, k) => maskDiff(slot(4 + k), g(`04_mask_${t}.u8`)) === 0),
    eq(slot(7), g("05_quantify.json")),
    eq(slot(8), g("06_qc_flags.json")),
    eq(slot(9), g("07_record.json")),
  ];
  const fails = ok.filter((x) => !x).length;
  nFail += fails;
  rows.push({ case_id: cid, holdout, stages: ok.map((x) => (x ? "PASS" : "FAIL")) });
  console.log(`${cid}\t${ok.map((x) => (x ? "PASS" : "FAIL")).join("\t")}`);
});
const summary = {
  golden_dir: basename(dir), split, n_cases: nCases, n_stage_checks: nCases * 7, n_fail: nFail,
  target: "wasm32", node: process.version,
  wasm_sha256: createHash("sha256").update(wasmBytes).digest("hex"), cases: rows,
};
if (jsonOut) writeFileSync(jsonOut, JSON.stringify(summary, null, 2) + "\n");
console.log(`SUMMARY split=${split} cases=${nCases} stage_checks=${nCases * 7} fail=${nFail}`);
process.exit(nFail === 0 ? 0 : 1);
