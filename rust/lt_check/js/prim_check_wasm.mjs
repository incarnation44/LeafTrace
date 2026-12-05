// Run the primitives check inside the wasm32 build (Node 18+, no packages).
// Usage: node prim_check_wasm.mjs <lt_core.wasm> <primitives.bin> [--json out.json]
import { readFileSync, writeFileSync } from "node:fs";
import { performance } from "node:perf_hooks";

const [wasmPath, blobPath, flag, out] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), { env: { lt_now_ms: () => performance.now() } });
const ex = instance.exports;
const blob = readFileSync(blobPath);
const p = ex.lt_alloc(blob.length);
new Uint8Array(ex.memory.buffer, p, blob.length).set(blob);
const fails = ex.lt_selfcheck(p, blob.length);
const report = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.lt_slot_ptr(0), ex.lt_slot_len(0)));
process.stdout.write(report);
if (flag === "--json") writeFileSync(out, report);
process.exit(fails === 0 ? 0 : 1);
