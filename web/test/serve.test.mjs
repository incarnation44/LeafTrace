import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isMainModule } from '../scripts/serve.mjs';

test('isMainModule matches Windows drive paths', () => {
  const win = 'C:\\LeafTrace\\web\\scripts\\serve.mjs';
  assert.equal(isMainModule('file:///C:/LeafTrace/web/scripts/serve.mjs', win, { windows: true }), true);
  // 예전 비교식은 이 경우 false였다
  assert.notEqual('file:///C:/LeafTrace/web/scripts/serve.mjs', `file://${win}`);
  assert.equal(isMainModule('file:///C:/LeafTrace/web/scripts/other.mjs', win, { windows: true }), false);
});

test('isMainModule matches paths with spaces and Korean', () => {
  const p = '/tmp/잎 측정/web/scripts/serve.mjs';
  assert.equal(isMainModule(pathToFileURL(p).href, p, { windows: false }), true);
  assert.equal(isMainModule(pathToFileURL(p).href, undefined), false);
});

test('serve.mjs starts when run directly', async () => {
  const script = fileURLToPath(new URL('../scripts/serve.mjs', import.meta.url));
  const port = String(8900 + Math.floor(Math.random() * 90));
  const child = spawn(process.execPath, [script, fileURLToPath(new URL('../public', import.meta.url)), port]);
  try {
    const line = await new Promise((ok, fail) => {
      const t = setTimeout(() => fail(new Error('server did not start')), 10000);
      child.stdout.on('data', (d) => { clearTimeout(t); ok(String(d)); });
      child.on('exit', (code) => fail(new Error(`exited ${code}`)));
    });
    assert.match(line, new RegExp(`127\\.0\\.0\\.1:${port}`));
    const res = await fetch(`http://127.0.0.1:${port}/index.html`);
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('cross-origin-embedder-policy'), 'require-corp');
  } finally {
    child.kill();
  }
});
