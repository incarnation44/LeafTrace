import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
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
  // POSIX 경로를 어느 OS에서든 같은 주소로 만든다(pathToFileURL은 Windows에서 드라이브를 붙인다)
  const href = new URL(`file://${p}`).href;
  assert.equal(href, 'file:///tmp/%EC%9E%8E%20%EC%B8%A1%EC%A0%95/web/scripts/serve.mjs');
  assert.equal(isMainModule(href, p, { windows: false }), true);
  assert.equal(isMainModule(href, undefined), false);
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
    const bad = await fetch(`http://127.0.0.1:${port}/%E0%A4%A`);
    assert.equal(bad.status, 400);
  } finally {
    child.kill();
  }
});
