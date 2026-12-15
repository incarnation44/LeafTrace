// 배포 모델 고정(ADR-015, ADR-019): config.json 해시와 build.mjs 확인
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const DEPLOY_MODEL_SHA256 = '16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149';
const build = fileURLToPath(new URL('../scripts/build.mjs', import.meta.url));
const ortReady = existsSync(fileURLToPath(new URL('../node_modules/onnxruntime-web/package.json', import.meta.url)));

test('public config pins the deployed web model (v1 C3, ADR-015)', () => {
  const cfg = JSON.parse(readFileSync(new URL('../public/config.json', import.meta.url), 'utf8'));
  assert.equal(cfg.modelSha256, DEPLOY_MODEL_SHA256);
  const adr = readFileSync(new URL('../../docs/DECISIONS/ADR-015-web-model-c3.md', import.meta.url), 'utf8');
  assert.match(adr, new RegExp(DEPLOY_MODEL_SHA256));
});

test('build refuses a model whose hash differs from the pinned one unless allowed', { skip: ortReady ? false : 'onnxruntime-web 없음' }, () => {
  const dir = mkdtempSync(join(tmpdir(), 'lt-pin-'));
  try {
    const fake = join(dir, 'fake.onnx');
    writeFileSync(fake, 'not the deployed model');
    const out = join(dir, 'dist');
    const bad = spawnSync(process.execPath, [build, '--model', fake, '--out', out], { encoding: 'utf8' });
    assert.equal(bad.status, 1);
    assert.match(bad.stderr, /배포 모델 해시가 다릅니다/);
    const ok = spawnSync(process.execPath, [build, '--model', fake, '--out', out, '--allow-other-model'], { encoding: 'utf8' });
    assert.equal(ok.status, 0, ok.stderr);
    const cfg = JSON.parse(readFileSync(join(out, 'config.json'), 'utf8'));
    assert.notEqual(cfg.modelSha256, DEPLOY_MODEL_SHA256);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
