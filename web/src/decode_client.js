// 사진 디코드 요청을 decode_worker.js(모듈 Worker)로 보낸다.
// Worker를 만들 수 없거나 Worker가 죽으면 그 뒤로는 메인 스레드에서 같은 함수(decodeAndReduce)로 디코드한다.
// 결과 모양은 같다: { rgb(작업 크기), width·height(원본), workW, workH, name, sha256, resizeMs }

import { decodeAndReduce, ImageError } from './image.js';

const defaultMakeWorker = () => new Worker(new URL('./decode_worker.js', import.meta.url), { type: 'module' });

export function createDecoder({ makeWorker = defaultMakeWorker, localDecode = decodeAndReduce } = {}) {
  let worker = null;
  let failed = false;
  let seq = 0;
  const pending = new Map();

  function fail() {
    failed = true;
    if (worker) worker.terminate();
    worker = null;
    // 기다리던 요청은 메인 스레드로 다시 처리한다
    for (const [, p] of pending) localDecode(p.file).then(p.resolve, p.reject);
    pending.clear();
  }

  function ensureWorker() {
    if (worker || failed) return worker;
    try {
      worker = makeWorker();
    } catch {
      failed = true;
      return null;
    }
    worker.addEventListener('message', (ev) => {
      const { id, ok, image, code } = ev.data || {};
      const p = pending.get(id);
      if (!p) return;
      pending.delete(id);
      if (ok) p.resolve(image);
      else p.reject(new ImageError(code || 'ERR_DECODE_FAILED'));
    });
    worker.addEventListener('error', fail);
    worker.addEventListener('messageerror', fail);
    return worker;
  }

  return {
    get mode() { return failed ? 'main' : 'worker'; },
    decode(file) {
      const w = ensureWorker();
      if (!w) return localDecode(file);
      const id = ++seq;
      return new Promise((resolve, reject) => {
        pending.set(id, { file, resolve, reject });
        try {
          w.postMessage({ id, file });
        } catch {
          fail();
        }
      });
    },
  };
}
