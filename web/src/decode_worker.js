// 사진 디코드와 작업 크기 축소를 메인 스레드 밖에서 한다(12MP 사진에서 화면이 멈추지 않게).
// 받는 메시지: { id, file }. 보내는 메시지: { id, ok: true, image } 또는 { id, ok: false, code }.
// image.rgb(작업 크기 RGB)의 버퍼는 Transferable로 넘겨 복사하지 않는다.

import { decodeAndReduce, ImageError } from './image.js';

export async function handleDecodeMessage(data, { decode = decodeAndReduce, post }) {
  const { id, file } = data;
  try {
    const image = await decode(file);
    post({ id, ok: true, image }, [image.rgb.buffer]);
  } catch (err) {
    post({ id, ok: false, code: err instanceof ImageError ? err.code : 'ERR_DECODE_FAILED' }, []);
  }
}

// Worker 안에서만 메시지를 받는다(Node 시험·메인 스레드에서 import할 때는 아무것도 하지 않음).
if (typeof globalThis.WorkerGlobalScope === 'function' && globalThis instanceof globalThis.WorkerGlobalScope) {
  globalThis.addEventListener('message', (ev) => {
    handleDecodeMessage(ev.data, { post: (msg, transfer) => globalThis.postMessage(msg, transfer) });
  });
}
