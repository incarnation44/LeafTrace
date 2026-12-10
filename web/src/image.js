// 사진 파일을 sRGB 8비트 3채널 배열로 읽는다.
// Python(decode_bytes_srgb)처럼 EXIF 방향은 적용하고 ICC 색 변환은 하지 않는다.

import { checkImageBounds, resizeAreaInt, workSize } from './pipeline.js';
import { sha256Hex } from './engine.js';

export class ImageError extends Error {
  constructor(code) {
    super(code);
    this.code = code;
  }
}

export function rgbaToRgb(rgba) {
  const n = rgba.length / 4;
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    out[i * 3] = rgba[i * 4];
    out[i * 3 + 1] = rgba[i * 4 + 1];
    out[i * 3 + 2] = rgba[i * 4 + 2];
  }
  return out;
}

export async function decodeImageFile(file) {
  const bytes = await file.arrayBuffer();
  const sha256 = await sha256Hex(bytes);
  let bitmap;
  try {
    bitmap = await createImageBitmap(new Blob([bytes], { type: file.type }), {
      imageOrientation: 'from-image',
      colorSpaceConversion: 'none',
      premultiplyAlpha: 'none',
    });
  } catch {
    throw new ImageError('ERR_DECODE_FAILED');
  }
  let width, height, rgba;
  try {
    ({ width, height } = bitmap);
    const bad = checkImageBounds(width, height);
    if (bad) throw new ImageError(bad);
    let ctx;
    let canvas = null;
    try {
      canvas = new OffscreenCanvas(width, height);
      ctx = canvas.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' });
      if (!ctx) throw new ImageError('ERR_DECODE_FAILED');
      ctx.drawImage(bitmap, 0, 0);
      rgba = ctx.getImageData(0, 0, width, height, { colorSpace: 'srgb' }).data;
    } catch (err) {
      if (err instanceof ImageError) throw err;
      throw new ImageError('ERR_DECODE_FAILED');
    } finally {
      // 큰 사진(12MP면 RGBA 48MB)의 캔버스 메모리를 바로 돌려준다(배치에서 쌓이지 않게)
      if (canvas) {
        canvas.width = 0;
        canvas.height = 0;
      }
    }
  } finally {
    bitmap.close();
  }
  return { rgb: rgbaToRgb(rgba), width, height, name: file.name || 'image', sha256 };
}

/**
 * 원본 RGB를 작업 크기(긴 변 WORK_LONG_SIDE_PX)로 줄인다. 축소는 pipeline.resizeAreaInt 그대로다.
 * 돌려주는 값의 width·height는 원본 크기(32열 image_w·image_h), rgb는 workW×workH 작업 RGB다.
 * analyzeRgb는 workW가 있으면 다시 줄이지 않는다. resizeMs는 decode_resize_ms로 기록된다.
 */
export function reduceToWork(image, now = () => performance.now()) {
  const { rgb, width, height } = image;
  const t0 = now();
  const [tw, th] = workSize(width, height);
  const work = tw === width && th === height ? rgb : resizeAreaInt(rgb, width, height, tw, th);
  return { ...image, rgb: work, width, height, workW: tw, workH: th, resizeMs: now() - t0 };
}

/** 디코드 후 작업 크기로 줄인 사진(Worker와 메인 스레드 폴백이 함께 쓴다). */
export async function decodeAndReduce(file) {
  return reduceToWork(await decodeImageFile(file));
}

export const IMAGE_ERROR_TEXT = Object.freeze({
  ERR_DECODE_FAILED: '사진을 읽지 못했습니다. JPG나 PNG 파일인지 확인해 주세요.',
  ERR_IMAGE_TOO_SMALL: '사진이 너무 작습니다. 짧은 변이 64픽셀 이상이어야 합니다.',
  ERR_IMAGE_TOO_LARGE: '사진이 너무 큽니다. 긴 변이 8192픽셀 이하여야 합니다.',
});
