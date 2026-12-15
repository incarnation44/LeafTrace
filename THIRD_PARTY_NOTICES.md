# 서드파티 라이선스 고지 (Third-Party Notices)

LeafTrace는 아래 오픈소스 모델·라이브러리를 활용하거나 참고했습니다.

## 1. MobileNetV3-Small (`tu-tf_mobilenetv3_small_100` via `timm` / `segmentation-models-pytorch`)

- 라이선스: Apache License 2.0 (`timm`) / MIT License (`segmentation-models-pytorch`)
- 사용 범위: U-Net ONNX 모델의 인코더 백본으로 사용했습니다.

## 2. ONNX Runtime Web (`onnxruntime-web`)

- 제공: Microsoft Corporation
- 라이선스: MIT License (<https://github.com/microsoft/onnxruntime/blob/main/LICENSE>)
- 사용 범위: 브라우저 내 U-Net ONNX 추론 실행 엔진(`web/package.json`).
