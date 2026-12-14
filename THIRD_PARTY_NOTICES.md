# 서드파티 라이선스 고지 (Third-Party Notices)

LeafTrace는 아래 오픈소스 모델·라이브러리를 활용하거나 참고했습니다.

## 1. DINOv2 (`facebook/dinov2-with-registers-base`)

- 제공: Meta Platforms, Inc. (`facebookresearch/dinov2`)
- 라이선스: Apache License 2.0 (<https://github.com/facebookresearch/dinov2/blob/main/LICENSE>, `LICENSE` SHA-256 `600cc67cc4cb2f5ea317dcfc687ad1c74dc4bec8782bbe9db0afd83513b935b7`)
- 사용 범위: v2 웹 학생 모델(`leaftrace_unet.onnx`, SHA-256 `9f83663a10dc669bb33d825054b97c00b8692f7b32a3cb71f505191b62165262`)의 오프라인 지식 증류 교사 백본으로만 사용했습니다. 교사 가중치와 DINOv2 코드는 웹 배포 번들(`web/dist/`)에 포함되지 않습니다.

## 2. MobileNetV3-Small (`tu-tf_mobilenetv3_small_100` via `timm` / `segmentation-models-pytorch`)

- 라이선스: Apache License 2.0 (`timm`) / MIT License (`segmentation-models-pytorch`)
- 사용 범위: v1·v2 학생 U-Net ONNX 모델의 인코더 백본으로 사용했습니다.

## 3. ONNX Runtime Web (`onnxruntime-web`)

- 제공: Microsoft Corporation
- 라이선스: MIT License (<https://github.com/microsoft/onnxruntime/blob/main/LICENSE>)
- 사용 범위: 브라우저 내 U-Net ONNX 추론 실행 엔진(`web/package.json`).
