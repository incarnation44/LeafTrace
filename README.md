# LeafTrace

토마토 단일 잎 이미지에서 잎·변색·병반 영역을 분리해 면적비, 병반 수, 내부 등급을 정량 기록하는 비진단 영상 분석 도구입니다(`NON_DIAGNOSTIC_V1`).

> 이 도구는 정량 측정·기록 목적이며, 병명 진단이나 방제 처방을 제공하지 않습니다.

## 개발 환경

- Python 3.12 (`uv` 기반 잠금 관리)
- 핵심 패키지: `numpy`, `opencv-python-headless`, `pillow`, `PySide6`, `onnxruntime`

## 환경 점검 (E-01)

```powershell
uv sync --locked
uv run python tools/check_env.py
```

## 웹 데모

브라우저에서 사진 한 장의 병반 면적 비율을 재는 데모는 [`web/`](web/README.md)에 있습니다. 모델 파일은 저장소에 넣지 않고 빌드 때 따로 넣습니다.
