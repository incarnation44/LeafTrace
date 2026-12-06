# DS-19 실사진 106장 — Python 정본 ↔ Rust WASM 단계별 대조 (2026-12-05)

## 결론

DS-19 종이 배경 실사진 106장 전부, 7단계(정수 면적 축소, Lab, 잎 분할, 병반 3단계 마스크, quantify, qc, 32열 기록) **742개 비교가 모두 일치**했다. 마스크는 0픽셀, JSON은 바이트, Lab은 비트 단위로 같다. 실패가 없어 경계 차이 분석은 할 대상이 없었다.

| 항목 | 값 |
| --- | --- |
| 사진 | 106장 (인벤토리 106행과 SHA-256 전부 일치, 누락·초과 0) |
| 크기 | 3024×4032 30장, 4608×3456 20장, 3456×4608 19장, 3120×4160 17장 외 (모두 1024 작업 크기로 축소) |
| 대조 대상 | WASM (`lt_core.wasm` sha256 `f1c4e6d19a98a401ea8bba07e7a534c9aea09f621ab2f99c94ee0186b952800b`, rustc 1.97.0) |
| 결과 | 742/742 일치, `python_records_consistent` true, status 전부 ok |
| 입력 목록 해시 | `bf3d144894776a1b67f83608dcc38e5f63e5ce0056777a305eb650b8f6428750` |
| 골든 집계 해시 | `835504ee7fb122579426744fc7027cfdac5fca1698849c900c9bb3a3ae6a8cd3` (단계 파일 1,166개) |
| 인벤토리 파일 해시 | `0b707bd6fdcdaa981d7f34fb1d652382ea36e7e376f6aecdfb12bd964df0a5a4` |
| 환경 | Windows, Python 3.12.14, numpy 2.5.5, OpenCV 4.14.0, Node v24.13.1 (`env.txt`) |

참고 분포(대조 판정과 무관): 등급 G0 30, G1 22, G2 25, G3 15, G4 14장. 병반 비율 중앙값 5.04%, 최대 50.45%. 합성 DS-11보다 qc 플래그(BLUR, OVEREXP, LEAF_TOUCHES_BORDER, GRADE_AMBIG)가 다양하게 켜져 문턱 근처 경로가 실제로 많이 지나갔다.

## 파일

- `photo_parity_summary.json`: 합계, 단계별 실패 수, 해시, 환경, 인벤토리 대조
- `photo_parity_cases.tsv`: 사진별 원본 SHA-256, 크기, Python 결과(leaf_px, lesion_px, ratio, grade, qc), 단계별 판정(`.` = 일치)
- `golden_SHA256SUMS.txt`: Python 골든 단계 파일 해시 전체(사진 자체와 골든 데이터는 크기 때문에 저장소에 없음)
- `env.txt`: 실행 환경

## 범위와 한계

1. **이미지 디코딩은 범위 밖**: 사진은 앱 로더(`load_image_srgb`: Pillow, EXIF 회전, sRGB 8비트)로 Python에서 풀고, 같은 RGB 바이트를 Rust에 넘긴다. 브라우저의 JPEG 디코더는 Pillow(libjpeg-turbo)와 마지막 비트가 다를 수 있으므로, 웹에서 같은 숫자를 보장하려면 디코딩 차이를 따로 확인해야 한다. (이번 106장은 EXIF 회전이 모두 1이었다.)
2. **네이티브 대조는 빠짐**: 실행한 기기에 Rust 도구가 없어 WASM만 대조했다. 네이티브와 WASM이 같은 비트를 내는 것은 합성 1,932건((DS-11 55 + 추가 221) × 7단계)에서 확인했다(ADR-010).
3. WASM 모듈은 클라우드에서 rustc 1.97.0으로 빌드해 임시 브랜치로 옮긴 뒤 SHA-256을 확인하고 썼다. 같은 소스·버전으로 빌드하면 같은 해시가 나와야 한다.

## 재현

```
# 저장소 루트, Node 18 이상
uv run python -m tools.phase5.run_photo_parity --src <ds19_paper_bg 폴더> --work <작업 폴더> \
    --batch 8 --inventory <ds19_paper_bg_inventory.csv> \
    [--targets wasm --wasm <lt_core.wasm>]   # Rust 도구가 있으면 이 줄 없이 네이티브+WASM 모두 대조
```

기대값: `ok` true, `n_fail` 0, `input_list_sha256`와 `golden_aggregate_sha256`가 위 표와 같음. 골든 해시는 Python·numpy·OpenCV 버전과 플랫폼이 같을 때 기준이다(Linux에서도 DS-11 골든은 Windows와 비트 동일했다).
