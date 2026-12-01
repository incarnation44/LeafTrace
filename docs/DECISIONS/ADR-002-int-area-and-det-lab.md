# ADR-002: 공통 정수 면적 축소(`int_area`) · 결정적 Lab(`det_lab`) 채택 및 대안 비교 실측

- 상태: 확정 (실측 벤치마크 및 단위 테스트 통과)
- 관련 파일: `src/leaftrace/constants.py`, `profiles/lab_tables.json`, `src/leaftrace/core/int_area.py`, `src/leaftrace/core/det_lab.py`, `tools/bench_phase2_core.py`, `tests/test_phase2_core.py`

## 1. 결정 요약

1. **축소 알고리즘 (`core/int_area.py`)**: `cv2.resize(..., INTER_AREA)`·Pillow `BOX`·외부 Rust 크레이트(`fast_image_resize`) 혼용을 폐기하고, Python과 Rust가 나눗셈 없는 동일한 정수 누적합 식과 반올림(`(s + d // 2) // d`)을 공유하는 `resize_area_int`를 채택한다.
2. **색공간 변환 (`core/det_lab.py`)**: `cv2.cvtColor(..., COLOR_RGB2LAB)`(`uint8`/`float32`) 대신, Python·Rust가 `profiles/lab_tables.json`의 IEEE-754 16진(`float.hex`) sRGB 선형화 표와 fdlibm 비트 시작값 기반 뉴턴 4회 세제곱근(`cbrt4`)을 공유하는 `float64` `rgb_to_lab`을 채택한다.
3. **단일 상수원 (`constants.py`)**: 결과 스키마 32열(`SCHEMA_VERSION=2`), `NON_DIAGNOSTIC_V1`, QC 9종, KPI 기준, 작업 해상도 상한(`WORK_LONG_SIDE_PX=1024`)을 한 파일에서 관리한다.

## 2. 대안 비교 · 실패(FAIL) 실측 근거 (`tools/bench_phase2_core.py`)

### 2-1. CIE Lab 색공간 변환 정확도 비교 (기준: `scikit-image.color.rgb2lab` float64, 32,768색 격자 · 합격 기준 `max_abs <= 0.01`)

| 방식 | `max_abs` | `max_L` | `max_a` | `max_b` | `mean_abs` | 판정 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 대안 1: `cv2.cvtColor` (`uint8` → 스케일 복원) | 2.137964 | 0.530748 | 2.137964 | 1.121001 | 0.211343 | **FAIL** (기준 213배 초과) |
| 대안 2: `cv2.cvtColor` (`float32`) | 0.314533 | 0.179786 | 0.314533 | 0.276057 | 0.078230 | **FAIL** (기준 31배 초과) |
| **채택: `det_lab.rgb_to_lab` (`float64` + hex LUT + `cbrt4`)** | **0.004856** | **0.001338** | **0.003794** | **0.004856** | **0.001340** | **PASS** (`<= 0.01`) |

- `cbrt4` vs `numpy.cbrt` 정밀도(`1e-6 ~ 2.0`, 100,000점): 최대 절대 오차 `2.22e-16` (float64 1 ULP 수준, 플랫폼 `libm` `pow`/`cbrt` 편차 제거).
- OpenCV `uint8`/`float32` Lab 변환은 양자화·단정밀도 근사 때문에 병반 경계의 미세한 황변/갈변 색차를 왜곡할 수 있으며, 브라우저 Rust WASM과 동일 결과를 보장하지 못해 기각했다.

### 2-2. 고해상도 축소 결정성 비교 (대안: `cv2.resize(INTER_AREA)` vs `PIL.Image.resize(BOX)`)

| 시험 입력 | 원본 → 작업 크기 | OpenCV vs Pillow 불일치 픽셀 | 불일치 비율 | 최대 채널 차 | `int_area` 실측 시간 |
| --- | --- | ---: | ---: | ---: | ---: |
| 합성 홀수 난수 이미지 | `1025×777 → 1024×776` | 794,564 / 794,624 | 99.99% | 173 | 169.19 ms |
| DS-19 실사 (`Alternaria/AL.jpg`) | `3024×4032 → 768×1024` | 486,994 / 786,432 | 61.92% | 27 | 1,370.68 ms |

- 서로 다른 라이브러리(OpenCV `INTER_AREA` vs Pillow `BOX`) 또는 크레이트는 소수점 반올림·경계 가중치 처리 차이로 61.92%~99.99%의 픽셀이 어긋났다(**FAIL**: 데스크톱 Python과 브라우저 Rust WASM 간 0픽셀 일치 불가).
- `int_area`는 순수 `int64` 누적합과 동일 반올림식으로 구현해 향후 Rust WASM과 1바이트(0픽셀) 차이 없이 일치시킬 수 있으며, `DS-19` 12MP 실사 축소(1,370.68 ms)를 Python vs Rust 성능 비교 기준선으로 활용한다.
