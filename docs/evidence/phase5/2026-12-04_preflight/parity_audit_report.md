# 해결 3 — PC↔웹 0픽셀 일치 함정 실측 감사 (DS-11 55건)

- 작성일: 2026-12-04
- 성격: 읽기 전용 대조. Python 정본(`src/leaftrace/core/*`, `profiles/tomato_v1.json`) 수정 0줄.
- 대상: `phase5_prep_report.md` §3-3의 고위험 6가지 (`hypot`, `atan2`/`degrees`, `round`, 합 순서, OpenCV 형태학, OpenCV 회색 변환·라플라시안)
- 원자료: `parity_audit_report.json` (이 폴더, SHA-256 `9727198b26a0cb40a0bfd0b478fd953c0d8bbcfe03c574ac6d49d51e2ab40b55`)
- 골든 덤프 파일 목록: `golden_ds11_SHA256SUMS.txt` (이 폴더)

## 0. 한 줄 요약

DS-11 55건에서는 6가지 함정 모두 **마스크 뒤집힘 0픽셀, QC 플래그 변화 0건**이었다. 하지만 비트 단위로는 `hypot`·`atan2`가 플랫폼마다 1 ULP씩 다르고, `round`는 DS-11에 없는 해상도(긴 변 320·576·640, 짧은 변 50·90·…·1010)에서 실제로 값이 달라진다. 0픽셀 일치를 유지하려면 Rust 쪽 구현 규칙을 아래 7절처럼 정해 두어야 한다. Rust로 옮긴 `int_area`와 `det_lab`은 네이티브와 WASM 모두 55건 0픽셀·비트 일치였다.

## 1. 실행 환경과 재현 방법

| 항목 | 값 |
| --- | --- |
| Python 쪽 | Windows AMD64, Python 3.12.14, numpy 2.5.5, OpenCV 4.14.0 |
| Rust 쪽 | WSL2 Ubuntu-24.04, rustc 1.100.1, 대상 `x86_64-unknown-linux-gnu`(네이티브), `wasm32-unknown-unknown`(WASM) |
| WASM 실행 | Windows Node v24.19.0에서 `WebAssembly.instantiate`로 직접 실행 (브라우저 아님) |
| Rust 의존성 | 없음 (표준 라이브러리만, `--offline` 빌드) |

| 파일 (저장소 밖) | SHA-256 |
| --- | --- |
| `D:/LeafTrace_work/phase5/dump_ds11_golden.py` | `9846c3f727b2069bda93fedf0ee8217eed663f91a434baefa05374479efb9ba1` |
| `D:/LeafTrace_work/phase5/parity_audit.py` | `fa1bc756a7eb8d135a1b2ad9ddece2726f0768e62124c7f796be0b67af07ab01` |
| `D:/LeafTrace_work/phase5/rust_parity/src/lib.rs` | `e353c0f85837cbd37c789fded993495a9d995afe676c8768e2e13aa7746086c2` |
| `D:/LeafTrace_work/phase5/rust_parity/src/bin/native_check.rs` | `8eb8981d6b9ee643d2e719272a87af82e6e2458f34efac8ed3699a57becadf9a` |
| `D:/LeafTrace_work/phase5/rust_parity/wasm_check.mjs` | `01de54c237e32e4c58c7cb381afc666423388fa5757b77987a217cd88f02563f` |
| `lt_parity.wasm` (빌드 결과) | `99c33eddc11beb9f87e653020dd93a02d13aff4c9041d9e9572b90c1f965e91f` |
| `native_check` (빌드 결과) | `3ca771da80df0abd232177d4df34ca15dcfa67ead9c51ac7245cd62f32e3dc14` |

재현 (저장소 루트에서):

```powershell
uv run python D:/LeafTrace_work/phase5/dump_ds11_golden.py --out D:/LeafTrace_work/phase5/golden_ds11
uv run python D:/LeafTrace_work/phase5/parity_audit.py --out D:/LeafTrace_work/phase5/parity_audit_report.json
```

감사 스크립트는 정본 파일을 고치지 않는다. 실행 중에만 `np.hypot`, `np.arctan2`, `np.degrees`, `np.var`, `np.std`, `cv2.*`와 모듈의 `round`를 감싸 실제 입력을 기록하고, `finally`에서 원래대로 돌려 놓는다. 대체 구현으로 다시 돌릴 때도 같은 방식이다. 감사 시작 때 감싸지 않은 상태로 55건을 다시 돌려 골든과 0픽셀 차이임을 먼저 확인했다(`baseline_vs_golden`).

## 2. 골든 덤프 (7단계 중간 출력)

- 위치: `D:/LeafTrace_work/phase5/golden_ds11/` (118 MB, 저장소 밖)
- 건마다 `00_input_rgb.u8`, `01_int_area_rgb.u8`, `02_lab.f64le`, `03_leaf_mask.u8`, `04_mask_lo/mid/hi.u8`, `05_quantify.json`, `06_qc_flags.json`, `07_record.json`(32열, `result_id`·`run_id`·`ts_utc`·`analyze_ms`는 `null`, `extra_json`에서 `decode_resize_ms` 제외), `case.json`(모양·스칼라·실수 hex). 전체 `cases.tsv`, `INDEX.json`, `SHA256SUMS.txt`.
- 단계별 결과와 `analyze_rgb_array` 32열 레코드가 55건 모두 서로 맞음(`all_records_consistent: true`).

| 실행 | 파일 수 | 집계 SHA-256 | `INDEX.json` SHA-256 |
| --- | --- | --- | --- |
| 1회차 `golden_ds11/` | 606 | `398bede57a2d9e2bc1ee525bff8245ae52ac4dfc9c8ed2ce6de1739ea27273a2` | `158a493d02c499f28d27006b226548c4e7398cea29983428d309d84b2ddbeb14` |
| 2회차 `golden_ds11_run2/` | 606 | `398bede57a2d9e2bc1ee525bff8245ae52ac4dfc9c8ed2ce6de1739ea27273a2` | `158a493d02c499f28d27006b226548c4e7398cea29983428d309d84b2ddbeb14` |

2회차 폴더의 실제 파일 606개를 1회차 `SHA256SUMS.txt`로 `sha256sum -c` 해서 606개 모두 OK였다.

DS-11 작업 크기는 256×256(54건)과 193×257(1건, 높이×너비)뿐이다. 이 점이 3절 `round` 결과를 읽을 때 중요하다.

## 3. Rust 최소 비교 — `int_area`, `det_lab`

같은 Rust 소스를 네이티브와 WASM으로 빌드해 골든 덤프의 입력을 넣고 결과를 바이트·비트로 비교했다.

| 단계 | 네이티브 | WASM |
| --- | --- | --- |
| 1 `int_area` (`work_size` + `resize_area_int`) | 55건 모두 0픽셀 차이 | 55건 모두 0픽셀 차이 |
| 2 `det_lab` (`rgb_to_lab`, `cbrt4`) | 55건 모두 비트 차이 0 | 55건 모두 비트 차이 0 |
| `lab_tables.json`의 `eps_hex`, `kappa_hex` vs Rust `216/24389`, `24389/27` | 비트 일치 | 비트 일치 |

Rust에는 hex 실수 해석기가 없어서, `0x1.<13자리>p<지수>` 형식을 직접 비트로 바꾸는 함수를 넣었다. LUT 256개는 `profiles/lab_tables.json` 원문을 그대로 읽는다.

## 4. 함정별 결과

### 4-1. `np.hypot` vs `sqrt(a*a + b*b)`

호출 위치: `leaf_seg._segment_border_mad16` 108회, `lesion_rule.detect_lesions` 54회, `qc.compute_qc_flags` 54회. 기록된 값 14,092,036개, 서로 다른 `(a, b)` 쌍 25,973개.

| 구현 (numpy `np.hypot` 대비) | 비트가 다른 쌍 | 최대 ULP | 최대 절대 오차 |
| --- | --- | --- | --- |
| numpy `np.sqrt(a*a+b*b)` | 0 / 25,973 | 0 | 0 |
| Rust WASM `(a*a+b*b).sqrt()` | 0 / 25,973 | 0 | 0 |
| CPython `math.hypot` | 4,177 | 1 | 7.1e-15 |
| Rust 네이티브 `f64::hypot` (glibc) | 4,164 | 1 | 7.1e-15 |
| Rust WASM `f64::hypot` (wasm32 libm) | 4,177 | 1 | 7.1e-15 |
| JS `Math.hypot` (V8) | 8,803 | 2 | — |

- 이 PC의 numpy `np.hypot`은 기록된 모든 쌍에서 단순식 `sqrt(a*a+b*b)`와 비트가 같았다. 반대로 Rust의 `f64::hypot`은 네이티브·WASM 모두 약 16%에서 1 ULP 다르다.
- 문턱값 근처 값: 5.0, 6.0, 8.0, 10.0 문턱에서 ±1e-12, ±1e-9, ±1e-6 안에 든 값은 0개. 가장 가까운 거리 5.79e-4.
- 정본을 대체 구현으로 바꿔 55건을 다시 돌린 결과 (잎·병반 3단 마스크 뒤집힘 픽셀, 바뀐 건수):

| 대체 | 잎 | lo | mid | hi | QC 바뀐 건 | `otsu_eta` 비트 바뀐 건 |
| --- | --- | --- | --- | --- | --- | --- |
| `sqrt(a*a+b*b)` | 0 | 0 | 0 | 0 | 0 | 0 |
| Rust WASM `f64::hypot` 값 그대로 재생 | 0 | 0 | 0 | 0 | 0 | 0 |
| Rust 네이티브 `f64::hypot` 값 그대로 재생 | 0 | 0 | 0 | 0 | 0 | 0 |

### 4-2. `np.arctan2` + `np.degrees` (색상각)

호출 54회(잎이 있는 건마다 1회), 서로 다른 `(a, max(b,2))` 쌍 5,631개.

| `atan2` 구현 (numpy 대비) | 비트가 다른 쌍 | 최대 ULP |
| --- | --- | --- |
| `math.atan2` (Windows CRT) | 0 | 0 |
| Rust 네이티브 `f64::atan2` (glibc) | 12 | 1 |
| Rust WASM `f64::atan2` (wasm32 libm) | 976 | 1 |
| JS `Math.atan2` (V8) | 976 | 1 |

| 도(°) 변환 (`np.degrees` 대비) | 비트가 다른 값 | 최대 ULP |
| --- | --- | --- |
| `x * (180/pi)` (상수 먼저) | 0 / 5,631 | 0 |
| `math.degrees` | 0 | 0 |
| Rust `to_degrees` (네이티브·WASM) | 0 | 0 |
| `x * 180 / pi` (왼쪽부터 계산) | 1,364 | 1 |

`d_hue = hue - ref_hue`(잎 안 픽셀)가 문턱값에 얼마나 붙어 있나 (54건 합계):

| 문턱 | ±1e-12 | ±1e-9 | ±1e-6 | 가장 가까운 거리 |
| --- | --- | --- | --- | --- |
| `seed_hi` 20.4547 | 0 | 0 | 0 | 0.659 |
| `seed_mid`·`weak_lo` 27.3747 | 0 | 0 | 0 | 0.1536 |
| `weak_hi` 17.7472 | 0 | 0 | 0 | 0.280 |
| `seed_lo` 33.4577 | 0 | 0 | 0 | 0.599 |
| `eligible`의 `d_hue > 0` | 842,126 | 842,126 | 842,126 | 0 |

- 마지막 줄은 `ref_hue`(25백분위)가 어떤 픽셀의 색상각과 정확히 같아서 `d_hue`가 정확히 0인 픽셀들이다. 같은 입력에 같은 함수를 쓰면 0은 0으로 남으므로 지금은 안전하다. 다만 `np.percentile`(선형 보간)을 Rust에서 조금이라도 다르게 옮기면 이 84만 픽셀이 한꺼번에 `eligible`로 넘어갈 수 있다. `otsu_eta` 입력이 바뀌는 자리다.
- 다시 돌린 결과: `math.atan2`, `x*180/pi`, Rust 네이티브 `atan2`, Rust WASM `atan2`, 그리고 WASM `hypot`+`atan2`+`to_degrees`를 한꺼번에 바꾼 경우 모두 마스크 뒤집힘 0픽셀, QC 변화 0건, `otsu_eta` 비트 변화 0건.

### 4-3. Python `round()` vs Rust `f64::round()`

정본의 맨 `round()` 자리는 5곳이다: `leaf_seg` 띠 폭 `round(0.05*min(h,w))`, `lesion_rule`의 `round(9*scale**2)`, `round(2.0*scale)`, `round(1.0*scale)`, `round(16*scale**2)` (`scale = max(h,w)/256`).

- DS-11에서 실제로 들어간 값: `leaf_seg` 9.65, 12.8 / `lesion_rule` 1.0, 1.00390625, 2.0, 2.0078125, 9.0, 9.0704…, 16.0, 16.1252…. 0.5 경계가 하나도 없어 Python과 Rust 결과 차이 0건.
- Rust `f64::round`는 0에서 먼 쪽 반올림임을 실제 출력으로 확인했고, Rust `f64::round_ties_even`은 3,965개 입력 전부에서 Python `round`와 같았다. WASM과 네이티브 결과도 같았다.
- 긴 변 128~1024 전부를 돌린 결과, 상하한(`min`/`max`)을 적용한 **최종값이 달라지는 해상도**:

| 긴 변 | 자리 | Python | Rust `f64::round` |
| --- | --- | --- | --- |
| 320 | `er_seed` (`round(2.0*scale)`) | 2 | 3 |
| 576 | `er_seed` | 4 | 5 |
| 640 | `er_weak` (`round(1.0*scale)`) | 2 | 3 |

  128(`er_weak` 0.5)과 832(`er_seed` 6.5)도 반올림 결과는 다르지만 상하한 때문에 최종값은 같다. `round(9*scale**2)`, `round(16*scale**2)`는 이 범위에서 0.5가 나오지 않았다. `scale**2`와 `scale*scale`은 897개 해상도 모두 같았다.
- 짧은 변 1~1024를 돌린 결과, 띠 폭(`max(2, round(0.05*m))`) **최종값이 달라지는 짧은 변**: 50, 90, 130, 170, …, 1010 (50부터 40씩, 25개). `0.05*50`이 부동소수로 정확히 2.5가 되기 때문이다. 예: 50 → Python 2, Rust 3 / 90 → 4 vs 5 / 130 → 6 vs 7.
- 소수 자리 반올림 (`round(x, 6)` 비율, `round(x, 4)` `otsu_eta`·`specular_ratio`):

| Rust 구현 | `round(x,6)` 1,000,162개 중 다른 값 | `round(x,4)` 1,000,110개 중 다른 값 | DS-11 실제 값 |
| --- | --- | --- | --- |
| `(x*1e6).round()/1e6` | 1 | 0 | 0 |
| `format!("{:.6}", x).parse()` | 0 | 0 | 0 |

  다른 1건: `x = 79.8590625`(실제 값은 79.85906249999999317…). Python은 79.859062, 단순식은 `x*1e6`이 정확히 79859062.5가 되어 79.859063. 무작위 표본은 잎 픽셀 1~1,048,576, 병반 픽셀 0~잎 픽셀 범위, 시드 20261204. 네이티브와 WASM 결과가 같았다.

### 4-4. 합 순서 (`np.var`, `np.std`, `np.sum`)

먼저 numpy의 쌍별 합 규칙(블록 128, 누산기 8개, 그 위로는 반씩 나눠 재귀)을 Python으로 옮겨 `np.add.reduce`와 크기 13종(1~100,003)에서 비트가 같음을 확인했다(13/13).

| 대상 | 호출 수 | numpy가 실제로 쓰는 순서 | 다른 순서로 바꿨을 때 비트 차이 | 문턱 뒤집힘 | 문턱까지 최소 거리 / 순서 차이 최대 크기 |
| --- | --- | --- | --- | --- | --- |
| `BLUR` 라플라시안 분산 (문턱 788.2922) | 55 | 1차원 쌍별 합 (재현 55/55 비트 일치) | 순차 합: 2건, 최대 4,429 ULP | 순차 0, 정확합(`math.fsum`) 0 | 250.71 / 2.5e-10 |
| `BG_NONUNIFORM` 배경 Lab 표준편차 합 (문턱 25.547) | 55 | `axis=0` 축소라 **행 단위 순차 누적** (재현 55/55 비트 일치) | 열마다 쌍별 합: 55건 모두 다름, 정확합: 55건 모두 다름 | 0 / 0 | 1.931 / 7.0e-11 |
| `otsu_eta` (문턱 0.45) | 42 | `np.var`는 1차원 쌍별, 256칸 `np.sum`도 쌍별 (재구현 42/42 비트 일치) | 순차: 5건, 정확합: 3건, 최대 2 ULP | 0 / 0, 레코드의 `round(eta,4)` 변화 0 | 0.216 |

- 주의할 점: 같은 `np.std`라도 `(N,3)` 배열을 `axis=0`으로 줄이면 쌍별이 아니라 행 순서대로 더한다. Rust에서 "numpy는 쌍별 합"이라고 한 가지로만 옮기면 `BG_NONUNIFORM` 값이 55건 모두 비트가 달라진다.
- DS-11에서는 `0 < mid_ratio < 0.005`인 건이 0건이라 `otsu_eta` 게이트가 실제로 작동할 기회가 없었다. 게이트 뒤집힘이 0인 것은 이 때문이기도 하다.

### 4-5. OpenCV 타원 커널과 `erode`/`dilate`/`morphologyEx` 테두리

- 정본이 실제로 만든 커널: 3×3, 5×5, 11×11 (모두 `MORPH_ELLIPSE`). 덤프한 모양(1은 켜진 칸):

```
3x3: 010 / 111 / 010
5x5: 00100 / 11111 / 11111 / 11111 / 00100
11x11: 00000100000 / 00111111100 / 01111111110 / 11111111111 ×5 / 01111111110 / 00111111100 / 00000100000
```

  7×7, 9×9, 13×13도 JSON에 남겼다(`T5_morphology.ellipse_kernels_cv2`).
- 커널 식 재구현(`r=k//2`, 행마다 `dx = rint(r*sqrt((r²-dy²)/r²))`)이 k=1~15 전부에서 OpenCV와 같았다.
- 테두리: `erode`는 바깥을 255(최대값), `dilate`는 0으로 본다. 이것으로 NumPy 재구현을 만들어 정본이 실제로 부른 호출과 하나씩 비교했다.

| 호출 위치 | 연산·커널 | 호출 수 | 다른 픽셀 | 그중 테두리 픽셀 |
| --- | --- | --- | --- | --- |
| `lesion_rule.detect_lesions` | erode 5×5 | 54 | 0 | 0 |
| `lesion_rule.detect_lesions` | erode 3×3 | 54 | 0 | 0 |
| `lesion_rule._clean_mask` | open 3×3 | 282 | 0 | 0 |
| `lesion_rule._clean_mask` | close 3×3 | 282 | 0 | 0 |
| `qc.background_lab_std_sum` | dilate 11×11 | 54 | 0 | 0 |

  추가로 1~39픽셀 무작위 마스크 40장 × 커널 5종 × 연산 4종 = 800회 비교도 800/800 같았다. 모든 값이 1인 영상을 erode해도 테두리가 남는 것, 모서리 한 점을 dilate한 결과도 확인했다.

### 4-6. OpenCV `cvtColor(RGB2GRAY)`와 `Laplacian(CV_64F)`

- **회색 변환 식 정정**: 사전 보고서가 후보로 적었던 14비트 식 `(R*4899 + G*9617 + B*1868 + 8192) >> 14`는 OpenCV 4.14.0과 다르다. 2^24 = 16,777,216색 전부를 넣어 보니 43,864색이 달랐고, DS-11 실제 호출에서도 5픽셀이 달랐다.
- 실제 식은 15비트 `(R*9798 + G*19235 + B*3735 + 16384) >> 15` (가중치 합 32768). 16,777,216색 전부와 DS-11 실제 호출 55회 모두 0픽셀 차이.
- 라플라시안: `ksize=1` 기본값은 3×3 `[[0,1,0],[1,-4,1],[0,1,0]]`, 테두리 `BORDER_REFLECT_101`. NumPy로 `np.pad(mode="reflect")` + 4이웃 합 − 4×중심을 만들어 비교했다.
  - DS-11 실제 호출 55회: `max_abs_diff = 0.0`, 분산(`.var()`)도 55/55 비트 일치.
  - 크기 2×2, 2×3, 3×5, 7×4, 31×17, 256×192 무작위 영상도 모두 0.0.

## 5. 위험도 다시 매기기

| 함정 | 사전 보고서 | 이번 실측 (DS-11) | 다시 매긴 위험 |
| --- | --- | --- | --- |
| `hypot` | 높음 | 비트 차이 16%(Rust libm), 뒤집힘 0 | **중간**. Rust에서 `(a*a+b*b).sqrt()`를 쓰면 이 PC numpy와 비트 일치 |
| `atan2`·`degrees` | 높음 | WASM 17% 1 ULP, 뒤집힘 0, 최소 여유 0.15° | **중간~높음**. 비트 일치 수단이 아직 없음. 실사진에서 더 재야 함 |
| `round` | 중간 | DS-11 차이 0, 하지만 실제 해상도 28곳에서 최종값 달라짐 | **높음(확정)**. `round_ties_even` 필수 |
| 합 순서 | 중간 | 순서마다 비트 차이, 뒤집힘 0 | **중간**. numpy 순서(쌍별 / `axis=0` 순차)를 그대로 옮기면 비트 일치 |
| 형태학 | 중간 | 0픽셀 | **낮음**. 커널·테두리 규칙 확정 |
| 회색·라플라시안 | 중간 | 15비트 식으로 0픽셀 | **낮음**. 단, 14비트 식으로 옮기면 틀림 |

## 6. 이번 감사로 못 본 것 (미확인)

1. **Linux numpy의 `np.hypot`**: WSL에 numpy가 없고 설치가 금지라 재지 못했다. Linux numpy가 glibc `hypot`을 쓴다면, 이번 Rust 네이티브(glibc) 결과처럼 Windows numpy와 4,164쌍에서 1 ULP 다를 수 있다. 그러면 Windows에서 만든 골든과 Linux CI에서 만든 골든이 다를 수 있다.
2. **브라우저 WASM**: WASM은 Node(V8)에서 돌렸다. 같은 `.wasm` 파일이므로 Chrome·Edge에서도 같을 것으로 보지만 브라우저에서는 실행하지 않았다.
3. **실사진**: DS-11은 합성이라 색 종류가 적다(`hypot` 쌍 25,973개, `atan2` 쌍 5,631개). 실사진(DS-19 등)에서는 문턱 근처 픽셀이 생길 수 있다. 이번에는 DS-19를 열지 않았다.
4. **DS-11 해상도 편중**: 작업 크기가 256과 257뿐이라 `round` 차이가 나는 해상도를 한 건도 실제로 지나가지 않았다. 4-3의 표는 식으로 계산한 결과다.
5. 이번 6가지에 들지 않은 `np.percentile`/`np.median`(선형 보간), `connectedComponents` 라벨 순서, `floodFill`, `threshold(OTSU)`, JSON 실수 문자열 표기(Python `repr`과 Rust 출력 형식 차이)는 감사하지 않았다.
6. `otsu_eta` 게이트는 DS-11에서 한 번도 켜질 조건이 아니었다. 게이트가 켜지는 사례로 따로 재야 한다.

## 7. Phase 5 Rust 구현에 넘길 규칙 (제안)

정본 수정 없이 지금 바로 정할 수 있는 것:

1. `hypot` 자리 3곳은 Rust에서 `f64::hypot`이 아니라 `(a*a + b*b).sqrt()`로 쓴다. 이 PC numpy와 25,973쌍 모두 비트 일치했다.
2. 도 변환은 `x * (180.0 / PI)` 또는 `to_degrees()`. `x * 180.0 / PI`는 쓰지 않는다.
3. 맨 `round()` 5곳은 `f64::round_ties_even()`. `round(x, 6)`, `round(x, 4)`는 `format!("{:.N}")` 후 다시 해석하는 방식처럼 십진 정확 반올림으로 한다. `(x*1e6).round()/1e6`은 쓰지 않는다.
4. `np.var`/`np.mean`(1차원 연속 배열)과 256칸 `np.sum`은 numpy 쌍별 합을 그대로 옮긴다. `np.std(..., axis=0)`의 `(N,3)` 배열은 행 순서 누적으로 옮긴다. 두 규칙의 Python 재현 함수는 `parity_audit.py`의 `np_pairwise`, `std_cols_seq_rows`.
5. 회색 변환은 15비트 식, 라플라시안은 REFLECT_101, 형태학은 덤프한 커널과 상수 테두리(erode 255, dilate 0).

별도 승인이 필요한 것 (정본 수정):

6. `atan2`는 플랫폼마다 1 ULP 차이를 없앨 방법이 지금 없다. 선택지는 (가) 양쪽에 같은 결정적 `atan2`를 두는 정본 수정, (나) DS-11·DS-19에서 뒤집힘 0을 확인하는 것으로 허용 오차를 두는 것. 이번 결과(0픽셀, 최소 여유 0.15°)는 (나)를 뒷받침하지만, 실사진 측정 전에는 정하지 않는다.
7. 미확인 1번(Linux numpy `hypot`)이 실제로 다르다면 정본 쪽도 `np.sqrt(a*a + b*b)`로 바꾸는 것을 검토한다. 이번 실측에서 그렇게 바꿔도 DS-11 결과는 0픽셀 차이였다.
