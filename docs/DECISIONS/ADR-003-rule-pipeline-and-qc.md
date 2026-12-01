# ADR-003: 규칙 기반 잎·병반 분할 후보 비교, 9종 QC 및 `train` 초기 프로파일(`tomato_v1.json`)

- 상태: Phase 2 잠정 고정 (`split_v1` `train` 전용 캘리브레이션, `val`/`test` 열람 0건) · Phase 3 E-05/E-09/E-13으로 최종 확정 예정
- 관련 파일: `src/leaftrace/core/`, `profiles/tomato_v1.json`, `tools/calibrate_train_stats.py`, `src/leaftrace/record/`

## 1. 결정 요약

1. **초기 잎 분할 전략 (`core/leaf_seg.py`)**: `ExG-ExR`을 주력 후보에서 제외하고, **16칸 MAD 테두리 배경 모델(`border_mad16`, 잔여 <8칸 시 `lab_chroma_otsu` 자동 폴백)**과 **`lab_chroma_otsu`** 두 후보를 Phase 3 `val` 평가(E-05)까지 병행 유지한다. 기본 실행 프로파일은 `border_mad16`로 두고, `ExG-ExR`은 비교 대조군으로만 남긴다.
2. **병반 판정 (`core/lesion_rule.py`)**: 건강 `train` 400잎의 `det_lab` `(a*, b*)` 2D 마할라노비스 거리 제곱과 분위수 사다리 `98.0 / 99.0 / 99.5 / 99.9 / 99.97` (`q*±1` 민감도 범위), 정반사(`L* > 90 ∧ C* < 10`) 제외, 단봉 Otsu `η` 게이트(`mid_ratio < 0.005 ∧ η < 0.45` 시 0 처리)를 사용한다.
3. **계수·무단위·QC (`core/quantify.py`, `core/qc.py`)**: 잎 미검출(`leaf_px == 0` 또는 면적 `< 1%`) 시 `ratio_pct`를 `0`이 아닌 `None(null)`로 기록하며, QC 9종 플래그(`BLUR`, `OVEREXP`, `LOW_CHROMA`, `SPECULAR`, `MULTI_LEAF`, `BG_NONUNIFORM`, `LEAF_TOUCHES_BORDER`, `GRADE_AMBIG`, `GATE_ZEROED`)를 전수 기록한다.
4. **32열 영속화 (`record/`)**: SQLite WAL(`user_version=2`)과 UTF-8 무BOM CSV 간 손실 없는 양방향 왕복을 보장하고, `px_per_cm=None`·절대경로 금지·수식 중화(`= + - @`) 옵션을 제공한다.

## 2. `train` 캘리브레이션 및 후보 3종 비교 실측 (`tools/calibrate_train_stats.py`)

### 2-1. `train` 전용 건강 잎 통계 (`Tomato___healthy` 400잎, `val`/`test` 0장)

- `healthy_mu_a = -14.699342`, `healthy_mu_b = 16.376715`
- 2×2 공분산: `cov_aa = 33.030979`, `cov_ab = -26.190948`, `cov_bb = 34.677031`
- 마할라노비스 `d^2` 분위수 사다리 `[98.0, 99.0, 99.5, 99.9, 99.97]` = **`[9.2611, 12.4764, 16.5437, 28.9551, 38.2852]`** (기준 `q_index=2`: `16.5437`)
- QC 초기 기준: `blur_laplacian_p01 = 788.2922`, `bg_lab_std_p99 = 25.5470`

### 2-2. 잎 분할 후보 3종 비교 실측 (`train` 6군 120장 + 가장자리 갈변 병반 합성 케이스)

| 후보 방식 | `train` 120장 평균 잎 Dice | 가장자리 갈변 잎 Dice | 가장자리 갈변 병반 보존율(Recall) | 판정 및 해석 |
| --- | ---: | ---: | ---: | --- |
| 대조군 A: `exg_exr` (`3G - 2.4R - B > 0`) | 0.9008 | 0.9671 | **0.0000 (0%)** | **FAIL (주력 제외)**: 전체 잎 Dice는 높아 보이나 잎 외곽의 갈색 병반을 배경으로 오인해 전부 절단 |
| 후보 B: `lab_chroma_otsu` (Lab 채도 Otsu) | **0.9279** | **1.0000** | **1.0000 (100%)** | **PASS**: 무채색 배경 대비 채도 분리 우수, 가장자리 갈변 보존 |
| **기본 후보 C: `border_mad16` (16칸 MAD + 폴백)** | **0.8951** | **1.0000** | **1.0000 (100%)** | **PASS (폴백 29/120회 작동)**: 가장자리 갈변 100% 보존, 배경 불균일 시 B로 안전 폴백. Phase 3 `val` E-05에서 B·C 최종 비교 확정 |

## 3. 발표 활용 근거 포인트

- **평균 점수의 함정 입증**: `exg_exr`은 120장 평균 Dice `0.9008`, 합성 전체 잎 Dice `0.9671`로 정상처럼 보이지만 실제 핵심 타깃인 **가장자리 갈변 병반 재현율이 0%**로 붕괴함을 실측으로 증명했다.
- **데이터 누수 Zero 원칙 유지**: 모든 초기 캘리브레이션과 후보 비교는 `split_v1_dev.csv`의 `train` 분할에서만 수행했으며 `val`/`test`는 1장도 열람하지 않았다.
