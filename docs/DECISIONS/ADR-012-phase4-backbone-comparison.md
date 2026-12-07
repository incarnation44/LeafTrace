# ADR-012: Phase 4 백본 4종 비교 실험 (불채택, B1 유지)

- 날짜: 2026-12-07
- 상태: 불채택. 백본 교체 효과 없음 — 기본 U-Net은 B1(U-Net + MobileNetV3-Small, 입력 256, ADR-007)을 유지하고 데이터 보강(실사진 30장 추가 등)으로 전환한다.
- 근거 파일(로컬 작업 폴더, git 밖): `D:/LeafTrace_work/backbone_eval/`, `D:/LeafTrace_work/backbone_runs/`, `D:/LeafTrace_work/kaggle_bb/LeafTrace_colab_out/` (Kaggle 노트북 `berber44/leaftrace-backbone-kaggle-2gpu` v2 산출물 + Colab 1회 완료분)
- 모델 파일(git 밖, `*.onnx`·`*.pt`는 `.gitignore` 대상): `D:/LeafTrace_work/backbone_runs/bb_<백본>_s<시드>/leaftrace_unet.onnx` (기준선 B1: `D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/leaftrace_unet.onnx`). 전체 SHA-256은 §7에 기록.
- 관련 코드: `tools/phase4/train_unet_kaggle.py`, `tools/phase4/summarize_backbone_runs.py`, `tools/phase4/eval_unet_gates.py`, `tools/phase4/colab/backbone_experiments.ipynb`
- 앞선 기록: ADR-007(B1), ADR-008(B4 해상도 불채택), ADR-009(Cloudflare 25 MiB 한도), ADR-011(2단계 R·L 불채택), `docs/evidence/phase4/2026-12-05_backbone_cost/`(사전 웹 비용·실험 계획)

## 1. 한 줄 결론

사전 웹 비용 스크리닝을 통과한 백본 4종(`unet_mnv3l`, `fpn_effb0`, `unetpp_mnv3s`, `segformer_b0`)을 B1과 같은 DS-18 꾸러미·ND-02 손실·2시드(`20261127`, `20261128`)로 비교한 결과, 사전 등록 규칙으로 뽑힌 후보 `segformer_b0`(시드 20261127)는 DS-17 val 20장에서 병반 Dice `0.4824`로 B1(`0.4826`)과 차이가 없었다(짝비교 차 `−0.0003`, 95% CI `[−0.0631, +0.0624]`). 면적비 MAE(`6.8542` 대 `6.11` pp), 건강 잎 과검률(`3%` 대 `0%`), FP32 CPU 추론 지연(P50 `69.4` 대 `29.3 ms`)은 모두 B1보다 불리했고 KPI(Dice ≥ `0.60`, MAE ≤ `5.0` pp)에도 못 미쳤다. 백본 교체 효과는 없으므로 B1을 유지하고 실사진 학습 라벨 보강(+30장 추가 등)으로 전환한다.

## 2. 왜 해 봤나

- ADR-007의 B1(U-Net + MobileNetV3-Small, 입력 256)은 DS-17 val 20장에서 병반 Dice `0.4826`, 면적비 MAE `6.11` pp로 KPI(`0.60` / `5.0` pp)에 못 미쳤다.
- 이후 입력 해상도 확대(ADR-008, 384·512)와 실사진 반복 R·Focal Tversky 손실 L(ADR-011)을 차례로 검증했으나 모두 B1을 넘지 못했다.
- 학습 방식(대조 C: `--loss nd02 --real-repeat 1`)과 데이터를 고정한 상태에서 모델 구조(인코더·디코더)만 바꿨을 때 ImageNet 사전학습 특징이 실사진으로 더 잘 옮겨가는지 따로 재 보기 위해 백본 4종을 비교했다(`docs/evidence/phase4/2026-12-05_backbone_cost/EXPERIMENT_PLAN.md`).
- 사전 웹 비용 측정(`2026-12-05_backbone_cost/README.md`)에서 9종 중 웹 P95 KPI(≤ `150 ms`) 여유가 부족한 `unetpp_mnv3l`·`unetpp_effb0`과 중복 인코더인 `unet_effb0`을 빼고 4종을 넣었다. `segformer_b1`(52.2 MB)은 `segformer_b0`가 B1을 이길 때만 검토하기로 사전 제한했다.

## 3. 실험 설계 및 실행 출처

| 항목 | 값 |
| --- | --- |
| 코드 | `tools/phase4/train_unet_kaggle.py`, 8회 학습·4회 게이트 B 모두 바이트 동일(`script_sha256`: `0a966752…c73f`). Kaggle 7회는 커밋 `26ea9a01…89e755`, Colab 1회는 커밋 `365717d5…50f5fb`에서 동일 파일 취득 |
| 데이터 | B1·2단계와 같은 DS-18 꾸러미. `manifest.csv` SHA-256 `216edefe…7b6d13` (8회 모두 `colab_run.json`에서 일치 확인). 학습 `2,562`장(실사진 `ds16` 15장 포함), devval `full=1` `258`장(실사진 `ds16` 5장, 건강 잎 51장 포함) |
| 후보 백본 (4종) | `unet_mnv3l` (`unet` + `tu-mobilenetv3_large_100`), `fpn_effb0` (`fpn` + `tu-efficientnet_b0`), `unetpp_mnv3s` (`unetplusplus` + `tu-tf_mobilenetv3_small_100`), `segformer_b0` (`segformer` + `mit_b0`) |
| 공통 학습 인자 | `--epochs 60 --patience 1000 --select-metric real_dice --batch-size 16 --lr 3e-4 --num-workers 2`, 손실 `nd02`, `--real-repeat 1`, 입력 `256`, ImageNet 사전학습 가중치 |
| 시드 | `20261127`, `20261128` (백본별 2회, 총 8회 + 백본별 게이트 B 4회) |
| 체크포인트 선택 | `ds16` 실사진 devval 5장 `real_dice` 기준(MCID `0.02`, devval 건강 잎 과검 ≤ `0.05`). DS-17 val 20장과 봉인 데이터는 학습·선택에 쓰지 않았다 |
| 후보 선정 규칙 | `summarize_backbone_runs.py` 사전 규칙: 두 시드 모두 devval 건강 게이트 및 게이트 D 통과(`eligible = true`)한 백본 중 2시드 평균 `real_dice` 1위(동률 시 표준편차 → P95 낮은 쪽) |
| 최종 대조 | 선정 후보에 대해 로컬 CPU에서 `eval_unet_gates.py gate-c --baseline-model <B1 onnx>`로 DS-17 val 20장 + 건강 잎 100장 1회 평가 |
| 채택 조건 | B1 대비 짝비교 병반 Dice 차 95% CI 하한 `> 0`, 또는 평균 차 `≥ +0.02`이면서 MAE 비악화, 그리고 Cloudflare 실측 P95 `≤ 150 ms` |

### 실행 출처 구분 (Kaggle 7회 + Colab 1회)

- **Kaggle T4 × 2 (`berber44/leaftrace-backbone-kaggle-2gpu` v2)**: `bb_unet_mnv3l_s20261127`이 앞서 Colab에서 완료됐기 때문에 Kaggle 노트북에서 `SKIP = {('unet_mnv3l', 20261127)}`으로 두고 나머지 학습 7회(`fpn_effb0` 2회, `segformer_b0` 2회, `unetpp_mnv3s` 2회, `unet_mnv3l` 시드 20261128 1회)와 백본별 게이트 B 4회를 병렬 실행했다. Kaggle 산출물 체크섬 `SHA256SUMS.txt`(`72ac2446…bd5a`) 65/65 파일이 로컬 복사본(`D:/LeafTrace_work/kaggle_bb/LeafTrace_colab_out/`)과 일치하며, 이 중 `kaggle_summary.csv`를 제외한 64/64 실행 파일이 `D:/LeafTrace_work/backbone_runs/`와 바이트 단위로 같다. 환경은 `torch 2.11.0+cu130`, `timm 1.0.30`, `onnx 1.23.2`, `onnxruntime 1.32.0`.
- **Google Colab T4 (1회)**: `bb_unet_mnv3l_s20261127` 1회만 Colab에서 먼저 실행했다(`data_root=/content/leaftrace_data`, `torch 2.14.1+cu130`, `timm 1.0.31`, `onnx 1.23.2`, `onnxruntime 1.32.0`). 스크립트 해시(`0a966752…c73f`)와 데이터 매니페스트 해시(`216edefe…7b6d13`), 학습 인자는 Kaggle 7회와 같다.
- **수치 표기 주의**: Kaggle 요약표(`kaggle_summary.csv`, 7회)만 보면 `unet_mnv3l`이 시드 20261128 단독값 `0.5076`(약 `0.508`)으로 보이지만, Colab 완료분 시드 20261127(`0.4561`)을 합친 2시드 평균(`backbone_summary.md`, 8회)은 `0.4818 ± 0.0364`다. 아래 §4-2에서 2시드 평균과 시드별·플랫폼별 수치를 모두 함께 적는다.

## 4. 결과

### 4-1. 게이트 B (무작위 초기화 32장 200스텝 과적합 점검)

Kaggle T4에서 백본별 1회(`seed=20261127`, `n_samples=32`, `steps=200`, `AdamW lr=0.001`, 결정적 커널 고정) 실행했다. 통과 기준은 `final_loss ≤ 0.10` 그리고 `lesion_dice ≥ 0.85`다.

| 백본 | final_loss (≤ 0.10) | lesion_dice (≥ 0.85) | leaf_dice | healthy_fp_rate | 판정 |
| --- | --- | --- | --- | --- | --- |
| `unet_mnv3l` | 0.138572 | 0.755234 | 0.969019 | 0.0 | 미통과 |
| `fpn_effb0` | 0.110514 | 0.818560 | 0.979814 | 0.0 | 미통과 |
| `unetpp_mnv3s` | **0.087521** | **0.874911** | 0.982662 | 0.0 | **통과** |
| `segformer_b0` | 0.106825 | 0.833677 | 0.981322 | 0.0 | 미통과 |
| 참고: B1 (ADR-007) | 0.112888 | 0.853957 | 0.982348 | 0.0 | 미통과 |

- 4종 중 `unetpp_mnv3s`만 게이트 B 기준을 통과했다. 나머지 3종은 B1과 마찬가지로 무작위 초기화 200스텝 조건에서 손실·Dice 문턱을 넘지 못했다.
- 실제 60에폭 학습은 ImageNet 사전학습 가중치에서 시작하며, `summarize_backbone_runs.py`의 후보 자격 판정은 게이트 B가 아니라 devval 건강 과검 상한과 게이트 D 통과 여부를 기준으로 적용한다.

### 4-2. devval 집계 및 후보 선정 (8회, `backbone_summary.json`·`.md`)

백본별 2시드 집계(표준편차는 표본 표준편차):

| 백본 | 회수 | devval 실사진 Dice (2시드 평균 ± std) | 실사진 MAE pp | 전체 devval Dice | 건강 과검 최대 | CPU P95 최대 (ms) | ONNX 크기 (MiB) | 후보 자격 (`eligible`) | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fpn_effb0` | 2 (Kaggle) | 0.5357 ± 0.0224 | 7.6626 ± 2.1945 | 0.8619 ± 0.0068 | 0.0 | 75.1 | 20.41 | **아니오** | 시드28 게이트 D 불통과 |
| `segformer_b0` | 2 (Kaggle) | **0.5220 ± 0.0091** | 7.5004 ± 0.4472 | 0.8614 ± 0.0024 | 0.0 | 95.1 | 14.30 | **예 (후보 선정)** | 적격 1위, 시드 분산 최소 |
| `unetpp_mnv3s` | 2 (Kaggle) | 0.5038 ± 0.0130 | 7.2811 ± 0.7841 | 0.8464 ± 0.0010 | 0.0 | 105.7 | 14.26 | 예 | — |
| `unet_mnv3l` | 2 (Colab 1 + Kaggle 1) | 0.4818 ± 0.0364 (Kaggle 단독 0.5076) | 9.3113 ± 1.7975 | 0.8864 ± 0.0020 | 0.0196 | 75.8 | **25.50** | 예 | **Cloudflare 25 MiB 한도 초과** |
| 참고: B1 (ADR-007) | 1 (Kaggle) | 0.5281 | 7.71 | 0.8356 | 0.0196 | 30.5 | 13.78 | — | 에폭 14 (시드 20261127) |
| 참고: 2단계 대조 C (ADR-011) | 2 (Colab) | 0.5179 (`0.5252`, `0.5106`) | — | 0.8337 | — | — | 13.78 | — | B1 구조, 60에폭 |

실행별 상세(8회):

| 실행 이름 | 환경 | 시드 | 선택 에폭 | 실사진 Dice (n=5) | 실사진 MAE pp | 전체 devval Dice | 건강 과검 (n=51) | 게이트 D max_abs_diff | argmax 일치율 | 게이트 D | CPU P50 / P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bb_fpn_effb0_s20261127` | Kaggle | 20261127 | 10 | 0.519879 | 6.110812 | 0.857168 | 0.0 (0/51) | 4.816e-05 | 1.0 | 통과 | 69.11 / 74.22 |
| `bb_fpn_effb0_s20261128` | Kaggle | 20261128 | 32 | 0.551539 | 9.214303 | 0.866725 | 0.0 (0/51) | **6.485e-05** | **0.99999924** | **불통과** | 69.84 / 75.13 |
| `bb_segformer_b0_s20261127` | Kaggle | 20261127 | 23 | 0.528438 | 7.816591 | 0.859749 | 0.0 (0/51) | 4.780e-05 | 1.0 | 통과 | 69.41 / 88.72 |
| `bb_segformer_b0_s20261128` | Kaggle | 20261128 | 26 | 0.515559 | 7.184199 | 0.863086 | 0.0 (0/51) | 4.339e-05 | 1.0 | 통과 | 72.00 / 95.08 |
| `bb_unetpp_mnv3s_s20261127` | Kaggle | 20261127 | 13 | 0.512969 | 7.835501 | 0.847155 | 0.0 (0/51) | 3.028e-05 | 1.0 | 통과 | 62.65 / 105.73 |
| `bb_unetpp_mnv3s_s20261128` | Kaggle | 20261128 | 12 | 0.494637 | 6.726662 | 0.845728 | 0.0 (0/51) | 3.791e-05 | 1.0 | 통과 | 57.90 / 63.15 |
| `bb_unet_mnv3l_s20261127` | Colab | 20261127 | 35 | 0.456065 | 10.582308 | 0.887857 | 0.0 (0/51) | 4.083e-05 | 1.0 | 통과 | 65.23 / 75.83 |
| `bb_unet_mnv3l_s20261128` | Kaggle | 20261128 | 15 | 0.507598 | 8.040212 | 0.884996 | 0.019608 (1/51) | 2.384e-05 | 1.0 | 통과 | 43.26 / 54.56 |

후보 선정 경위:
- **게이트 D 불통과 (`fpn_effb0` 시드 20261128)**: 게이트 D(`gate_d_parity`)는 devval·ds16 20장(`20 × 256 × 256 = 1,310,720`픽셀)에서 PyTorch↔ONNX Runtime CPU 로짓의 `max_abs_diff ≤ 1e-4`와 `argmax_match_rate == 1.0`을 모두 만족해야 통과한다. `bb_fpn_effb0_s20261128`은 `max_abs_diff = 6.485e-5`로 수치 한도 안에 들었으나 `argmax_match_rate = 0.99999924`(총 1,310,720픽셀 중 1픽셀 불일치)로 `passed: false`가 났다.
- **사전 등록 규칙 적용**: `fpn_effb0`은 2시드 평균 `real_dice`가 `0.5357`로 가장 높았지만 시드 20261128의 게이트 D 불통과로 `eligible: false` 제외됐다. 적격 3종 중 **`segformer_b0`**이 2시드 평균 `0.5220 ± 0.0091`(최고 평균, 최소 시드 분산, 건강 과검 `0.0`)로 1위가 되어 최종 대조 후보로 뽑혔다.
- **배치 제약 참고**: `unet_mnv3l`은 Kaggle 단독 시드(`0.5076`) 기준으로도 `segformer_b0`보다 낮고, ONNX 파일 크기가 `26,742,451 bytes`(`25.50 MiB`)로 Cloudflare Workers 정적 자산 단일 파일 25 MiB 한도(ADR-009)를 초과해 그대로 웹 배포할 수 없다.
- **참고(devval 천장)**: 네 백본 모두 합성 위주 전체 devval Dice는 `0.846~0.888`까지 오르지만 실사진 devval 5장 평균은 `0.482~0.536`으로 B1(`0.5281`)·2단계 대조 C(`0.5179`) 범위 안에 갇혔다.

### 4-3. 게이트 C 최종 대조: `segformer_b0` 시드27 대 B1 (DS-17 val 20장 + 건강 잎 100장)

`segformer_b0` 두 시드 중 devval 실사진 Dice가 더 높은 `bb_segformer_b0_s20261127`(`0.528438`, 에폭 23)을 로컬 CPU에서 B1(`f3780374…dc60`, 에폭 14)과 `eval_unet_gates.py gate-c --baseline-model`로 1회 대조했다(`gate_c_bb_segformer_b0_s20261127.json`, `compare_segformer_b0_vs_b1.md`).

| 모델 / 기준선 | 병반 Dice (95% CI) | B1 대비 짝비교 차 (95% CI) | 비율 MAE pp (95% CI) | Lin's CCC | 잎 Dice | 건강 과검 (n=100, 95% CI) | KPI 판정 (Dice ≥ 0.60 / MAE ≤ 5.0 pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `segformer_b0` (s27, 에폭 23) | **0.4824** [0.3805, 0.5827] | **−0.0003** [−0.0631, +0.0624] | **6.8542** [4.1614, 9.9790] | 0.8512 | 0.9626 | **3/100 (3.0%)** [0.0103, 0.0845] | Dice `FAIL_CERTAIN` / MAE `FAIL_BORDERLINE` |
| B1 (ADR-007, 에폭 14) | **0.4826** [0.3861, 0.5772] | 기준선 | **6.1133** [2.9502, 10.3401] | 0.7945 | 0.9620 | **0/100 (0.0%)** [0.0, 0.0370] | Dice `FAIL_CERTAIN` / MAE `FAIL_BORDERLINE` |
| `python_rule` (`tomato_v1`) | 0.4491 [0.3330, 0.5689] | — | **5.3926** [3.2304, 7.9774] | **0.8897** | — | — | Dice `FAIL_CERTAIN` / MAE `FAIL_BORDERLINE` |
| `a_star_otsu` | 0.3688 [0.2484, 0.4895] | — | 16.9117 [11.9519, 22.3192] | 0.2998 | — | — | 미달 |

- **B1 대비 짝비교**: 20쌍 기준 병반 Dice 차 `−0.0003`, 95% CI `[−0.0631, +0.0624]`로 0을 정중앙에 포함한다(`compare_segformer_b0_vs_b1.md` 판정: `no clear difference`). 사전 채택 조건(CI 하한 `> 0`, 또는 평균 차 `≥ +0.02` 및 MAE 비악화)을 모두 충족하지 못했다.
- **규칙 엔진 대비**: `segformer_b0 − python_rule` 병반 Dice 차 `+0.0332`, 95% CI `[−0.0459, +0.1153]`로 0을 포함하며 B1(`+0.0335`, `[−0.0478, +0.1097]`)과 사실상 같다.
- **건강 잎 과검률**: `3/100`(`3.0%`, `PASS_BORDERLINE`)으로 게이트 C 상한 `5%` 안에 들어 경고 플래그(`diagnostic_flags`)는 0건이었지만, B1의 `0/100`(`0%`, `PASS_CERTAIN`) 대비 분명히 늘었다. 분석 실패는 0건.
- **병해별 성향 변화** (`gate_c_bb_segformer_b0_s20261127.json` 대 ADR-007 `gate_c_report.json`):

| 병해 (장수) | B1 Dice | `segformer_b0` Dice | B1 MAE pp | `segformer_b0` MAE pp | 메모 |
| --- | --- | --- | --- | --- | --- |
| Bacterial spot (4) | 0.568 | **0.633** | 8.07 | **4.81** | 4장 모두 개선 |
| Early blight (4) | 0.303 | **0.448** | 16.13 | **7.90** | 대면적 누락(05·08) 완화 |
| Late blight (4) | **0.707** | 0.679 | **4.87** | 8.78 | `12_Late_blight` 과대 예측(35.81% 대 GT 10.96%) |
| Septoria leaf spot (4) | **0.545** | 0.440 | **1.18** | 10.90 | `13`·`15` 과대 예측(31.14% 대 14.46%, 21.30% 대 3.26%) |
| Target Spot (4) | **0.290** | 0.212 | **0.32** | 1.89 | 작은 반점 과대·오탐 증가(`19` Dice 0.024) |

- 케이스별로는 20장 중 B1보다 Dice가 오른 사례 11장, 내린 사례 9장이다. B1이 과소 예측(15/20장이 GT 미만) 경향이었던 반면, `segformer_b0` 시드27은 과대 예측(15/20장이 GT 초과)으로 치우치면서 Early blight 대형 병반 누락은 줄었지만 Septoria·Late blight·Target Spot의 면적 오차와 건강 잎 과검(3%)이 커졌다.
- 시드27에서 이미 Dice 동등 + MAE·과검·속도 모두 B1 대비 열위가 확인됐으므로, `segformer_b0` 시드28(`devval real_dice 0.5156`, 시드27보다 낮음)에 대해서는 DS-17 val 반복 소비를 막기 위해 추가 게이트 C를 실행하지 않고 실험을 종료했다.

### 4-4. 모델 크기·추론 속도 비교 (FP32 CPU 및 웹 배포 제약)

| 백본 | 구조 + 인코더 | 파라미터 (M) | GMACs@256 | ONNX 크기 (bytes / MiB) | Kaggle·Colab CPU P50 (ms) | Kaggle·Colab CPU P95 (ms) | 사전 웹 WASM 4스레드 P95 추정 (ms) | Cloudflare 25 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **B1 (유지)** | `unet` + `tu-tf_mobilenetv3_small_100` | 3.59 | 2.57 | 14,446,537 (**13.78**) | **29.27** (`29.3`) | **30.53** (`30.5`) | **72** (Cloudflare 실측 48.7~72.0) | 적합 |
| `segformer_b0` (s27 / s28) | `segformer` + `mit_b0` | 3.72 | 1.75 | 14,995,007 (**14.30**) | **69.41** (`69.4`) / 72.00 | **88.72** (`88.7`) / 95.08 | 107 | 적합 |
| `unetpp_mnv3s` (s27 / s28) | `unetplusplus` + `tu-tf_mobilenetv3_small_100` | 3.71 | 3.45 | 14,953,990 (14.26) | 62.65 / 57.90 | 105.73 / 63.15 | 103 | 적합 |
| `fpn_effb0` (s27 / s28) | `fpn` + `tu-efficientnet_b0` | 5.35 | 2.47 | 21,405,793 (20.41) | 69.11 / 69.84 | 74.22 / 75.13 | 87 | 적합 |
| `unet_mnv3l` (s27 / s28) | `unet` + `tu-mobilenetv3_large_100` | 6.69 | 3.08 | 26,742,451 (**25.50**) | 65.23 (Colab) / 43.26 | 75.83 / 54.56 | 88 | **초과** |

- 크기 단위는 `MODEL_MANIFEST.json`의 `size_bytes / (1024^2)`(MiB) 기준이다. 파라미터·GMACs·웹 WASM 추정은 `docs/evidence/phase4/2026-12-05_backbone_cost/` 기준, CPU P50/P95는 각 실행의 `MODEL_MANIFEST.json`(`bench_fp32`, 50회 반복) 기준이다.
- `segformer_b0`는 용량(`14.30 MB`)이 B1(`13.78 MB`)과 비슷하고 GMACs는 더 낮지만, 실제 ONNX Runtime CPU 추론에서는 P50 `69.4 ms` 대 `29.3 ms`(약 2.37배), P95 `88.7 ms` 대 `30.5 ms`(약 2.91배)로 뚜렷하게 느리다. 정확도 이득이 없는 상태에서 이 지연 비용을 감수할 이유가 없다.

## 5. 판단 및 결정

1. **백본 교체 불채택, B1 유지**: 백본 4종 모두 교체 근거를 보이지 못했다.
   - 사전 규칙 승자 `segformer_b0` 시드27은 DS-17 val 20장에서 B1과 Dice 차이 없음(`−0.0003`, CI `[−0.0631, +0.0624]`)에 MAE 악화(`6.8542` 대 `6.11` pp), 건강 과검 증가(`3%` 대 `0%`), CPU 지연 2배 이상 증가(P50 `69.4` 대 `29.3 ms`)로 모든 운영 지표에서 열위다.
   - `fpn_effb0`은 시드28 게이트 D 불통과(`argmax_match_rate 0.99999924`)로 부적격이며 용량 `20.41 MB`·CPU P50 약 `69 ms`로 무겁다.
   - `unetpp_mnv3s`는 devval 실사진 평균(`0.5038`)이 B1(`0.5281`)·`segformer_b0`(`0.5220`)보다 낮다.
   - `unet_mnv3l`은 2시드 평균(`0.4818`)이 최저이고, `25.50 MiB`로 Cloudflare 정적 자산 25 MiB 한도를 넘는다.
   - `segformer_b1`(52.2 MB)은 사전 계획 조건("b0가 이기면 그때만") 미충족 및 한도 초과로 실행하지 않는다.
2. **병목 확정 및 방향 전환 — 데이터 보강(실사진 30장 추가 등)**: ADR-008(해상도 384·512 불채택), ADR-011(실사진 반복 R·Focal Tversky L 불채택), 본 ADR-012(백본 4종 불채택)까지 같은 실사진 15장 학습 꾸러미에서 모델·손실·해상도 축을 모두 바꿨으나 DS-17 val Dice가 `0.48` 안팎을 넘지 못했다. 현재 병목은 아키텍처가 아니라 **실사진 학습 데이터 부족(15장)과 합성-실사진 도메인 격차**다.
3. **다음 단계**:
   - 기본 U-Net 구조는 **B1(`unet` + `tu-tf_mobilenetv3_small_100`)**으로 고정한다. 제품 기본 엔진은 U-Net이 KPI를 넘기 전까지 `python_rule`(`tomato_v1`)을 유지한다(ADR-007 동일).
   - 실사진 수동 라벨을 +30장 추가(`ds16 train` 15 → 45장, `ds16 devval` 5장 고정)해 데이터 꾸러미를 재생성하고, B1 실사진 오류 유형(잎 가장자리 회갈색 괴사 탈락, 어두운 수침상 대형 병반 누락, 16 px 미만 미세 반점 누락)을 겨냥한 레시피(`r0_ctrl`, `r1_edge_small`, `r2_color_strong`, `r3_size384`)를 비교한다(`tools/phase4/kaggle/README_ERROR_EXP.md`).
   - 웹 배포용 지연·용량 최적화는 B1 구조의 INT8 양자화(`qdq_real_train_u8s8` 등) 검증으로 별도 병행한다.

## 6. 미확인 및 한계

- `segformer_b0` 시드28과 탈락 백본(`fpn_effb0`, `unetpp_mnv3s`, `unet_mnv3l`)의 DS-17 val 20장 성능. 사전 등록 규칙에 따라 후보 1종(대표 시드 1회) 외에는 val을 열지 않았다.
- `bb_unet_mnv3l_s20261127`만 Colab(`torch 2.14.1+cu130`, `timm 1.0.31`)에서 실행됐고 나머지 7회는 Kaggle(`torch 2.11.0+cu130`, `timm 1.0.30`)에서 실행됐다. 다만 `unet_mnv3l`의 Kaggle 단독 시드(`0.5076`)도 `segformer_b0`(`0.5220`)보다 낮고 `25.50 MiB` 한도를 넘어 결론이 바뀌지 않는다.
- `bb_fpn_effb0_s20261128`의 게이트 D 1픽셀 argmax 불일치(`0.99999924`, `max_abs_diff 6.485e-5`)가 로짓 근접 타이(tie)에 의한 부동소수점 반올림 차이인지 여부는 별도 추적하지 않았다.
- `segformer_b0`의 실제 Cloudflare 배포 주소 웹 WASM 재측정은 불채택으로 수행하지 않았다.
- E-20(test) 봉인 데이터는 이번 실험 전체에서 열지 않았다.

## 7. 재현 명령 및 산출물 SHA-256

### 7-1. 재현 명령

1. 학습·내보내기·게이트 B (Kaggle `berber44/leaftrace-backbone-kaggle-2gpu` v2 / Colab, `train_unet_kaggle.py` SHA-256 `0a966752…c73f`, 데이터 `manifest.csv` SHA-256 `216edefe…7b6d13`):

```powershell
# 백본별 게이트 B (bb ∈ {unet_mnv3l, fpn_effb0, unetpp_mnv3s, segformer_b0})
python train_unet_kaggle.py --mode gate_b --backbone <bb> --data-root <DATA_ROOT> --out-dir <OUT_ROOT>/bb_<bb>_gateb

# 백본 × 시드별 학습 및 ONNX 내보내기 (seed ∈ {20261127, 20261128})
python train_unet_kaggle.py --mode train --backbone <bb> --seed <seed> --data-root <DATA_ROOT> --out-dir <OUT_ROOT>/bb_<bb>_s<seed> --epochs 60 --patience 1000 --select-metric real_dice --batch-size 16 --lr 3e-4 --num-workers 2
python train_unet_kaggle.py --mode export --backbone <bb> --seed <seed> --data-root <DATA_ROOT> --out-dir <OUT_ROOT>/bb_<bb>_s<seed>
```

2. devval 8회 집계 및 사전 규칙 후보 선정 (로컬):

```powershell
uv run python tools/phase4/summarize_backbone_runs.py summarize `
  --runs-dir 'D:\LeafTrace_work\backbone_runs' `
  --b1-model 'D:\LeafTrace_work\phase4\kaggle_out_b1\phase4\leaftrace_unet.onnx' `
  --gate-c-out-dir 'D:\LeafTrace_work\backbone_eval\gate_c' `
  --out-json 'D:\LeafTrace_work\backbone_eval\backbone_summary.json' `
  --out-md 'D:\LeafTrace_work\backbone_eval\backbone_summary.md'
```

3. 선정 후보(`segformer_b0` 시드27) 대 B1 게이트 C 1회 평가 및 비교표 생성 (로컬, **DS-17 val 재실행 금지 — 저장된 산출물로 검증**):

```powershell
uv run python tools/phase4/eval_unet_gates.py gate-c `
  --model 'D:\LeafTrace_work\backbone_runs\bb_segformer_b0_s20261127\leaftrace_unet.onnx' `
  --baseline-model 'D:\LeafTrace_work\phase4\kaggle_out_b1\phase4\leaftrace_unet.onnx' `
  --out-json 'D:\LeafTrace_work\backbone_eval\gate_c\gate_c_bb_segformer_b0_s20261127.json'

uv run python tools/phase4/summarize_backbone_runs.py compare `
  --gate-c 'D:\LeafTrace_work\backbone_eval\gate_c\gate_c_bb_segformer_b0_s20261127.json' `
  --out-md 'D:\LeafTrace_work\backbone_eval\compare_segformer_b0_vs_b1.md'
```

### 7-2. 산출물 SHA-256

공통 입력·스크립트·집계·게이트 C 산출물:

| 파일 | SHA-256 |
| --- | --- |
| 학습 데이터 `manifest.csv` (B1 DS-18 꾸러미) | `216edefea97f47dccc744d3d5acbdc4c7dfbed4cf99b2b24e098302df67b6d13` |
| 실행 학습 스크립트 `train_unet_kaggle.py` (커밋 `26ea9a0` / `365717d`) | `0a96675284b1899513e7ed36f77a0bdcfb640c99b105b6435ac23fb5587bc73f` |
| `D:/LeafTrace_work/kaggle_bb/LeafTrace_colab_out/SHA256SUMS.txt` (65/65 일치) | `72ac2446ec448910b7a783c72ea9c84983c27dbaa0c95599168cfa166cf5bd5a` |
| `D:/LeafTrace_work/kaggle_bb/LeafTrace_colab_out/kaggle_summary.csv` | `23be9f9b8e5cd3131672e664a0e2fb6d330149bec93b67a75932ef067ba85293` |
| `D:/LeafTrace_work/backbone_eval/backbone_summary.json` | `0c31827ef1ca3b13bca5e5ed4c8a8e1e8e37cf45ce6cfefa67a1d65496f29873` |
| `D:/LeafTrace_work/backbone_eval/backbone_summary.md` | `61e7f2c5db73cf4c75636df676eb8bcf80247c48b6520f5614ebdd5198ec5414` |
| `D:/LeafTrace_work/backbone_eval/compare_segformer_b0_vs_b1.md` | `541aa8682f440b364f1a472ac3873076845a3c193739357f9cc2cd4ba79a9c12` |
| `D:/LeafTrace_work/backbone_eval/gate_c/gate_c_bb_segformer_b0_s20261127.json` | `b34734d8ffcd7d4457c228e84b4b14740741883fa73ed4f8aeffdc35d7c4c222` |
| `D:/LeafTrace_work/backbone_eval/gate_c/gate_c_bb_segformer_b0_s20261127.md` | `673742d67a51b6c0583ea10d68858693a88a1712e972bfdf25bd43982067d5c0` |
| `D:/LeafTrace_work/backbone_eval/gate_c/gate_c_run.log` | `509acefedbf967c50c1bc9672c5139815d2aa81782d8948bf60fa93c78cfe3f7` |

기준선·후보 ONNX 모델 및 핵심 매니페스트·게이트 보고서:

| 파일 | SHA-256 |
| --- | --- |
| `D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/leaftrace_unet.onnx` (B1 기준선) | `f3780374c8586f99c0211461b75c22d9bc2ad92b463e4ac4658309f66a67dc60` |
| `bb_segformer_b0_s20261127/leaftrace_unet.onnx` (게이트 C 대조 후보) | `3ed9940d3130f56a7d5bb1bfbcd3afeb8f6cf1f106a30961679858708a6c4873` |
| `bb_segformer_b0_s20261127/MODEL_MANIFEST.json` | `a98927ab40be4f9b4569ea72b6a6a905cae91f27d70b95d272752bc4b8427743` |
| `bb_segformer_b0_s20261127/train_report.json` | `2849f4867747b26327d4cd36020332466d7555cf7479ba0321a6d91ed10fc644` |
| `bb_segformer_b0_s20261127/gate_d_report.json` | `fd3836aeab1de17ec0ae39d206a9cea4cb6e581282e000520ad17ab56e6a3bb6` |
| `bb_segformer_b0_s20261128/leaftrace_unet.onnx` | `192345e87dce41be4d7a65f0244c96cc10d478e79fc51846a6366ce4c01fc4a2` |
| `bb_segformer_b0_s20261128/MODEL_MANIFEST.json` | `651408fb7808be9c9aa6d5a8c04cd9ab3d7c2d4bb385aaae492edac9db141deb` |
| `bb_fpn_effb0_s20261127/leaftrace_unet.onnx` | `959d38596522c6382b76b6f2f133f42979846bfd13ee83e62955d11e0a37a741` |
| `bb_fpn_effb0_s20261128/leaftrace_unet.onnx` | `403bd384abef34c899d7458beac18f4412d9221b2974fc777d798a01f2518baa` |
| `bb_fpn_effb0_s20261128/gate_d_report.json` (게이트 D 불통과 근거) | `d84391f8b2079861076cd2a9af5606c48813b8d0c4ee9724f12a12760ffecbf8` |
| `bb_unetpp_mnv3s_s20261127/leaftrace_unet.onnx` | `130fd75a318492a831abf4dca09e55000baaab344af576c0eaa30bb2397abfc5` |
| `bb_unetpp_mnv3s_s20261128/leaftrace_unet.onnx` | `7daa5d05ec88cab6004092073533c9336fa8f709f909be5d8dc4a4f59e985a98` |
| `bb_unet_mnv3l_s20261127/leaftrace_unet.onnx` (Colab 완료분) | `a46e9e5ce28cbfc76a682057a710ecb625b68b89fff03e3271b49bf62724db0c` |
| `bb_unet_mnv3l_s20261127/MODEL_MANIFEST.json` (Colab 완료분) | `cad2aafa9a77d9a3ea581403d035a5dde7097042c8bd132396f63cb0a0705a1a` |
| `bb_unet_mnv3l_s20261127/train_report.json` (Colab 완료분) | `93cb814c26e2b9eaa2b56ee7ec13656193253d03f07a23ff3c84560cc25410c8` |
| `bb_unet_mnv3l_s20261128/leaftrace_unet.onnx` | `6bcbdf7e04f372ce5d8c9d0ca23e6a1f791b33e0f080fd90ac892ea75279568c` |
| `bb_unet_mnv3l_gateb/gate_b_report.json` | `ca5e80d5214d1024040d1aea5ddc3ef09dbac6e3ffb5800a24df3a56d1a15370` |
| `bb_fpn_effb0_gateb/gate_b_report.json` | `66ecff58b39d4981736a4d516007fe34c0fd2dccaf652de81f00e3458aacc96d` |
| `bb_unetpp_mnv3s_gateb/gate_b_report.json` | `32b7183f5d8a1805d0dac11dbae6444a7e34f68e69dde6c743965efa51f93552` |
| `bb_segformer_b0_gateb/gate_b_report.json` | `754e66777a99ffb2024540091a9663994521e4fc6c486b66ffdd90a3067fcdd8` |
