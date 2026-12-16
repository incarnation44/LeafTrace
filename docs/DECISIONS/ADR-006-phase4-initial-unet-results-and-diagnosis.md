# ADR-006: Phase 4 초기 U-Net 학습 결과·실사진 검증·문제 기록과 정확도 개선 후보

- 날짜: 2026-12-04
- 상태: 결과 기록 완료. §7의 다음 단계는 사용자 결정 대기.
- 근거 폴더: `docs/evidence/phase4/2026-12-04_unet_v1/` (보고서 원본 복사본, 체크섬 포함)
- 모델 파일(git 밖, `*.onnx`·`*.pt`는 `.gitignore` 대상): `<WORK_DIR>/phase4/kaggle_out/phase4/`. Kaggle 노트북 `<KAGGLE_OWNER>/leaftrace` Version #1 Output에도 영구 보관.
- 관련 코드: `tools/phase4/train_unet_kaggle.py`, `tools/phase4/eval_unet_gates.py`, `tools/phase4/build_ds18_package.py`, `src/leaftrace/unet/ort_runner.py`

## 1. 한 줄 결론

초기 U-Net은 학습·ONNX 내보내기·PyTorch↔ONNX 일치 검사까지 모두 성공했다. 하지만 실제 사진에서는 병반 면적의 약 3분의 2를 놓쳐서, 기존 규칙 엔진(`python_rule`, `tomato_v1`)보다 점추정이 낮다. 차이의 95% 신뢰구간은 0을 포함하므로 "확실히 더 나쁘다"고까지는 말할 수 없다.

## 2. 실행 기록

| 항목 | 값 |
| --- | --- |
| 실행 환경 | Kaggle Notebook, GPU T4 x2, Internet on, Persistence `Files only`, 환경 고정(2026-11-19) |
| 실행 방식 | `Save Version → Save & Run All` (Version #1, 약 1,450초, 상태 `Successful`) |
| 코드 | `git clone --depth 1` 시점의 `main` = `b2038a4`. 학습 스크립트의 마지막 변경은 `7ff93a1` |
| 데이터 | Kaggle Private Dataset `<KAGGLE_OWNER>/leaftrace-train` = `leaftrace-train.zip` (SHA-256 `b252c54d…316dc9`, ADR-005) |
| 명령 | `python LeafTrace/tools/phase4/train_unet_kaggle.py --data-root "$DATA_ROOT" --out-dir /kaggle/working/phase4 --mode all --quantize-int8` |
| 시드 | `20261127` |
| 내려받기 | `kaggle kernels output <KAGGLE_OWNER>/leaftrace -p <WORK_DIR>/phase4/kaggle_out` (Kaggle CLI 2.2.5) |
| 로컬 평가 | `python tools/phase4/eval_unet_gates.py gate-c --model <fp32.onnx>` 및 `bench-quant --fp32 … --int8 …` (테스트 PC, CPU) |

재현성: 같은 날 12:30경 대화형 세션에서 먼저 한 번 돌렸고(유휴 종료로 산출물은 사라짐), Version #1에서 다시 돌렸다. 두 실행의 FP32 ONNX SHA-256이 `781c82263ffcbb72314a3d74bd9728eb529903e6414dfff5da757c2c339110ac`로 같았다. 본 학습은 비트 단위로 재현된다. 게이트 B만 실행할 때마다 값이 달라진다(§4 P1).

## 3. 결과

### 3-1. Kaggle 단계별 결과 (`kaggle/`)

| 단계 | 결과 | 기준 | 판정 |
| --- | --- | --- | --- |
| smoke | ONNX 왕복 `max_abs_diff 0.0`, 마스크 동일 | — | 통과 |
| gate_b (무작위 초기값 120스텝 과적합) | 병반 Dice `0.7483`, loss `0.1520` | Dice ≥ `0.85`, loss ≤ `0.1` | **미통과** |
| train | 최고 devval 병반 Dice `0.7514` (44에폭), 54에폭에서 조기종료(`patience=10`) | — | — |
| gate_d (PyTorch↔ONNX, 20장) | `max_abs_diff 6.819e-05`, argmax 일치율 `1.0` | ≤ `1e-4` | 통과 |
| FP32 벤치 (Kaggle CPU) | `13.78 MB`, P50 `30.7 ms` | — | — |
| INT8 벤치 (Kaggle CPU) | `3.73 MB`, P50 `284.6 ms` (FP32의 0.108배 속도) | — | 미채택 권고 |

### 3-2. 로컬 결과 (`local/`)

| 항목 | 결과 |
| --- | --- |
| 다운로드 무결성 | FP32·INT8 ONNX SHA-256이 `MODEL_MANIFEST.json`과 일치 (`SHA256SUMS_models_not_in_git.txt`) |
| CPU 속도 (테스트 PC) | FP32 P50 `15.99 ms`, INT8 P50 `273.91 ms` (INT8이 약 17배 느림) |
| 게이트 C, DS-17 val 20장 + 건강 잎 100장 | 아래 표 |

| 방법 | 병반 Dice (95% CI) | 비율 MAE (pp) | CCC |
| --- | --- | --- | --- |
| 초기 U-Net | 0.3778 [0.279, 0.485] | 9.88 | 0.488 |
| python_rule (`tomato_v1`) | **0.4491** [0.333, 0.569] | **5.39** | **0.890** |
| a_star_otsu | 0.3664 [0.245, 0.488] | 17.53 | 0.278 |
| always_zero / fixed_mean | 0.0 | 15.67 / 13.76 | 0.0 |

- U-Net − 규칙 Dice 차이: `−0.0713`, 95% CI `[−0.203, +0.064]` (paired cluster bootstrap 2,000회). 0을 포함한다.
- 건강 잎 과검률: `0/100`, 95% CI 상한 `0.037`. 기준 `0.05`를 통과했다.
- U-Net 잎 Dice: `0.9647`. 잎 찾기는 잘하고, 문제는 병반 쪽이다.
- 게이트 C 판정은 `passed: true`(기준: Dice > 0, 과검 ≤ 5%)이고, 경고 플래그 `NOT_BETTER_THAN_PYTHON_RULE`가 붙었다.

## 4. 발견한 문제

| # | 문제 | 근거 | 원인 | 조치·상태 |
| --- | --- | --- | --- | --- |
| P1 | 게이트 B가 2회 연속 미통과했고, 값이 실행마다 다르다 | 1차 Dice `0.7548`·loss `0.1480`, Version #1 `0.7483`·`0.1520` (`gate_b_report.json`) | 무작위 초기값에서 120스텝은 기준(0.85/0.1)에 짧은 것으로 보인다. 시드가 고정되지 않은 부분이 있다(본 학습은 재현됨) | **미조치**. 스텝 수, 기준값, 시드 고정을 재검토해야 한다 |
| P2 | `train_report.json`의 `epochs_run`이 실제 에폭과 다르다 | 54에폭에서 멈췄는데 `epochs_run: 60`으로 기록됨 | `train_unet_kaggle.py:954`가 실제 에폭 대신 `args.epochs`를 기록한다 | **미수정** |
| P3 | `bench-quant`를 `--image` 없이 실행하면 바로 오류가 난다 | `ValueError: all input arrays must have the same shape` | `np.ogrid` 결과(1×256, 256×1)를 `np.stack`에 넣었다 | **수정함**: `np.mgrid`로 변경하고 회귀 테스트 `test_bench_quant_runs_without_image`를 추가했다(이 커밋) |
| P4 | INT8이 FP32보다 9~17배 느리다 | Kaggle 284.6 vs 30.7 ms, 테스트 PC 273.9 vs 16.0 ms | 추정: `quantize_dynamic`(동적 양자화)이 CNN 합성곱에 맞지 않는다. 내보내기 로그에 `Slice_output` 텐서 양자화 실패 경고가 5건 있다. 원인은 미확인 | FP32 사용을 권고한다. INT8이 필요하면 정적(QDQ) 양자화를 따로 실험해야 한다 |
| P5 | Kaggle 1차 산출물이 사라졌다 | 대화형 세션이 40분 유휴로 종료됐고, `No persistence` 상태에서 `/kaggle/working`이 비었다 | 대화형 세션은 유휴 시 종료된다 | `Save & Run All` + `Files only`로 다시 돌려 해결했다. 앞으로 학습은 Version 실행으로 한다 |
| P6 | 실사진 병반 정확도가 낮다 | §3-2 게이트 C | §5 진단 | §6 개선 후보 |
| P7 | 체크포인트 선택 점수 0.75가 사실상 합성 사진 점수다 | devval `full=1` 258장 중 실사진은 DS-16 5장뿐이다. 그 5장만 따로 보면 Dice `0.391` | devval이 합성(DS-18 253장) 위주라서 선택 기준이 실사진 성능을 대표하지 못한다 | §6 A1 |
| P8 | Kaggle CLI 첫 설치 직후 실행이 안 됐다 | `ModuleNotFoundError: No module named 'six'` | kaggle 2.2.5 패키지 의존성 누락 | `uv tool install --force kaggle --with six`로 해결했다(테스트 PC) |

## 5. 진단: 왜 실사진에서 병반을 놓치나

근거: `local/diag_threshold_color.json`, 스크립트 `local/diag_unet_threshold.py` (읽기 전용 진단). val 행은 진단용으로만 쓰고, 문턱값을 val로 고르지 않는다.

### 5-1. 과소 분할

| 집합 | n | Dice (argmax) | 놓친 GT 병반 비율 | 예측이 GT보다 작은 사례 |
| --- | --- | --- | --- | --- |
| DS-16 devval (학습에 안 쓴 실사진) | 5 | 0.391 | 64.4% | 4/5 |
| DS-16 train (학습에 쓴 실사진) | 15 | 0.620 | 15.2% | 1/15 |
| DS-17 val | 20 | 0.378 | 67.4% | 18/20 |

- 학습에 안 쓴 실사진(0.391)과 val(0.378)이 거의 같다. 실사진 성능은 0.38~0.39 수준이다.
- 학습에 쓴 실사진은 0.62로 높다. 15장을 외운 효과로 보인다.
- 반대 방향의 오류도 1건 있다. 15_Septoria(devval)는 GT 1.7%를 24%로 크게 과대 예측했다.

### 5-2. 놓친 병반의 색

| 집합 | 놓친 픽셀 Lab 평균 | 맞힌 픽셀 Lab 평균 | 노란빛 비율(놓침 / 맞힘) |
| --- | --- | --- | --- |
| DS-16 devval | L 42.1, a −8.9, b 19.5 | L 44.2, a −2.5, b 21.7 | 0.254 / 0.249 |
| DS-17 val | L 41.0, a −5.3, b 17.8 | L 39.7, a −0.7, b 17.4 | 0.251 / 0.150 |

놓친 부분은 a*가 더 음수다. 즉 병반 가운데 더 초록·황록빛인 부분(병반 가장자리, 퇴색 부위)을 놓친다.

### 5-3. 합성 병반과 실제 병반의 차이

| | Lab 평균 | 어두운 픽셀(L<35) 비율 |
| --- | --- | --- |
| DS-18 합성 병반 (150장 표본) | L 35.9, a +2.8, b 20.3 | 0.534 |
| DS-16 실제 GT 병반 | L 39.8, a −2.7, b 18.7 | 0.409 |

- 합성 병반이 실제보다 더 어둡고 더 붉은 갈색이다.
- `build_ds18_package.py`는 병반 둘레에 황록색 테(halo, RGB R150–200·G190–222·B45–85)를 칠하지만, 그 테를 **건강 잎(클래스 1)으로 라벨링**한다(`halo &= leaf & ~lesion`).
- 가설: 모델이 "어두운 갈색만 병반이고, 황록색 테는 건강 잎"으로 배웠다. 반면 수동 GT는 더 밝고 초록빛 도는 병반 부위까지 병반으로 칠했다.
- 이 가설은 아직 증명되지 않았다. 검증하려면 합성 라벨 정책을 바꿔 재학습하고 비교해야 한다(§6 B1).

### 5-4. 문턱값만 낮추면?

`p_lesion ≥ t`(잎 안)로 병반을 판정하고 t를 낮춰 봤다.
- DS-16 devval: 0.391 → 0.422 (t=0.05)
- val(진단용): 0.378 → 0.448 (t=0.05)

조금 오르지만 근본 해결은 아니다.

## 6. 정확도 개선 후보 (검색·실측 근거 포함)

### A. 재학습 없이 (로컬)

1. **체크포인트 선택을 실사진 기준으로 바꾸기.** 현재 devval 점수는 합성 위주다(P7). 실사진 devval(DS-16 devval 5장 + 추가 라벨)만으로 선택하거나, 실사진에 가중치를 둔다.
2. **병반 문턱 조정.** argmax 대신 `p_lesion ≥ t`를 쓰고, t는 실사진 devval에서만 정한다. 진단상 +0.03~0.07 정도 기대된다.
3. **규칙 + U-Net 결합.** U-Net은 잎 찾기가 강하고(잎 Dice 0.965), 규칙은 병반 비율 추정이 강하다(CCC 0.89). U-Net 잎 마스크 + 규칙 병반, 또는 두 병반 마스크의 합집합·교집합을 실사진 devval에서 비교한다.

### B. 재학습 1회씩 (Kaggle T4)

1. **합성 라벨 정책 수정.** 황록색 테를 병반에 포함할지 수동 라벨 기준과 맞추고, 합성 병반 색(밝기·a*)을 실제 GT 분포(§5-3)에 맞춘다. 진단 결과와 가장 직접 연결되는 후보다.
2. **실사진 비중 늘리기.** DS-16 15장을 배치마다 넣는 과샘플링, 또는 합성으로 사전학습한 뒤 실사진으로 미세조정한다. 2025년 벤치마크에서는 "합성 사전학습 → 실사진 미세조정"이 단순 혼합보다 89개 설정 중 69개에서 나았다([arXiv 2506.24093](https://arxiv.org/pdf/2506.24093)). 실사진 5장만 더해도 일반화에 영향이 있다는 보고도 있다([arXiv 2509.19208](https://arxiv.org/pdf/2509.19208)).
3. **놓침을 더 벌주는 손실.** Focal Tversky(α=0.7, β=0.3, γ=4/3)는 FN(놓침)에 더 큰 벌점을 줘서 작은 병반의 재현율을 올린다([arXiv 1810.07842](https://arxiv.org/pdf/1810.07842)). 지금 문제(과소 분할)와 맞는다.
4. **입력 해상도 올리기(256 → 384/512).** Septoria·Target Spot처럼 작은 점 병반의 Dice가 낮다(0.0~0.32). 대신 추론 속도가 느려진다.

### C. 데이터 추가 (사람 작업 또는 라이선스 확인 필요)

1. **실사진 라벨 추가.** `split == "train"` 이미지에서 GIMP로 20~50장을 더 칠한다. 가장 확실한 방법이다. 일부는 실사진 devval로 떼어 A1·A2의 선택 기준으로 쓴다.
2. **공개 데이터 PlantSeg.** 11,458장, 115개 병해, 픽셀 마스크([arXiv 2409.04038](https://arxiv.org/abs/2409.04038), [GitHub](https://github.com/tqwei05/PlantSeg), [Zenodo](https://zenodo.org/records/17719108)). 라이선스는 Voxel51 카드 기준 CC BY-NC-ND 4.0이고 Zenodo 원문은 미확인이다. 토마토 장수도 미확인이다. 야외 사진이라 PlantVillage 실험실 사진과 분포가 다르다. 쓰려면 라이선스, 토마토 수, `val`·`test`와의 중복을 먼저 확인해야 한다.
3. **반지도 학습(Mean Teacher·의사 라벨).** 라벨 없는 PlantVillage train 이미지를 활용한다. 구현 난이도가 높고 의사 라벨 오류가 쌓일 위험이 있다([survey arXiv 2403.01909](https://arxiv.org/pdf/2403.01909)).
4. **SAM 계열.** 기본 SAM은 병반 점 분리에 약하다는 보고가 있다([EMSAM, PMC11949962](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11949962/)). 모델이 커서 Phase 5(Rust/WASM) 목표와도 맞지 않는다. 우선순위는 낮다.

### D. 측정 방식

- DS-17 val은 20장뿐이라 신뢰구간 폭이 ±0.1 정도로 넓다.
- 개선 후보를 val로 여러 번 비교하면 val에 과적합된다. 후보 선택은 실사진 devval로 하고, val은 최종 확인에만 쓴다.

## 7. 다음 단계 제안 (사용자 결정 필요)

1. 기본 엔진은 `python_rule`(`tomato_v1`)을 유지하고, 초기 U-Net은 GUI 비교용 실험 엔진으로 둔다. INT8은 쓰지 않는다.
2. 재학습 없이 A1~A3를 실사진 devval 기준으로 먼저 실험한다.
3. 재학습은 B1(라벨 정책)부터 한 번에 하나씩 바꿔 효과를 분리한다.
4. 실사진 라벨 추가(C1)는 사람 작업이 필요하므로 일정을 따로 잡는다.

## 8. 검증

- `ruff check src tools tests`: All checks passed
- `pytest -k "not test_real_manifest"`: 62 passed, 1 deselected (P3 회귀 테스트 포함)

## 9. 미확인

- PlantSeg의 Zenodo 원문 라이선스와 토마토 장수
- INT8이 느린 정확한 원인
- 수동 라벨링 지침에 "황록색 퇴색 부위를 병반에 포함"이 명시돼 있는지(저장소에서 지침 문서를 찾지 못함)
- GUI에서 규칙↔U-Net 나란히 비교 화면을 실제로 띄워 본 확인
- §5-3 가설(테 라벨 정책)의 인과관계. 재학습 비교 전까지는 가설이다

## 10. 근거 파일 (`docs/evidence/phase4/2026-12-04_unet_v1/`)

- `kaggle/`: `MODEL_MANIFEST.json`, `train_report.json`, `train_history.csv`, `gate_b_report.json`, `gate_d_report.json`, `int8_bench.json`, `smoke_report.json`, `pip_freeze.txt`, `kaggle_run.log`
- `local/`: `gate_c_report.json`·`.md`, `bench_quant.json`·`.md`, `diag_threshold_color.json`, `diag_unet_threshold.py`
- `SHA256SUMS_models_not_in_git.txt`: git에 넣지 않는 모델 5개(`leaftrace_unet.onnx`, `leaftrace_unet_int8.onnx`, `smoke_unet.onnx`, `best.pt`, `last.pt`)의 SHA-256
- `SHA256SUMS_evidence.txt`: 위 근거 파일의 SHA-256
- 공개 저장소이므로 로컬 보고서 2개의 `machine.hostname` 값은 `REDACTED`로 바꿔 넣었다. 나머지 내용은 원본 그대로다.
