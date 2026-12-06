# B1 오류 분석 겨냥 학습 실험 준비 가이드 (실사진 +30장 · Kaggle T4)

> 실제 학습은 새 라벨 30장 완료 및 사용자 승인 후에 실행한다.
> 선택은 `ds16 devval` 5장(`real_dice`)과 `devval` 건강 잎 51장으로만 하며, `DS-17 val` 20장은 최종 후보 1개 확정 시 로컬 `gate-c`로 1회만 확인한다. 봉인 데이터(`LeafTrace_sealed`, `test_manifest_pending_seal`, E-20)는 어디에도 쓰지 않는다.

## 1. 배경 (B1 실사진 오류 분석 요약)

`ds16 devval` 5장(Dice 0.5281, MAE 7.70 pp)과 건강 잎 51장(과검 1/51)을 분해한 결과, 주된 오류 유형 3가지가 확인됐다.

1. **잎 가장자리 회갈색 괴사 → 배경(class 0) 탈락**: `06_Early_blight` FN 80.2%, `04_Bacterial_spot` FN 45.8%가 잎 마스크 밖으로 잘렸다.
2. **어두운 수침상 대형 병반 통째 누락**: `09_Late_blight` FN 94.9%(오차 27.2 pp)가 `P(lesion) ≈ 0`으로 누락됐다.
3. **16px 미만 미세 반점 놓침**: `tiny(<16px)` 3/3(100%), `small(16~63px)` 18/35(51.4%) 미검출.

확률 문턱 조정(0.10~0.65)으로는 개선되지 않았으므로, 실사진 학습 라벨 +30장 추가와 함께 오류 유형별 레시피를 비교한다.

## 2. 새 라벨 30장 포함 데이터 꾸러미 재생성 절차

학원 PC에서 `LeafTrace_라벨링_2026-12-07/masks/`에 30장 PNG(8-bit 흑백, 값 `{0, 128, 255}`)가 모두 채워진 뒤 로컬에서 아래 명령을 실행한다.

```bash
uv run python tools/phase4/build_ds18_package.py \
  --ds16-dir C:/LeafTrace_work/phase1/gimp_labeling/02_ds16_train_20 \
  --extra-real-dir "G:/내 드라이브/LeafTrace_라벨링_2026-12-07" \
  --out-dir C:/LeafTrace_work/phase4_real45
```

- `--extra-real-dir`의 30장은 **전부 `split=train`에만** 들어간다. 기존 `ds16 devval` 5장(`ds16_04`, `ds16_06`, `ds16_09`, `ds16_15`, `ds16_19`)은 그대로 고정되어 이전 실험과 공정 비교된다.
- 중복 `sha256`·`relpath`, `devval`과 겹치는 `group_id`, `val`/`DS-17`/봉인 경로가 하나라도 있으면 빌드가 즉시 중단된다.
- 빌드 후 `C:/LeafTrace_work/phase4_real45/gate_a/gate_a_report.json`에서 아래 항목을 확인한다.
  - `gate_a_automated_pass == true`
  - `ds16.train == 45` (`base 15 + extra 30`), `ds16.devval == 5`
  - `leakage` 모든 항목 `0`, `train_vs_devval` 모든 항목 `0`
- `manifest.csv`와 `leaftrace-train.zip`의 SHA-256을 기록한 뒤 Kaggle 데이터셋(`berber44/leaftrace-train`)의 새 버전으로 올린다(무료, 결제 없음).

## 3. 비교 레시피 (`train_unet_kaggle.py` 인자)

공통 인자: `--mode train --backbone <승자 백본 또는 b1> --epochs 60 --patience 1000 --select-metric real_dice --batch-size 16 --lr 3e-4 --num-workers 2`, 시드 2개(`20261127`, `20261128`).

| 레시피 | 추가 인자 | 겨냥 오류 유형 | 채택 시 주의 |
| --- | --- | --- | --- |
| `r0_ctrl` | `--loss nd02 --aug-preset default --train-size 256` | 대조군(실사진 +30장 순수 데이터 효과 분리) | 기준선 |
| `r1_edge_small` | `--loss edge_small --aug-preset default --train-size 256` | 가장자리 괴사 배경 탈락 + 16px 미만 미세 반점 (5×5 잎 경계 + 9×9 소형 병반 CE 가중, Dice 균형 유지) | 건강 과검 ≤ 5% 확인 |
| `r2_color_strong` | `--loss nd02 --aug-preset color_strong --train-size 256` | 어두운 수침상 대형 병반 + 회색 배경/괴사 혼동 (밝기·대비·HSV·방향성 음영 증강 강화) | 과도한 변색으로 건강 과검 증가 여부 확인 |
| `r3_size384` | `--loss nd02 --aug-preset default --train-size 384` | 16px 미만 미세 반점 해상도 보존 | 채택 전 웹 WASM P95 ≤ 150ms 필수 실측 |

> ADR-011에서 불채택된 `--real-repeat` 반복과 `--loss focal_tversky`는 제외한다.
> 한 번에 변수 하나씩만 바꿔 효과를 분리한다. 두 레시피가 모두 `r0_ctrl`을 명확히 이기면 그때만 조합을 검토한다.

## 4. Kaggle 실행 노트북 (`error_targeted_experiments.ipynb`)

1. Kaggle에 `tools/phase4/kaggle/error_targeted_experiments.ipynb`를 올리고, 데이터셋(`berber44/leaftrace-train` 새 버전)을 연결한 뒤 Accelerator를 `GPU T4`로 설정한다.
2. 노트북 상단 설정 셀에서 `BACKBONE`(백본 비교 승자 또는 `b1`), `SCRIPT_COMMIT`, `EXPECTED_SHA256`, `EXPECTED_MANIFEST_PREFIX`를 맞춘다.
3. 사용자 승인 후 실행한다. 노트북은 `ds16 devval == 5`, `ds16 train >= 45`를 먼저 검증하고, 각 `(레시피, 시드)`에 대해 `gate_b → train → export`를 실행한다(끊겨도 재실행 시 완료 회차는 건너뛰고 `last.pt`에서 `--resume`).
4. 노트북 마지막 셀의 `devval` 시드 평균표(`real_dice`, `real_mae_pp`, `healthy_fp`)로 **후보 1개만** 고른다.

## 5. 최종 확인 (로컬 1회)

1. 고른 후보 1개(시드 2개)의 ONNX를 로컬로 내려받아 `DS-17 val` 20장으로 **최종 1회**만 대조한다.
   ```bash
   uv run python tools/phase4/eval_unet_gates.py gate-c \
     --model <후보_onnx> \
     --baseline-model C:/LeafTrace_work/phase4/kaggle_out_b1/phase4/leaftrace_unet.onnx \
     --out-json C:/LeafTrace_work/phase4_real45/gate_c_winner.json
   ```
2. 채택 기준: 병반 Dice ≥ 0.60, 면적비 MAE ≤ 5.0 pp, 건강 잎 과검 ≤ 5%, 웹 추론 P95 ≤ 150 ms(KPI 타협 금지).
3. 웹 배포 전 INT8 양자화는 `ds16 devval`에서 검증된 실사진 train 40장 보정 `QUInt8/QInt8 QDQ` 방식을 적용해 브라우저 P95와 정확도를 다시 확인한다.
