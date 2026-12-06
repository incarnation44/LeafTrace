# 백본 비교 실험 계획 (3단계 후보)

## 배경

- B1(U-Net + MobileNetV3-S, 256): val 20장 병반 Dice 0.483, 면적 MAE 6.1pp. KPI는 0.60 / 5.0pp.
- B4(입력 384·512)는 원본이 256px라 이득이 없어 불채택.
- 2단계(실사진 반복 R, Focal Tversky L)가 지금 Colab에서 돌고 있다. 이 계획은 그 다음 단계로,
  2단계에서 이긴 학습 방식을 그대로 두고 모델 구조만 바꾼다.

## 후보 (웹 비용으로 거른 결과, README 표 참고)

| 후보 | 바꾸는 것 | 웹 P95 추정 | 넣은 이유 |
| --- | --- | --- | --- |
| unet_mnv3l | 인코더만 키움 (MobileNetV3-S → L) | 88ms | 같은 계열에서 용량만 늘렸을 때 효과 |
| fpn_effb0 | 인코더 EfficientNet-B0 + 가벼운 FPN 디코더 | 87ms | 인코더 교체 효과, 비용은 B1 수준 |
| unetpp_mnv3s | 디코더만 U-Net++ (인코더 그대로) | 103~132ms | 작은 병반 경계에 촘촘한 skip이 도움 되는지 |
| segformer_b0 | 트랜스포머 인코더 MiT-B0 | 94~107ms | 다른 계열. 넓은 문맥이 실사진 조명·배경 차이에 강한지 |
| (선택) segformer_b1 | MiT-B1 | 129~137ms, 52MB | b0가 이기면 그때만 |

뺀 것: unetpp_mnv3l·unetpp_effb0(추정 134~180ms로 KPI 여유 부족), unet_effb0(fpn_effb0와 같은 인코더에 더 비쌈).

## 설계

- 학습 방식: 2단계 승자(C·R·L 중) 인자 그대로. 60에폭 전부(`--patience 1000`), lr 3e-4, 배치 16, ImageNet 사전학습.
- 시드 2개: 20261127, 20261128 (2단계와 같음).
- 실행 수: 후보 4개 × 2시드 = 8회 (+ 백본별 gate_b 4회, 짧음). 대조군 B1은 2단계에서 같은 방식으로 돈 2회를 그대로 쓴다.
  2단계 승자와 인자가 하나라도 다르면 B1도 2회 다시 돌린다(최대 10회). segformer_b1을 넣으면 +2회.
- 체크포인트 선택: ds16 실사진 devval `real_dice` (기존 규칙 그대로, MCID 0.02, 건강잎 오탐 5% 문턱).
- 백본 고르기: 백본별 2시드 평균 devval `real_dice` 1등 하나만 고른다. 동률(차이 0.02 미만)이면 웹 비용이 낮은 쪽.
  val 20장은 이 단계에서 보지 않는다. 봉인 데이터는 어디에도 안 쓴다.
- 최종 확인: 고른 하나(시드 2개)만 데스크톱에서 `gate-c --baseline-model <B1 onnx>`로 val 20장 1회 평가.
- 채택 조건: B1 대비 짝비교 Dice 차 95% CI 하한이 0보다 크거나, 평균 차가 +0.02 이상이면서 MAE가 나빠지지 않을 때.
  그리고 Cloudflare 배포 주소 재측정 P95 ≤ 150ms. 못 넘으면 불채택으로 기록한다.

## 기대 효과 (가설)

- 지금 막히는 지점은 합성 학습 데이터와 실사진 사이 차이로 보고 있다. 백본만으로 KPI 0.60까지 간다고 보긴 어렵다.
  인코더를 키우거나 바꾸면 사전학습 특징이 실사진에 더 잘 옮겨갈 수 있어서, 그 몫을 따로 재 보는 실험이다.
- 결과가 B1과 차이 없으면 다음은 데이터 쪽(실사진 라벨 추가)에 힘을 싣는 근거가 된다.

## 실행

- Colab 노트북: `tools/phase4/colab/backbone_experiments.ipynb`
  (끊겨도 다시 돌리면 끝난 실행은 건너뛰고 `--resume`으로 이어감, 데이터 manifest 해시 `216edefe…` 확인)
- 노트북은 GitHub 커밋(`SCRIPT_COMMIT`)에서 학습 스크립트를 받아 `EXPECTED_SHA256`과 맞는지 확인한다. 스크립트가 바뀐 커밋으로 옮기면 두 값을 같이 바꾼다.
- 한 줄 예: `python train_unet_kaggle.py --mode train --backbone segformer_b0 --seed 20261127 --data-root <data> --out-dir <out> --epochs 60 --patience 1000 --select-metric real_dice`
- 내보내기: `--mode export`는 체크포인트에 기록된 arch·encoder로 모델을 다시 만든다(인자 불필요).

## 먼저 할 일

- 데스크톱의 2단계 코드(`--train-size`, `--loss`, `--real-repeat`, 인자 기록)가 아직 미커밋이다.
  그게 main에 들어간 뒤 이 브랜치를 그 위로 다시 올린다. 겹치는 곳은 `build_parser`와 `run_train` 체크포인트 사전 정도.
