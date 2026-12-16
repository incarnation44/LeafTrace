# ADR-013: Phase 4 2단계 실사진 파인튜닝 결과와 웹 모델 교체

- 날짜: 2026-12-10
- 상태: 채택(웹 모델 교체). 2단계 파인튜닝 트랙은 종료한다. 병반 Dice KPI(`0.60`)는 미달로 남는다.
- 모델 이력 표기: 이 문서의 `508f74e1`·`20422162`는 이전 모델 이력이며, 현행 웹 모델은 C3 `16c7e39e`(ADR-015)다.
- 근거 파일(로컬 작업 폴더, git 밖): `D:/LeafTrace_work/modal_real_ft/`(12-08), `D:/LeafTrace_work/modal_real_ft95/`(12-10), `D:/LeafTrace_work/gate_c_ft_final/`, `D:/LeafTrace_work/adr013_eval/`
- 모델 파일(git 밖): `D:/LeafTrace_work/modal_real_ft/out/ft_real75_h20_b1_s20261128/leaftrace_unet.onnx`
- 관련 코드: `tools/phase4/build_ds18_package.py`(`--extra-real-dir`), `tools/phase4/train_unet_kaggle.py`, `tools/phase4/eval_unet_gates.py`
- 앞선 기록: ADR-007(B1), ADR-011(실사진 반복·Tversky 불채택), ADR-012(백본 비교 불채택)

## 1. 한 줄 결론

합성 위주로 학습한 1단계 모델(`pv_seg_partial` 제외, 60에폭)에서 출발해 실사진만으로 짧게 다시 학습하는 2단계 파인튜닝을 3가지 데이터 구성으로 돌렸다. 가장 나은 후보는 12-08의 B 구성(실사진 75장 + 건강 잎 19장, 시드 20261128, best 체크포인트, ONNX `508f74e1…`)이었다. 이 모델은 DS-17 val 20장에서 병반 Dice `0.5859`, 면적비 MAE `2.853` pp, 건강 잎 과검 `0/100`이었다. 현재 웹 모델 r0 s27(`20422162…`)은 같은 평가에서 `0.5354` / `3.285` pp / `0/100`이었고, 새 모델은 집계 지표에서 모두 같거나 앞선다. 다만 사진별로 보면 모든 사진에서 앞서지는 않는다(§5). 웹 모델을 이 모델로 바꾸되 Dice KPI는 미달로 기록한다.

## 2. 왜 해 봤나

- 1단계 학습(합성 DS-18 + 실사진)은 실사진 devval Dice가 5~15에폭에 정점을 찍고 이후 합성에 과적합해 떨어졌다(`D:/LeafTrace_work/modal_nopvseg/CONCLUSION_2026-12-08.md`).
- 그래서 1단계 마지막 체크포인트에서 시작해 실사진만으로 낮은 학습률로 짧게 다시 학습하면, 합성 특징을 유지하면서 실사진 쪽으로 옮길 수 있는지 확인했다.

## 3. 실험 설계

| 항목 | 값 |
| --- | --- |
| 출발점 | 1단계 `r0_ctrl` B1, `pv_seg_partial` 제외 꾸러미(manifest `ca42ec61…`), 60에폭 `last.pt`. s27 `efe14e26…`, s28 `ecc597a9…` |
| 학습 스크립트 | `tools/phase4/train_unet_kaggle.py`(@`2f64871`)에 `--init-from`(가중치만 불러오기) 패치를 더한 사본, sha256 `78419aa217f65417c417f1682a3ab4641dd8ee71c407de0d7ba4d73d9e92400e`. 패치는 저장소에 넣지 않았다(`D:/LeafTrace_work/modal_real_ft/init_from.diff`) |
| 공통 인자 | B1, 입력 256, 손실 `nd02`, 증강 `default`, 15에폭, 배치 16, `--select-metric real_dice` |
| devval | 모든 구성에서 1단계 꾸러미 devval 244장을 바이트 단위로 그대로 썼다(실사진 5장 + 건강 잎 48장 등). train∩devval의 source_sha256·leaf_id·group_id 겹침 0 |
| 실행 | Modal A10G, 구성마다 2시드 × (lr) 병렬. 런당 68~90초 |
| 채택 기준(사전 등록) | devval 병반 Dice ≥ `0.60`, 건강 잎 과검 ≤ `1/48`, Gate D 통과. 충족 후보만 DS-17 val `gate-c` 1회 |

| 구성 | 학습 데이터 | lr | 날짜 |
| --- | --- | --- | --- |
| A `ft_real75` | 실사진 75장 | 3e-5 | 12-08 |
| B `ft_real75_h20` | 실사진 75장 + 건강 잎 19장(20%) | 3e-5 | 12-08 |
| C `ft_real95_h75` | 실사진 95장(타깃 20장 추가) + 건강 잎 75장(44%) | 1e-5, 2e-5 | 12-10 |
| D `ft_real95_h25` | 실사진 95장 + 건강 잎 25장(21%) | 1e-5, 2e-5 | 12-10 |

타깃 20장은 devval 오차 진단에서 놓친 두 유형(수침상 녹색 조직이 있는 Late blight 10장, 초기 소반점 Septoria 10장)을 `split_v1` train 분할(`phase1/split_v1_dev.csv`)에서 골라 손으로 라벨링했다. DS-16 devval·DS-17 val 목록과의 누수는 0이었다.

## 4. 결과(devval, 실사진 5장 + 건강 잎 48장)

| 구성·체크포인트 | 병반 Dice | MAE pp | 건강 과검 | Gate D |
| --- | --- | --- | --- | --- |
| 출발점 1단계 s28 last | 0.541 | 7.55 | 0/48 | - |
| A s28 best | 0.578 | 6.17 | 0/48 | 실패 |
| **B s28 best** | **0.584** | **5.42** | **0/48** | 통과 |
| B s28 last | 0.582 | 5.69 | 4/48 | 실패 |
| C lr1e-5 s28 best | 0.576 | 6.18 | 0/48 | 통과 |
| D lr2e-5 s28 best | 0.582 | 5.89 | 0/48 | 통과 |

- 12개 구성·시드 조합 중 사전 기준(Dice ≥ 0.60)을 넘은 것은 없었다.
- 실사진 Dice는 에폭 0~3에서 가장 높고 그 뒤로는 떨어지거나 제자리였다. 학습을 늘려도 오르지 않는다.
- 타깃 20장을 넣어도 ds16_09(Late blight) 과소 추정은 23~27 pp로 그대로였다.
- 건강 잎을 44%로 늘린 C는 B보다 낮았다. 건강 잎 비중을 키우면 병반을 더 보수적으로 잡는다.
- Gate D 실패는 모두 PyTorch↔ONNX `max_abs_diff` 허용치 1.0e-4를 조금 넘은 경우였고, argmax 일치율은 1.0이었다.

## 5. 웹 모델 교체 판단: r0 s27 대 B s28 best

DS-17 val은 기준 미달이었지만 사용자 결정으로 devval 최고 후보(B s28 best) 1개에만 1회 썼다(2026-12-10 00:41 UTC).

| 지표 | r0 s27(현재 웹) | B s28 best(교체) | 비교 |
| --- | --- | --- | --- |
| ONNX SHA-256 | `204221627ed41092…` | `508f74e1d06a190f…` | |
| 크기·구조 | 14,446,537 B, B1 256 | 14,446,537 B, B1 256 | 같음 |
| DS-17 val 병반 Dice(95% CI) | 0.5354 [0.428, 0.635] | 0.5859 [0.462, 0.700] | 앞섬 |
| DS-17 val 면적비 MAE pp | 3.285 | 2.853 | 앞섬 |
| DS-17 val Lin CCC | 0.9449 | 0.9705 | 앞섬 |
| DS-17 val 잎 Dice | 0.9721 | 0.9811 | 앞섬 |
| DS-17 val 건강 잎 과검 | 0/100 | 0/100 | 같음 |
| devval 병반 Dice | 0.5452 | 0.5840 | 앞섬 |
| devval MAE pp | 7.20 | 5.42 | 앞섬 |
| devval 잎 가장자리 3 px 재현율 | 0.3948 | 0.4089 | 앞섬 |
| devval 건강 과검(최대 비율) | 1/48 (3.18%) | 0/48 (0.95%) | 앞섬 |
| CPU 4스레드 P95(같은 실행) | 22.35 ms | 22.13 ms | 같음(오차 범위) |
| 웹 단건 추론+후처리 P95(12회) | 69.7 ms | 69.1 ms | 같음(오차 범위) |
| 웹 12MP Long Task 최대(3회) | 78 / 91 / 86 ms | 71 / 78 / 78 ms | 같음(오차 범위) |

앞서지 못한 부분도 그대로 적는다.

- DS-17 val 사진별 병반 Dice는 20장 중 13장이 오르고 6장이 내렸다. 면적비 절대오차는 10장이 줄고 10장이 늘었다.
- 가장 크게 나빠진 사진은 `18_Target_Spot`이다(Dice 0.298 → 0.000, 병반을 못 잡음). `08_Early_blight` 절대오차는 1.22 → 6.73 pp로 늘었다.
- devval ds16_09(Late blight) 면적비 오차는 23.09 → 25.72 pp로 늘었다(Dice는 0.348 → 0.386으로 오름).
- 짝비교 기준선 r3 384 s28(`0302f5d1…`, Dice 0.5453) 대비 차는 +0.0407, 95% CI [−0.0277, +0.1161]로 0을 포함한다. r0 s27과의 짝비교는 DS-17 val을 다시 써야 해서 하지 않았다.

판단: 집계 지표는 모두 같거나 앞서고, 속도·크기는 같으며, 건강 잎 과검은 늘지 않았다. 사진별 역전은 있지만 평균으로 보면 교체하는 편이 낫다. 웹 모델을 B s28 best로 바꾼다. Dice KPI(`0.60`)는 `0.586`으로 미달이다.

## 6. 남은 한계와 다음 방향

- Late blight의 수침상 녹색 조직과 Septoria의 가장자리 작은 점은 여전히 놓친다. 데이터 몇십 장을 더하는 방식으로는 풀리지 않았다.
- 다음에 시도할 후보는 병반 클래스 가중치나 경계 손실 같은 손실 쪽 변경, 또는 입력 해상도를 384로 올린 2단계 파인튜닝이다. 이 트랙은 여기서 닫고, 다시 열면 새 ADR로 기록한다.
- DS-17 val은 여러 번 쓴 평가 세트가 됐다. 이후 사용은 사용자 승인 후 1회씩으로 제한한다.

## 7. 재현과 해시

- 1단계 꾸러미(devval 원본): manifest `ca42ec6189c7dfe899f4d3c83586b84aac76dfb57a6d4f4faed2efe0e2fcca67`
- 2단계 꾸러미 manifest: A `988fea53…`, B `8befdd7303f9143a3673870b14fe4476ee00fe9bb9c8bbfe43331c688e2fb0d4`, C `2c2151c3ec8c7edba6173231a68abbb04a4013b6745fa230d118841c577d5471`, D `2fcdfee1abf77902e5157c253ad0dce8149e910e261832560a79fb1fabe8c341`
- 타깃 20장 포함 빌드(실사진만 가져다 씀): `uv run python -m tools.phase4.build_ds18_package --out-dir <작업>/phase4_real95_nopvseg --seg-train-count 0 --seg-devval-count 0 --extra-real-dir <라벨링 1차> --extra-real-dir <라벨링 2차> --extra-real-dir <작업>/phase1/gimp_labeling/06_target20_lb_sep`(manifest `dabb96f4…`). 이 빌드는 합성 devval을 다시 만들기 때문에 devval은 쓰지 않았다.
- devval 평가: `uv run python <작업>/edge_band_eval/eval_edge_band.py --pkg-dir <작업>/phase4_real75/package/leaftrace-train --r-runs-dir <ONNX 폴더>`. §5 표는 두 모델을 한 번에 돌린 결과(리포트 `7f095cefad1e98e444fc88bc4128c95c8fa18369262e783da9e93abbf9c68032`)
- DS-17 val: `uv run python -m tools.phase4.eval_unet_gates gate-c --model <B s28 best ONNX> --baseline-model <r3 384 s28 ONNX>`. 결과 json `6c182e0962aea321a981faaeafc964025d9b6687a6c6c0cc4954b2e4fa1e1c63`. r0 s27은 2026-12-07 같은 명령의 결과(`D:/LeafTrace_work/gate_c_r0r3/`)
- 웹 실측: Edge 헤드리스 6스레드, `web/scripts/e2e.mjs --repeat 12 --freeze <12MP JPEG f18118c2…>`, wasm `ada2db75…`
- 교체 모델 전체 해시: `508f74e1d06a190f0485135417ea37ad8db7129a77cf273c002665266dfe5885`
