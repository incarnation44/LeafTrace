# Phase 4 단계 3-A — B1 합성 라벨·색 보정과 DS-18 재패키징

- 날짜: 2026-12-04
- 목적: ADR-006 §6 B1(합성 라벨 정책 수정) 재학습에 쓸 새 `leaftrace-train.zip`을 만든다.
- 기준 실사진: 꾸러미가 `split=train`에 넣은 DS-16 15장만 썼다. DS-16 devval 5장, DS-17 val, test는 색 비교에 쓰지 않았다.
- 원본 v1 꾸러미(`D:/LeafTrace_work/phase4/`)는 그대로 두었다. B1은 `D:/LeafTrace_work/phase4_b1/`에 새로 만들었다.
- 수치 원본: `b1_ds18_report.json`, 비교 스크립트: `compare_b1_color.py`

## 1. 바꾼 것

수정한 파일은 `tools/phase4/build_ds18_package.py`, `tests/test_phase4_ds18.py` 두 개다.

1. **황록색 테 라벨 (`--halo-as-lesion`, 기본 켜짐)**
   - 합성 병반 둘레에 칠한 테(halo)와 1픽셀 테두리(rim)를 클래스 1(건강 잎)이 아니라 클래스 2(병반)로 라벨링한다.
   - 잎 마스크 안쪽으로만 자른다. 잎 밖 병반은 계속 0픽셀이다.
   - `--no-halo-as-lesion`을 주면 v1 규칙(테 = 건강 잎)으로 돌아간다.
2. **합성 병반 색 (`--color-profile`, 기본 `b1_real_matched`)**
   - 괴사 중심 팔레트를 올리브갈색·황갈색·암갈색·숯색 4종으로 바꿨다. 밝은 쪽과 어두운 쪽을 모두 넓혀 실사진의 넓은 명도 분포(L* 표준편차 약 19)를 따라가게 했다. R ≥ G ≥ B 조건은 그대로라서 괴사 중심은 녹색이 될 수 없다.
   - 절차 병반의 55%는 가장자리로 갈수록 올리브·짚색으로 바랜다(황록 퇴색 반점).
   - 테 색은 v1의 밝은 연두색(R150–200·G190–222) 대신 어두운 올리브 노랑(R86–128, G=R×0.81–0.90)에 저주파 얼룩을 더했다. 초록 잎 위에 섞이면 황록빛으로 보인다.
   - DS-16 이식 병반의 55%에도 테를 둘렀다.
   - 이식 병반 밝기 보정 범위를 0.80–1.20에서 0.75–1.10으로 낮췄다. v1 이식 병반이 이미 실사진보다 밝았기 때문이다(실측 L* 43 대 40).
3. **기록**: `gate_a_report.json`과 CLI 요약에 `synthesis_policy`(`policy_id`, `halo_as_lesion`, `color_profile` 등)와 `ds18.halo_px`를 남긴다. `manifest.csv` 열은 바꾸지 않았다(학습 스크립트 호환).
4. **v1 재현**: `--no-halo-as-lesion --color-profile v1`로 다시 만들면 v1과 바이트까지 같은 zip이 나온다. 최종 코드로 확인한 SHA-256은 §4에 있다.

## 2. 색 분포·면적비 비교

Lab은 ADR-006 진단과 같은 방식(OpenCV sRGB→Lab, L*=값×100/255, a*·b*=값−128)이다. 병반 픽셀을 모든 사진에서 모아 계산했다. 면적비는 사진마다 병반 픽셀 ÷ 잎 픽셀을 구한 뒤 평균을 냈다.

| 집합 | 사진 수 | 병반 픽셀 | L* | a* | b* | L*<35 비율 | a*<−15 비율 | 면적비 평균(중앙값) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DS-16 train 실사진 GT | 15 | 65,418 | **40.24** | **−2.39** | 19.01 | **0.390** | 0.110 | **14.00%** (12.23%) |
| v1 합성 병반(전체) | 1,280 | 1,357,391 | 34.62 | +3.65 | 19.81 | 0.544 | 0.011 | 4.17% (2.18%) |
| B1 합성 병반(전체) | 1,280 | 2,340,960 | **39.33** | **−2.72** | 20.81 | **0.359** | 0.008 | **7.23%** (4.78%) |
| v1 합성 병반(train) | 1,078 | 1,065,211 | 34.07 | +4.32 | 19.70 | 0.544 | 0.009 | 3.91% (2.14%) |
| B1 합성 병반(train) | 1,078 | 1,933,427 | 39.43 | −2.68 | 20.94 | 0.355 | 0.008 | 7.05% (4.55%) |

- 목표 범위(L* 39~41, a* −3~−1, L*<35 약 40%) 중 L*와 a*는 범위 안에 들어왔다. L*<35 비율은 0.544에서 0.359로 내려왔고, 실사진 0.390보다 0.03 낮다.
- 녹색화는 다시 생기지 않았다. 잎만큼 초록인 픽셀(a*<−15)은 v1 0.011, B1 0.008이다.
- 건강 합성 320장은 v1·B1 모두 병반 픽셀이 0이다.
- B1 병반 픽셀 중 테·테두리에서 옮겨 온 픽셀은 1,061,018개(45.3%)다. 테가 있는 합성 사진은 1,009장이다.

남은 차이:
- **실사진이 더 넓게 퍼져 있다.** L* 표준편차는 실사진 19.2, B1 14.8이다. a* 표준편차는 실사진 8.6, B1 4.5다.
- **실사진 GT에는 아주 초록인 병반 픽셀이 11% 있다.** B1은 녹색화 결함을 막으려고 이 부분을 일부러 따라 하지 않았다(0.8%). 그 대신 a*<0 비율이 0.69로 실사진(0.48)보다 높다. 실사진은 "초록 부분 + 갈색 부분" 두 덩어리이고, B1은 약간 음수인 a* 근처에 모여 있다.
- **면적비는 아직 작다.** v1 4.2%에서 B1 7.2%로 늘었지만 실사진 14.0%의 절반 정도다.
- b*는 20.8로 실사진 19.0보다 조금 노랗다.

## 3. 게이트 A (자동 18항목)

결과: **18/18 PASS** (`gate_a_automated_pass = true`)

| 항목 | 결과 | 항목 | 결과 |
| --- | --- | --- | --- |
| manifest_columns | PASS | zero_val_leak | PASS |
| manifest_rows_expected | PASS | zero_excluded_leak | PASS |
| images_256_rgb | PASS | zero_ds17_val_leak | PASS |
| masks_256 | PASS | train_devval_disjoint | PASS |
| masks_values_012 | PASS | ds18_healthy_zero_lesion | PASS |
| pv_masks_binary | PASS | ds18_diseased_have_lesion | PASS |
| no_missing_files | PASS | ds18_healthy_share_ok | PASS |
| zero_lesion_outside_leaf | PASS | pv_full_zero | PASS |
| ds16_all_full | PASS | zip_root_layout | PASS |

- 구성: 전체 2,970장 = train 2,562 + devval 408. DS-16 20(15/5), DS-18 1,600(건강 320 = **20.0%**, 병반 1,280), PV 부분 라벨 1,350(1,200/150). v1과 장수가 같다.
- 누수: `val`·`excluded_near_dup`·`DS-17 val` 교집합은 relpath·sha256·seg_sha256·leaf_id·group_id 다섯 키 모두 0건이다. train↔devval 교집합도 group_id·leaf_id·sha256·relpath 모두 0건이다.
- 잎 밖 병반: 0픽셀. 마스크 값은 전부 {0, 1, 2}, 크기는 전부 256×256이다.
- DS-17 val은 v1과 마찬가지로 빌더가 `mapping.csv`의 식별자만 읽어 차단 목록을 만든다. 이미지와 마스크는 열지 않았다.
- B1은 난수를 v1보다 더 많이 쓴다. 그래서 DS-16 15/5 분할과 group 분할은 v1과 같지만, 합성마다 고른 바탕 잎과 PV 부분 라벨 표본은 v1과 다르다. 면적 필터에서 탈락한 PV 수도 v1 4장, B1 1장으로 다르다.

## 4. 꾸러미

| 항목 | 값 |
| --- | --- |
| B1 zip | `D:/LeafTrace_work/phase4_b1/package/leaftrace-train.zip` (같은 파일 사본: `D:/LeafTrace_work/phase4_b1/leaftrace-train.zip`) |
| 크기 | 347,324,262 bytes (331.234 MB) |
| SHA-256 | `e9aec57b12b16309caf296372e4742d3735d691b6ee24b3697240a0c443cee50` |
| 게이트 A 보고서 | `D:/LeafTrace_work/phase4_b1/gate_a/gate_a_report.json` |
| 접촉 시트(합성 20) | `D:/LeafTrace_work/phase4_b1/gate_a/gate_a_synth_20.png` |
| 접촉 시트(PV 20) | `D:/LeafTrace_work/phase4_b1/gate_a/gate_a_seg_20.png` |
| 접촉 시트(DS-16 20) | `D:/LeafTrace_work/phase4_b1/gate_a/gate_a_ds16_20.png` |
| v1 zip(보존) | `D:/LeafTrace_work/phase4/package/leaftrace-train.zip`, SHA-256 `b252c54d…316dc9` (변경 없음) |
| v1 재현 빌드 | `--no-halo-as-lesion --color-profile v1`, 저장소 밖 임시 폴더, SHA-256 `b252c54ddfaa9bf9f77035a7dd2fb841088b59dd579c78db1d29eff50e316dc9` (v1과 일치) |

접촉 시트를 눈으로 본 결과: B1 병반은 황갈·올리브갈색 중심에 올리브빛 테가 둘러싼 모양이다. 초록색 얼룩처럼 칠해진 병반은 보이지 않았다. 사람의 게이트 A 육안 승인은 따로 받아야 한다.

## 5. Kaggle Dataset 업로드 명령 초안 (실행하지 않음)

v1 데이터셋(`berber44/leaftrace-train`)은 비교용으로 남기고 B1은 새 데이터셋으로 올리는 안이다.

```powershell
mkdir D:/LeafTrace_work/phase4_b1/kaggle_upload
copy D:/LeafTrace_work/phase4_b1/leaftrace-train.zip D:/LeafTrace_work/phase4_b1/kaggle_upload/
kaggle datasets init -p D:/LeafTrace_work/phase4_b1/kaggle_upload
# dataset-metadata.json 수정: "title": "leaftrace-train-b1", "id": "berber44/leaftrace-train-b1"
kaggle datasets create -p D:/LeafTrace_work/phase4_b1/kaggle_upload
```

- `kaggle datasets create`는 옵션을 주지 않으면 비공개로 만든다. 공개 옵션(`--public`)은 쓰지 않는다.
- 학습 노트북의 데이터 경로는 `/kaggle/input/datasets/berber44/leaftrace-train-b1` 쪽으로 바꿔야 한다(학습 스크립트는 이번 작업 범위 밖).
- 기존 데이터셋에 새 버전으로 올리는 방법(`kaggle datasets version`)도 있다. 다만 그러면 최신 버전이 B1로 바뀐다.

## 6. 실행 확인

| 명령 | 결과 |
| --- | --- |
| `uv run ruff check tools/phase4/build_ds18_package.py tests/test_phase4_ds18.py` | All checks passed, 종료 코드 0 |
| `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_phase4_ds18.py -q` | 25 passed, 종료 코드 0 |
| `uv run python -m tools.phase4.build_ds18_package --out-dir D:/LeafTrace_work/phase4_b1` | 게이트 A 18/18, 종료 코드 0 |
| `uv run python docs/evidence/phase4/2026-12-04_b1_prep/compare_b1_color.py <v1 package> <b1 package> <out.json>` | §2 표 |

새로 넣은 테스트:
- 기본값에서 테 픽셀이 클래스 2로 옮겨 가는지, 잎 밖 병반이 0인지, 라벨만 바뀌고 이미지는 같은지
- `--no-halo-as-lesion`이면 테가 클래스 1로 남는지
- 건강 합성이 B1에서도 병반 0인지
- B1 색이 v1보다 밝고 덜 붉은지, 녹색 픽셀(a*<−15)이 5% 미만인지
- 테 색이 R ≥ G > B인지
- 보고서에 정책 메타가 남는지
- v1 정책 빌드가 게이트 A를 통과하는지

## 7. 미확인

- Kaggle 업로드 명령은 실행하지 않았다.
- B1이 실사진 병반 Dice를 올리는지는 재학습해 봐야 안다. 여기서는 측정하지 않았다.
- DS-16 수동 라벨이 실제로 황록색 테까지 칠했는지는 색 통계로 추정한 것이다. 픽셀 단위로 라벨을 검수하지는 않았다.
