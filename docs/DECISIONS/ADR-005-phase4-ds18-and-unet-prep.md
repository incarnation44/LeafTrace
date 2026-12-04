# ADR-005: Phase 4 DS-18 합성 꾸러미·게이트 A 시각 교정 및 3클래스 U-Net(ND-02) 파이프라인 구축

- 상태: Phase 4 로컬 준비 및 게이트 A 완료 (`val`·`test`·봉인 데이터 학습 투입 0건, T4 클라우드 학습 대기)
- 관련 파일: `tools/phase4/build_ds18_package.py`, `tools/phase4/train_unet_kaggle.py`, `tools/phase4/eval_unet_gates.py`, `src/leaftrace/unet/ort_runner.py`, `tests/test_phase4_ds18.py`, `tests/test_phase4_unet.py`

## 1. 결정 요약

1. **누수 차단 Private 학습 꾸러미(`leaftrace-train.zip`, 2,970장)**: `split_v1_dev.csv`의 `split == "train"` 행과 `DS-16` 수동 라벨 20장만 사용해 `train`(2,562장)과 내부 조기종료용 `devval`(408장)을 `group_id`·`leaf_id` 단위로 완전 분리했다. `val`(1,488장)·`excluded_near_dup`(5장)·`DS-17 val`(20장)과의 교집합은 0건이며, 봉인 경로 접근 차단 가드를 전 스크립트에 적용했다.
2. **3종 데이터 혼합 및 건강 과검 방지 비율**: `DS-16` 실제 수동 라벨 20장(`full=1`, 15/5) + `DS-18` 코드 합성 1,600장(`full=1`, 1,347/253, **순수 건강 잎 20.0% = 320장** 고정) + PlantVillage `train` segmented 1,350장(`full=0`, 1,200/150, 잎 면적 5%~98% 필터로 이상치 4장 제거). 배경 교체(종이·어두운 천·흐린 보케)·투영 그림자·외곽 방해 조각은 외부 실사진(`DS-19`·`CCMT`)을 0장 사용한 순수 절차적 생성으로 구성했다.
3. **3클래스 U-Net + ND-02 부분 지도 및 코어 격리**: SMP 0.6.0 `tu-tf_mobilenetv3_small_100`(`encoder_weights=True`, 폐기 예정 `timm-` 접두어 배제), `full=1`은 `0.5·WCE([1,1,4]) + 0.5·Dice`, `full=0`은 `logsumexp(logp[:, 1:], dim=1)` 전경 손실로 병반 픽셀 오염을 차단했다. 로컬 CPU 추론기(`src/leaftrace/unet/ort_runner.py`)는 `leaftrace.core.pipeline`과 완전 분리해 코어 역의존 0을 유지하고, 동일한 32열 계약(`engine="python_unet"`, `model_sha` 64자리 SHA-256)과 3단 포함 마스크(`mask_lo ⊆ mask_mid ⊆ mask_hi ⊆ leaf_mask`)를 출력한다.

## 2. 게이트 A 1차 시각 검수 실패(FAIL) 및 교정 기록

자동 무결성 검사(18항목)를 먼저 통과한 1차 합성본(`zip_sha256: 6c3a3e16...`)의 접촉 시트(`gate_a_synth_20.png`)와 원본 이미지를 육안 점검해 3건의 합성 결함을 적발하고 수정 후 재생성했다.

| 적발 결함 | 1차 증상 (실측 사례) | 원인 | 교정 조치 및 검증 |
| --- | --- | --- | --- |
| 1. 이식 병반 녹색화 | `ds18_0582.png`의 실제 갈색 DS-16 병반이 짙은 녹색 얼룩으로 변색 | `_transplant_lesion`이 건강한 녹색 잎 평균 RGB 대비 병반 패치 RGB의 채널별 비율(`R×0.78`, `G×1.22`)을 곱함 | 공여자 잎 평균 휘도 대비 대상 잎 휘도의 **단일 스칼라 비율**(`0.80~1.20`)만 적용하고 녹색 우세 공여 조각을 제외해 갈색 색조 100% 보존 |
| 2. 절차 병반 녹색 생성 | `ds18_0620.png` 대형 병반이 암녹색으로 채색됨 | `_paint_lesions`에서 `R∈[28,62]`, `G∈[24,54]`를 독립 추출해 `G > R` 조합이 발생 | `R ≥ G ≥ B` 제약을 강제한 3종 괴사 팔레트(암갈·황갈·차콜) + 따뜻한 반점 텍스처로 교체, JPEG 지터도 BGR 왕복으로 교정 |
| 3. 건강 기반 잎 내부 구멍 | `ds18_0302.png`·`ds18_1197.png` 잎 내부에 배경이 뚫림 | `segmented`에서 잎 내부 짙은 그림자 픽셀이 `max(RGB) ≤ 10`으로 탈락 | 외곽 플러드필 기반 `_fill_mask_holes`를 DS-18 건강 기반 잎 마스크에 적용해 1,600장 전체 내부 구멍 0건 확인 |

## 3. 학습·평가 파이프라인 정합성 교정 및 실측 근거

- **`manifest.csv` · `{0, 1, 2}` 직결 및 결정적 증강**: 학습 스크립트가 `leaftrace-train.zip` 루트의 `manifest.csv`와 `{0, 1, 2}` 마스크를 직접 읽도록 통일하고(원시 `{0, 128, 255}` 폴더도 하위 호환), 에폭별 시드(`set_epoch`)로 증강 난수를 결정화했다.
- **건강 잎 과대평가 방지 및 실패 분모 포함**: 검증 `lesion_dice`는 실제 병반 픽셀이 존재하는 `full=1` 표본에서만 산출해 건강 잎의 공집합 Dice(`1.0`)가 체크포인트 선택을 왜곡하지 못하게 차단했고, 로컬 게이트 C(`eval_unet_gates.py`)의 건강 잎 과검률은 분석 실패(`status != "ok"`)를 과검 분자에 포함하는 규약(§7-1)을 반영했다.
- **최종 게이트 A 산출물 (`D:/LeafTrace_work/phase4/`)**:
  - `leaftrace-train.zip`: `332.68 MB` (`348,842,175 bytes`), SHA-256 `b252c54ddfaa9bf9f77035a7dd2fb841088b59dd579c78db1d29eff50e316dc9`
  - 자동 게이트 A 18/18 항목 `PASS`, 2,970장 전수 `256×256` `{0, 1, 2}` 마스크·잎 밖 병반 0픽셀·누수 0건 확인.
  - 자동 검증: `ruff check src tools tests` 0에러, `pytest` 56/56 통과(`test_pipeline_import_isolation` 포함).
