# 실행·검사용 샘플

학습 없이 이 저장소만 clone해서 LeafTrace가 실제로 계측하는지 확인할 수 있도록 넣은 최소 자료입니다. 전체 학습 데이터와 학습 기능은 포함하지 않습니다.

| 경로 | 내용 | 크기 |
| --- | --- | --- |
| `model/leaftrace_unet.onnx` | 배포 모델 C3 (U-Net + MobileNetV3-Small, 입력 256×256) | 14.4 MB |
| `wasm/lt_core.wasm` | Rust 후처리 코어 (rustc 1.97.0, `wasm32-unknown-unknown` 빌드) | 0.3 MB |
| `photos/` | 단건 계측 사진 13장 (256×256 JPEG) | 0.3 MB |
| `batch/` | 여러 장 계측 3분류(자동 확정·검토 필요·재촬영 권고) 시연용 3장 | 0.1 MB |
| `expected.json` | 사진별 기대 면적비·면적 구간·품질 플래그 | |
| `SHA256SUMS.txt` | 위 파일의 SHA-256 | |

- 모델 SHA-256 `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149` (`web/public/config.json`의 `modelSha256`과 같음)
- WASM SHA-256 `ada2db7538f69853ba071bf4f3263a7ce421abadbdfb33446846f2e30ebf2046` (소스에서 다시 빌드해도 같은 값)

## 점검 방법

저장소 루트에서:

```powershell
uv run python tools/sample_check.py
```

해시를 확인한 뒤 사진 16장을 C3 모델로 계측해 `expected.json`과 대조합니다. 마지막 줄이 `결과: PASS (16/16장 일치)`이면 정상입니다. 웹 화면(`npm run serve`)에서 같은 사진을 넣어도 소수 첫째 자리까지 같은 값이 나옵니다.

## 사진 설명

| 파일 | 보여 주는 것 | 기대 결과 |
| --- | --- | --- |
| `01_no_lesion.jpg` | 병반이 없는 잎 | 0.0% · G0 |
| `02_tiny_G1.jpg` | 아주 작은 점 몇 개 | 0.7% · G0 · 구간 경계 근처 |
| `03_small_spots_G1.jpg` | 잎 전체에 흩어진 작은 점 | 4.1% · G1 |
| `04_medium_G2.jpg` | 중간 크기 병반 | 9.6% · G2 |
| `05_medium_G2_many_spots.jpg` | 중간 면적, 점이 많은 경우 | 13.6% · G2 · 구간 경계 근처 |
| `06_large_G3.jpg` | 넓은 병반 | 18.1% · G3 |
| `07_very_large_G4.jpg` | 잎의 큰 부분이 병반 | 40.2% · G4 |
| `08_review_needed.jpg` | 값이 구간 경계 근처라 사람 확인 | 27.2% · G3 |
| `09_QC_blur.jpg` | 08을 흐리게 한 사본: 값이 크게 바뀌고 초점 경고 | 56.6% · G4 · BLUR |
| `10_QC_leaf_cut.jpg` | 잎이 잘린 사본: 재촬영 권고 | 36.9% · G4 · LEAF_TOUCHES_BORDER |
| `11_QC_overexposed.jpg` | 너무 밝은 사본 | 36.2% · G4 · OVEREXP 등 |
| `12_QC_dark.jpg` | 08을 어둡게 한 사본 | 27.5% · G3 · BLUR |
| `13_QC_edge_original.jpg` | 잎이 화면 끝에 닿은 원본 | 4.7% · G1 · LEAF_TOUCHES_BORDER |

면적 구간 G0~G4는 기록용 구간이며 병의 진단이나 심각도 판정이 아닙니다(NON_DIAGNOSTIC_V1).

## 출처와 이용 조건

- 사진은 공개 데이터셋 PlantVillage의 토마토 잎 사진 가운데 학습 분할(split_v1 train)에서 고른 것입니다. 평가·봉인 세트 사진은 넣지 않았습니다. 09~12는 학습 사진을 흐리게·자르기·밝게·어둡게 가공한 사본입니다.
- PlantVillage: D. P. Hughes, M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics", arXiv:1511.08060, 2015. Mohanty et al., Frontiers in Plant Science 7:1419, 2016.
- Meta-Album 데이터셋 카드는 원본 공개본(Mendeley Data `tywbtsjrjv`)의 이용 조건을 CC0 1.0으로 적고 있습니다. GitHub `spMohanty/PlantVillage-Dataset` 저장소에는 라이선스 파일이 없습니다.
- 모델과 WASM은 이 저장소의 코드로 만든 산출물입니다.

자신의 사진으로 해 보려면 웹 화면이나 PC 앱에 잎 한 장이 단색 배경에 들어오게 찍은 JPG·PNG를 넣으면 됩니다.
