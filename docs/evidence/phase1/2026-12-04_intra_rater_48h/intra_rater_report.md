# Phase 1 48시간 블라인드 재라벨링 자기 일치도 보고서

- 1차 라벨(`03_ds17_val_20`): 2026-12-02 16:30 KST 완료
- 2차 블라인드 재라벨(`04_ds17_relabel_10_48h`, 10장): 2026-12-04 17:21 KST 완료 (간격 약 48.8시간)
- 규격 검증: 10장 모두 해상도 일치, 픽셀값 `{0, 128, 255}` 외 값 0개

## 요약 지표 (n=10)

| 지표 | 값 |
| --- | ---: |
| 잎 분할 평균 Dice (최소) | **0.9850** (0.9782) |
| 병반 분할 평균 Dice (중앙값 / 최소) | **0.6589** (0.7602 / 0.1347) |
| 병반 면적비 MAE (최대 차) | **4.04 pp** (22.30 pp) |
| 병반 면적비 Lin's CCC | **0.8601** |

## 10장 상세

| 2차 파일 | 1차 파일 | 잎 Dice | 병반 Dice | 1차 비율(%) | 2차 비율(%) | 차이(pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 01_Bacterial_spot.JPG | 01_Bacterial_spot.JPG | 0.9857 | 0.4066 | 31.84 | 9.55 | -22.30 |
| 02_Bacterial_spot.JPG | 02_Bacterial_spot.JPG | 0.9782 | 0.7900 | 33.10 | 32.06 | -1.04 |
| 03_Early_blight.JPG | 05_Early_blight.JPG | 0.9813 | 0.8879 | 47.02 | 45.97 | -1.05 |
| 04_Early_blight.JPG | 06_Early_blight.JPG | 0.9874 | 0.7304 | 18.44 | 20.27 | +1.82 |
| 05_Late_blight.JPG | 09_Late_blight.JPG | 0.9878 | 0.9138 | 17.30 | 18.03 | +0.73 |
| 06_Late_blight.JPG | 10_Late_blight.JPG | 0.9843 | 0.8220 | 2.90 | 3.58 | +0.68 |
| 07_Septoria_leaf_spot.JPG | 13_Septoria_leaf_spot.JPG | 0.9845 | 0.6404 | 14.46 | 22.69 | +8.22 |
| 08_Septoria_leaf_spot.JPG | 14_Septoria_leaf_spot.JPG | 0.9901 | 0.8202 | 5.29 | 6.04 | +0.76 |
| 09_Target_Spot.JPG | 17_Target_Spot.JPG | 0.9882 | 0.1347 | 0.31 | 3.44 | +3.13 |
| 10_Target_Spot.JPG | 18_Target_Spot.JPG | 0.9827 | 0.4430 | 0.80 | 1.47 | +0.67 |
