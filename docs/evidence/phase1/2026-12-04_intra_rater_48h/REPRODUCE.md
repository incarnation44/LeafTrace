# 동일 10장 비교표 재현 방법

`intra_rater_report.json`의 `items`·`same10_comparison`(사람 48시간 재라벨 / 규칙 / U-Net 3종) 수치는
`tools/phase4/intra_rater_compare.py`로 다시 계산할 수 있다.

- 파일 대응표: `tools/phase4/intra_rater_48h_pairs.csv` (2차 파일 ↔ 1차 파일, 이미지·마스크 SHA-256)
- 모델 대응표: `tools/phase4/intra_rater_48h_models.csv` (방법 이름 ↔ ONNX 경로·SHA-256)
- 입력 위치: `LEAFTRACE_WORK` 아래 `phase1/gimp_labeling/03_ds17_val_20`, `04_ds17_relabel_10_48h`,
  `phase4/kaggle_out/phase4`(v1), `phase4/kaggle_out_b1/phase4`(B1)
- 규칙·U-Net 행은 게이트 C(`eval_unet_gates.py`)와 같은 코드 경로로 1차 라벨 대비 측정한다.

```powershell
uv run python tools/phase4/intra_rater_compare.py
```

입력 파일 해시가 대응표와 다르면 종료 코드 2, 다시 계산한 값이 이 보고서와 다르면 종료 코드 1,
모두 일치하면 `reference check: MATCH`와 함께 종료 코드 0을 낸다.
결과는 `<WORK>/phase1/intra_rater_48h/intra_rater_recomputed.json`·`.md`에 쓴다.
