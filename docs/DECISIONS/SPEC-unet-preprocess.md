# U-Net 입력 전처리 규격 (여백 채우기)

- 상태: 확정 (2026-12-05)
- 적용: `src/leaftrace/core/letterbox.py`(정본), `src/leaftrace/unet/ort_runner.py`(추론),
  `tools/phase4/build_ds18_package.py`(학습 패키지), `tools/phase4/train_unet_kaggle.py`(학습, 복사본)
- 웹(`web/src/pipeline.js`)은 `3406d94`에서 이 규격에 맞췄다. Rust `lt_unet_post`는 전처리 이후의 후처리(확률 확대·마스크·정량·QC)를 담당한다.

## 왜 바꾸나

학습 패키지(DS-18)는 정사각형이 아닌 사진에 여백을 채웠지만, 추론·학습 스크립트·웹은 사진을
256x256으로 그대로 늘렸다. 같은 잎이 학습과 추론에서 다른 모양으로 들어가고, 늘리면 잎 모양이
바뀌어 병반 비율 해석도 흔들린다. 그래서 모든 경로를 "여백을 채운 뒤 줄이기"로 통일한다.

## 규칙

1. **캔버스 크기**: 원본 `h x w`, 모델 입력 `H x W`일 때
   - `w*H > h*W`(원본이 더 넓음): `pad_w = w`, `pad_h = ceil(w*H / W)`
   - 그 외: `pad_h = h`, `pad_w = ceil(h*W / H)`
   - 정사각형 입력(256x256)이면 `max(h, w)` 정사각형.
2. **위치**: 가운데 정렬. `top = (pad_h - h) // 2`, `left = (pad_w - w) // 2`(남는 1픽셀은 아래·오른쪽).
3. **채우는 값**
   - 이미지: 가장 바깥 테두리 픽셀(위 행, 아래 행, 양옆 열에서 모서리 제외)의 채널별 **아래쪽 중앙값**
     `sorted(values)[(n-1)//2]`. 정수라서 반올림 규칙 차이가 없다.
   - 마스크: 0(배경).
4. **축소·확대**: 여백을 채운 캔버스를 기존과 같이 줄인다(축소는 `resize_area_int`, 확대는 쌍선형).
5. **되돌리기**: 모델 출력 확률 맵을 캔버스 크기(`pad_h x pad_w`)로 쌍선형 확대한 뒤
   `[top:top+h, left:left+w]`만 잘라 쓴다(`upsample_probs`).
6. 원본이 이미 입력과 같은 비율이면 아무것도 바뀌지 않는다. 현재 DS-16·PlantVillage·DS-18 패키지는
   모두 256x256이라 학습 데이터와 정사각형 사진 추론 결과는 그대로다.

## 확인한 것

- 정사각형 사진: 새 추론 입력이 이전과 비트 단위로 같다(`tests/test_letterbox.py`).
  B1 모델(sha256 `f3780374…`)로 DS-16 20장 잎·병반 마스크 해시도 변경 전후 같다.
- 직사각형 사진: 추론 입력이 학습 패키지(`_fit_rgb`)가 만든 이미지와 같고, 되돌린 마스크가 원래 잎 위치와 99% 넘게 겹친다.
- 학습 스크립트 복사본(`letterbox_box`, `border_fill`, `letterbox_square`)이 정본과 같은 결과를 내는지 테스트로 확인한다.

## 웹·Rust 반영 상태

- `web/src/pipeline.js` (반영 완료, `3406d94`)
  - `letterboxBox`·`borderFill`·`letterboxRgb`가 `core/letterbox.py`와 같은 캔버스를 만들고, `preprocess`가 크기를 바꾸기 전에 이를 쓴다.
  - `decodeMasks`는 확률 맵을 캔버스 크기로 올린 뒤 원본 위치만 잘라낸다.
  - 대조: `tests/test_web_parity.py`가 `letterbox_box` 결과와 정사각·직사각 입력의 `preprocess_unet_rgb` 결과를 비교한다(축소 경로 비트 일치, 확대 경로 화소값 ±1 이내).
- Rust `lt_unet_post`는 JS/Python이 전처리한 작업 RGB와 모델 logits를 받아 후처리만 수행한다. Rust에서 U-Net 전처리를 추가할 때는 같은 규칙을 쓴다.

## 함께 고친 것: fixed_mean 기준선

`tools/phase4/eval_unet_gates.py`의 `fixed_mean` 기준선 상수를 검증셋(DS-17 val 20) 정답 평균에서
학습 라벨(DS-16 train 20, `--train-label-dir`) 평균으로 바꿨다. 평가할 데이터의 정답을 미리 보면 안 되기 때문이다.
값은 15.6678%(DS-17)에서 15.5639%(DS-16 20장)로 바뀐다. 리포트에 `fixed_mean_ratio_source`가 남는다.
`--baseline-mean-ratio`로 직접 지정할 수도 있다.
