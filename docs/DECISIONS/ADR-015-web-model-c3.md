# ADR-015: 웹 모델을 C3(`16c7e39e`)로 바꾼다

- 날짜: 2026-12-10
- 상태: 확정 (사용자 승인, 2026-12-16 C3로 최종 유지 확정)
- 앞선 기록: ADR-013(웹 모델 `508f74e1`), ADR-014(트랙 C-2, C3 채택 근거)
- 근거 폴더: `docs/evidence/phase5/2026-12-10_web_model_c3/`

## 1. 결정

웹 배포 모델을 ADR-014의 C3 전체 재학습 모델(시드 20261128, last)로 바꾼다.

- 모델 SHA-256: `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149`
- 구조는 그대로다. B1(U-Net + MobileNetV3-Small), 입력 256×256, 3클래스.
- 모델 파일은 지금처럼 저장소에 넣지 않는다. 빌드할 때 `--model`로 넣는다.

## 2. 저장소에서 바뀐 것

- `web/public/config.json`의 `modelSha256`에 위 해시를 고정했다. 웹은 받은 모델의 해시가 다르면 멈춘다.
- `web/scripts/build.mjs`는 `--model` 파일 해시가 고정값과 다르면 종료 코드 1로 멈춘다. 실험용 모델은 `--allow-other-model`을 붙여야 빌드된다. 실수로 이전 모델을 배포하는 일을 막기 위해서다.
- 서비스 워커는 따로 고칠 것이 없다. 캐시 이름이 배포 폴더 전체 파일 해시로 정해지기 때문이다. 같은 코드로 빌드했을 때 `508f74e1` 빌드는 `leaftrace-12a834fc80d028d4`, C3 빌드는 `leaftrace-0a7831ba023c9c75`였다. 그래서 C3를 배포하면 이전 캐시는 activate 때 지워진다.
- `web/README.md`에 현재 모델 해시를 적었다. 시험 `web/test/model_pin.test.mjs`를 더했다.

## 3. 웹 실측 (같은 세션, 같은 PC)

- 환경: Edge 헤드리스, wasm 6스레드, crossOriginIsolated, 후처리 `rust_wasm 0.1.0`(wasm `ada2db75…`).
- 단건 측정 사진은 `2_septoria.jpg`(`32c3eef6…`)이고 12회 반복했다. 12MP 측정 사진은 4000×3000 JPEG(`0b95a42f…`)이고 3회 측정했다.

| 항목 | 기준 | `508f74e1`(이전) | C3 `16c7e39e` |
| --- | --- | --- | --- |
| 추론+후처리 P95 | ≤ 150 ms | 73.0 ms | 69.9 ms |
| 디코드 포함 전체 P95 | | 74.8 ms | 74.0 ms |
| 추론(ORT) 중앙값 / P95 | | 54.5 / 61.4 ms | 51.7 / 56.1 ms |
| 12MP Long Task 최대(3회) | ≤ 100 ms | 75 / 85 / 98 ms | 76 / 93 / 73 ms |
| 12MP 디코드 위치 | Worker | worker | worker |
| 오프라인(서비스 워커) 재측정 | 값 같음 | 같음 | 같음 |
| 여러 장 3장 | 오류 0 | 3/3 | 3/3 |
| 콘솔 오류 | 0 | 0 | 0 |

- 두 모델의 속도는 오차 범위 안에서 같다. 구조와 크기가 같기 때문이다.
- 12MP Long Task는 3회 측정에서는 기준 안이었다(최대 C3 93 ms, 이전 모델 98 ms).
- 2026-12-10 독립 감사의 20회 반복 측정(C3)에서는 1회가 116 ms로 기준을 넘었다. 그때 후처리가 110.55 ms였다. 중앙값은 75.5 ms였다.
- 같은 사진의 면적비는 이전 모델 1.20%, C3 3.97%였다. 사진 한 장 결과이므로 정확도 비교로 쓰지 않는다. 정확도 근거는 ADR-014의 교차검증과 DS-17 val이다.

## 4. 남는 한계

- DS-17 val 전체 MAE는 이전 모델보다 0.65 pp 나쁘다(3.50 대 2.85). 주로 세균반점을 과소 예측했다.
- 교차검증에서 가장자리 3 px 재현율은 0.67에서 0.60으로, 64 px 미만 소반점 재현율은 0.46에서 0.35로 떨어졌다.
- 최종 판정은 아직 하지 않았다. 봉인 테스트셋(E-20)으로 해야 한다.

## 5. 되돌리기

이전 모델로 돌아가려면 `public/config.json`의 `modelSha256`을 `508f74e1d06a190f0485135417ea37ad8db7129a77cf273c002665266dfe5885`로 바꾼다. 그다음 그 ONNX로 다시 빌드한다. 서비스 워커 캐시는 새 빌드 해시로 자동으로 바뀐다.

## 6. 재현

- 빌드: `node web/scripts/build.mjs --model <C3 ONNX> --wasm <lt_core.wasm> --out <작업 폴더>/dist_c3`
- 실측: `NODE_PATH=<e2e_tools>/node_modules PW_CHANNEL=msedge node web/scripts/e2e.mjs <사진> --dist <dist_c3> --repeat 12 --offline --batch <3장 폴더> --freeze <12MP JPEG>`
- 결과 JSON SHA-256:
  - `e2e_c3.json` `65b10dd46181a1d92319e1398c4270220b18cb53cff5fd9e39a0f830c9110b6d`
  - `e2e_508.json` `305b9b9392e802fb4b677273f750f8b1ebb4a1b828a93ed5769aa7e8d9b825cf`
  - `e2e_c3_js.json` `0110d7cc1c62d6a7633a333831b3032b1eb106eaff8b3c1de43f6fc3efa02e63`
- `e2e_c3_js.json`은 같은 C3 모델을 JS 후처리로 빌드한 대조 측정이다. 발표 근거 문서의 Rust/WASM 항목에서 쓴다.
