# 백본 후보 웹 추론 비용 실측 (2026-12-05)

학습 전에 후보 백본이 ONNX로 내보내지는지, 웹에서 P95 150ms 안에 들어올지를 먼저 본 기록이다.
가중치는 무작위 초기화(지연·크기는 가중치와 무관), 입력 `[1, 3, 256, 256]`, opset 17, `export`와 같은 설정.

## 결과

| 백본 | 구조 + 인코더 | 파라미터(M) | GMACs@256 | ONNX(MB) | ORT 정합 max diff | 브라우저 wasm 4스레드 P50 비(B1=1) | 웹 P95 추정(ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b1 | U-Net + MobileNetV3-S | 3.59 | 2.57 | 13.8 | 1.2e-6 | 1.00 | 72 (실측) |
| unet_mnv3l | U-Net + MobileNetV3-L | 6.69 | 3.08 | 25.5 | 1.6e-6 | 1.23 | 88 |
| unet_effb0 | U-Net + EfficientNet-B0 | 5.84 | 2.90 | 22.2 | 3.7e-7 | 1.51 | 109 |
| unetpp_mnv3s | U-Net++ + MobileNetV3-S | 3.71 | 3.45 | 14.2 | 1.4e-6 | 1.44 | 103 |
| unetpp_mnv3l | U-Net++ + MobileNetV3-L | 6.92 | 4.23 | 26.3 | 3.9e-6 | 1.94 | 140 |
| unetpp_effb0 | U-Net++ + EfficientNet-B0 | 6.07 | 4.05 | 23.0 | 4.5e-7 | 1.86 | 134 |
| fpn_effb0 | FPN + EfficientNet-B0 | 5.35 | 2.47 | 20.3 | 1.8e-5 | 1.21 | 87 |
| segformer_b0 | SegFormer + MiT-B0 | 3.72 | 1.75 | 14.2 | 6.1e-6 | 1.48 | 107 |
| segformer_b1 | SegFormer + MiT-B1 | 13.68 | 3.43 | 52.2 | 8.3e-6 | 1.79 | 129 |

- 9종 모두 ONNX 내보내기 성공, PyTorch 대비 argmax 일치 1.0.
- 웹 P95 추정 = Cloudflare 배포 주소에서 잰 B1 4스레드 P95 중 나쁜 쪽(72.0ms) × 브라우저 wasm P50 비.
  컨테이너는 4코어 공유라 절대값이 흔들려서 비율만 쓴다. 3회(1회차는 테스트와 겹쳐 제외) 중앙값.
- 네이티브 ORT CPU(4스레드 P95) 비로 추정하면 U-Net++ 계열이 더 비싸게 나온다(unetpp_mnv3s 132ms, unetpp_mnv3l 180ms). 두 추정 중 큰 값을 기준으로 여유를 본다.
- 모델 다운로드 크기도 본다. segformer_b1은 52MB라 첫 로딩 부담이 B1의 약 4배.
- 최종 채택 후보는 반드시 Cloudflare 배포 주소에서 다시 잰다. 이 표는 후보를 거르는 용도.

## 파일

- `cpu_cost_report.json`: `--mode cost` 출력(파라미터, MACs, ONNX SHA-256, 정합, ORT CPU 1·4스레드).
- `wasm_bench/`: 헤드리스 Chromium + ort-web 1.31.1 wasm 측정 원본과 요약, 서버·실행 스크립트.
- `SHA256SUMS.txt`: 이 폴더 파일 해시.

## 재현

```
# 1) CPU 표 + ONNX 파일 (torch 2.15.0, smp 0.6.0, timm 1.0.31, onnxruntime 1.32.0, onnx 1.23.2)
python tools/phase4/train_unet_kaggle.py --mode cost --out-dir <out> --cost-threads 1,4
# 2) 브라우저 wasm: phase5 bench 하네스(dist/, bench.mjs sha256 ddb65b98…c224858,
#    ort-wasm-simd-threaded.wasm 4b884c20…a001d)를 백본마다 site/<이름>/에 복사하고
#    model.onnx만 <out>/cost/cost_<이름>.onnx로 바꾼 뒤
python wasm_bench/serve_coi.py site 8799
node wasm_bench/run_models.cjs http://127.0.0.1:8799 b1,unet_mnv3l,... 2 out.json 1,4
```

parity 항목은 B1 기준 로짓과 비교하므로 B1 외 모델에서는 의미 없다(지연만 본다).
