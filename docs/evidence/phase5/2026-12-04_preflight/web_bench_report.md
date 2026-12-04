# 웹 브라우저 ONNX 추론 속도 실측 (Phase 5 사전 점검)

날짜: 2026-12-04
원본 수치: `web_bench_report.json` (같은 폴더)

## 1. 결론

- 브라우저에서 FP32 U-Net(256×256)을 돌리면 실제 추론 1회가 **약 50~75 ms**(다중 스레드 wasm·WebGPU), 1스레드 wasm은 **약 150~185 ms**였다.
- 이 PC에서는 **wasm 6스레드가 가장 빨랐다**(run P50 50.4 / 55.3 ms). WebGPU(Intel UHD 730)는 69.4 / 76.5 ms로 다중 스레드 wasm보다 느렸다.
- 네 조합 모두 Python `onnxruntime`과 출력이 맞았다. `max_abs_diff` ≤ 4.39e-5, `argmax` 일치율 1.0(4장 모두).
- 헤드리스 Chrome에서도 WebGPU 어댑터(intel / gen-12lp)가 잡혀 폴백 없이 실측했다.

## 2. 측정 환경

| 항목 | 값 |
|---|---|
| 브라우저 | Google Chrome 158.0.8127.37, `--headless=new` |
| CPU / GPU | Intel Core i5-12400 (논리 12) / Intel UHD Graphics 730 |
| OS | Windows 11 Pro 10.0.26300 |
| 런타임 | `onnxruntime-web` 1.31.1 (버전 고정, `ort.all.min.mjs`) |
| 격리 | COOP `same-origin` + COEP `require-corp`, `crossOriginIsolated = true` |
| 모델 | `leaftrace_unet.onnx` FP32, 14,446,537 B, sha256 `781c8226…110ac` |
| 기준값 | Python `onnxruntime` 1.32.0, CPU, intra-op 1스레드 |

하네스는 저장소 밖 `D:/LeafTrace_work/phase5/web_bench/`에 두었다(`serve.mjs`, `bench.html`, `bench.mjs`, `run.mjs`, `make_ref.py`, `make_report.mjs`).

## 3. 방법

1. `make_ref.py`가 합성 입력 4장(잎 그림 2장, 노이즈, 그라디언트)을 만들고 Python 기준 logits를 저장한다. 데이터셋 파일은 읽지 않았다.
2. `run.mjs`가 서버를 띄우고, 조합마다 새 프로필로 헤드리스 Chrome을 실행한다. 페이지가 결과 JSON을 `/result`로 보낸다.
3. 페이지 안 순서: 모델 fetch → `InferenceSession.create` 시간 → 4장 정합성 비교 → 워밍업 10회 → `session.run` 50회 → 전처리+추론+argmax 전체 루프(워밍업 10 + 측정 50).
4. 같은 절차를 두 번(run1, run2) 돌렸다.

## 4. 결과

단위 ms. 괄호 앞은 run1, 뒤는 run2.

| 조합 | create | run P50 | run P95 | run 평균 | 전체 P50 | 전체 P95 |
|---|---|---|---|---|---|---|
| A wasm 1스레드 | 646 / 847 | 148.6 / 184.2 | 160.9 / 219.9 | 150.3 / 188.2 | 148.4 / 163.3 | 159.8 / 222.6 |
| B wasm 4스레드 | 698 / 787 | 57.4 / 73.4 | 67.1 / 86.9 | 57.3 / 74.0 | 54.8 / 75.2 | 67.7 / 82.4 |
| B wasm 6스레드 | 731 / 824 | 50.4 / 55.3 | 55.4 / 66.2 | 49.5 / 56.5 | 53.0 / 52.4 | 56.0 / 55.3 |
| C WebGPU | 858 / 1209 | 69.4 / 76.5 | 77.4 / 100.7 | 69.9 / 79.8 | 70.4 / 78.8 | 77.8 / 103.6 |

전처리는 약 0.5~0.75 ms, argmax는 약 0.2~0.3 ms(P50)로 전체 시간에서 차지하는 몫이 작다.

정합성(두 run 동일):

| 조합 | max_abs_diff | argmax 일치율(최소) |
|---|---|---|
| A wasm 1스레드 | 4.01e-5 | 1.0 |
| B wasm 4/6스레드 | 3.58e-5 | 1.0 |
| C WebGPU | 4.39e-5 | 1.0 |

참고: 같은 PC에서 Python `onnxruntime` CPU 1스레드 run P50은 46.2 ms(30회)였다.

## 5. 읽을 때 주의할 점

- 측정 중 같은 PC에서 다른 작업이 돌고 있었다. 배경 부하를 통제하지 않았고, run2가 run1보다 전반적으로 느렸다. 절대값보다 조합 간 순서를 보는 편이 맞다.
- "전체" 루프와 "run" 루프는 따로 돌렸다. 그래서 몇몇 칸은 전체 P50이 run P50보다 조금 작게 나온다(측정 잡음).
- WebGPU 출력은 매번 CPU로 내려받는 기본 설정이다. GPU 버퍼에 그대로 두는 방식은 재지 않았다.
- 합성 입력이라 분할 품질은 판단하지 않았다. 여기서는 속도와 Python 대비 수치 일치만 본다.
- 내장 GPU 한 종류에서만 측정했다. 외장 GPU나 다른 브라우저(Edge, Firefox, Safari)는 미확인이다.

## 6. 직접 다시 재는 법

헤드리스 자동 측정(네 조합, 결과는 `results/`):

```
cd D:/LeafTrace_work/phase5/web_bench && node run.mjs
```

일반 Chrome 창에서 WebGPU를 한 번 재려면 서버를 띄운 뒤 주소를 연다:

```
cd D:/LeafTrace_work/phase5/web_bench && node serve.mjs 8765
```

브라우저에서 `http://localhost:8765/?ep=webgpu&threads=4&tag=C_manual`을 열면 결과가 `results/C_manual.json`에 저장된다.
