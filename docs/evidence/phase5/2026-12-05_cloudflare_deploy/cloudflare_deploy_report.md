# 웹 배포 호스팅 실측: Cloudflare 정적 자산 + COOP/COEP (Phase 5)

날짜: 2026-12-05
결정 기록: `docs/DECISIONS/ADR-008-phase5-web-hosting-cloudflare.md`

## 1. 결론

- Cloudflare Workers 정적 자산(무료 플랜)에 `_headers` 파일 하나로 COOP/COEP를 붙여 배포했고, 배포 주소에서 `crossOriginIsolated = true`가 나왔다.
- 실제 배포 주소에서 잰 추론 P95는 4스레드 `48.7 / 72.0 ms`, 6스레드 `67.7 / 53.9 ms`로 웹 KPI(P95 ≤ 150 ms)를 넘겼다. 1스레드는 `157.5 / 210.3 ms`로 기준을 넘지 못했다.
- 헤더가 없는 서버에서 같은 페이지를 열면 격리가 꺼지고(`crossOriginIsolated = false`) 4스레드를 요청해도 1스레드 속도(P95 `260.3 ms`)로 떨어졌다. 격리 헤더는 KPI 통과의 필수 조건이다.
- Python `onnxruntime` 대비 최대 절대오차 4.0e-5 이하, argmax 일치율 1.0(모든 회차).

## 2. 배포 구성

| 항목 | 값 |
|---|---|
| 호스팅 | Cloudflare Workers 정적 자산, 무료 플랜, 서버 코드 없음 |
| 주소 | `https://leaftrace-web-bench.leaftrace.workers.dev` |
| 헤더 설정 | `config/_headers.txt` (배포 시 파일명은 `_headers`) |
| wrangler 설정 | `config/wrangler.jsonc` |
| 런타임 | `onnxruntime-web` 1.31.1, `ort.wasm.min.mjs` (CPU wasm 전용 빌드) |
| 모델 | `leaftrace_unet.onnx` FP32, 14,446,537 B, sha256 `781c8226…9110ac` |
| 페이지 | 2026-12-04 사전 실측 하네스(`bench.html`/`bench.mjs`)와 같은 절차. 런타임 경로와 결과 전달 방식만 바꿈 |

배포 폴더는 저장소 밖 `<LEAFTRACE_WORK>/phase5/cf_deploy/`에 두었다. 모델과 wasm은 git에 넣지 않고 `wrangler deploy`로 로컬 폴더를 그대로 올린다.

### wasm 파일 크기와 25 MiB 제한

Cloudflare는 정적 파일 1개당 25 MiB(26,214,400 B)까지 받는다. `onnxruntime-web` 1.31.1 패키지의 wasm 크기:

| 파일 | 크기(B) | 25 MiB 이내 |
|---|---|---|
| `ort-wasm-simd-threaded.wasm` | 14,848,852 | 예 |
| `ort-wasm-simd-threaded.jspi.wasm` | 17,920,659 | 예 |
| `ort-wasm-simd-threaded.asyncify.wasm` | 28,747,738 | 아니오 |
| `ort-wasm-simd-threaded.jsep.wasm` (WebGPU) | 29,520,971 | 아니오 |

그래서 WebGPU까지 묶은 `ort.all.min.mjs` 대신 CPU 전용 `ort.wasm.min.mjs`를 쓴다. 사전 실측에서 가장 빨랐던 조합이 wasm 다중 스레드였으므로 속도 손해는 없다.

확인 명령: `npm pack onnxruntime-web@1.31.1 && tar xzf onnxruntime-web-1.31.1.tgz && ls -l package/dist/*.wasm`

## 3. 결과

### 3-1. 실제 배포 주소 (`results/deployed_summary.json`)

Chrome 헤드리스, 논리 12코어 데스크톱. 단위 ms, 괄호 앞은 1회차, 뒤는 2회차.

| 스레드 | run P50 | run P95 | 전체 P95 | KPI(≤150) |
|---|---|---|---|---|
| 1 | 155.5 / 179.5 | 157.5 / 210.3 | 158.9 / 194.0 | 미달 |
| 4 | 43.6 / 66.7 | 48.7 / 72.0 | 49.8 / 71.1 | 통과 |
| 6 | 49.2 / 50.4 | 67.7 / 53.9 | 55.9 / 55.2 | 통과 |

헤더 확인: `/`와 `/ort/ort-wasm-simd-threaded.wasm` 모두 COOP `same-origin`, COEP `require-corp`, CORP `same-origin`, `nosniff`. wasm은 `Content-Type: application/wasm`, `Cache-Control: public, max-age=31536000, immutable`.

### 3-2. 로컬 재현 (`results/local_*.json`)

배포 전에 `wrangler dev`(Cloudflare 정적 자산 로컬 재현)로 같은 `_headers`를 적용하고 헤드리스 Chromium으로 쟀다. 리눅스 4코어 가상 머신이라 절대값은 데스크톱보다 느리다.

| 조건 | 스레드 | run P95 (1회 / 2회) | crossOriginIsolated |
|---|---|---|---|
| `_headers` 적용 | 1 | 233.9 / 255.3 | true |
| `_headers` 적용 | 2 | 143.4 / 129.8 | true |
| `_headers` 적용 | 4 | 83.2 / 80.0 | true |
| 헤더 없는 서버 | 4 요청 | 260.3 | **false** |

## 4. 읽을 때 주의할 점

- 4스레드와 6스레드의 차이는 회차 간 흔들림 안에 있어 우열을 정할 수 없다. 1스레드 대비 다중 스레드 이득은 모든 회차에서 분명하다.
- 배경 부하를 통제하지 않았다. 절대값보다 조건 간 순서를 보는 편이 맞다.
- 합성 입력 4장으로 속도와 수치 일치만 본다. 분할 품질은 판단하지 않는다.
- Chrome에서만 쟀다. Edge, Firefox, Safari와 모바일 기기는 미확인이다.
- 실제 배포 결과 원본 JSON은 저장소 밖에 두고, 여기에는 요약(`deployed_summary.json`)만 옮겼다.

## 5. 다시 재는 법

배포 폴더(`<LEAFTRACE_WORK>/phase5/cf_deploy/`)에서:

```
npx wrangler deploy
node measure.mjs https://leaftrace-web-bench.leaftrace.workers.dev 2 1,4,6
```

로컬 재현:

```
npx wrangler dev --port 8787
node run.cjs http://127.0.0.1:8787 out.json
```

브라우저 콘솔에서 `self.crossOriginIsolated`가 `true`인지 먼저 본다.
