# ADR-009: 웹 배포 호스팅을 Cloudflare 정적 자산으로 정한다

- 날짜: 2026-12-05
- 상태: 확정
- 모델 이력 표기: 이 문서의 55.4 ms는 2026-12-04 사전 실측 모델 `781c8226…` 기준이며, 현행 C3 추론 단독 P95는 56.1 ms(ADR-015)다.
- 근거 폴더: `docs/evidence/phase5/2026-12-05_cloudflare_deploy/`
- 이전 기록: `docs/evidence/phase5/2026-12-04_preflight/web_bench_report.md` (브라우저 추론 속도 사전 실측)

## 1. 결정

웹앱은 Cloudflare Workers 정적 자산(무료 플랜)으로 배포하고, `_headers` 파일로 아래 헤더를 모든 경로에 붙인다.

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: same-origin
```

`onnxruntime-web`은 CPU wasm 전용 빌드(`ort.wasm.min.mjs`)를 쓴다.

## 2. 배경

사전 실측(추론 단독, 모델 `781c8226…`, 6스레드)에서 1스레드 wasm은 P95 `160.9 ms`로 웹 KPI(≤ 150 ms)를 넘지 못했고, 다중 스레드 wasm(6스레드 P95 `55.4 ms`, 추론 단독)만 통과했다. 브라우저는 페이지가 교차 출처 격리(`crossOriginIsolated`) 상태일 때만 `SharedArrayBuffer`를 열어 주고, 그래야 wasm 스레드가 켜진다. 격리는 서버 응답 헤더 COOP/COEP로만 켤 수 있다. 그래서 호스팅이 이 헤더를 지정할 수 있는지가 KPI를 좌우한다.

## 3. 비교한 대안

| 항목 | GitHub Pages | Cloudflare | Vercel Hobby |
|---|---|---|---|
| COOP/COEP 직접 지정 | 불가 | `_headers` 파일 | `vercel.json` |
| 우회책 | `coi-serviceworker` (첫 방문 새로고침 1회, 동작하지 않는다는 보고 있음) | 필요 없음 | 필요 없음 |
| 파일 1개 크기 | 100 MB | 25 MiB | 문제 없음 |
| 모델 배포 | 저장소에 `*.onnx`·5 MB 초과 파일을 넣을 수 없어 별도 단계 필요 | 로컬 폴더를 그대로 업로드 | 로컬 업로드 가능 |
| 비용·조건 | 무료 | 무료, 정적 요청 무료 | 무료, 개인·비상업 한정, 한도 초과 시 30일 정지 |

- GitHub Pages: 커스텀 헤더 요청이 2023년부터 열려 있으나 지원 일정이 없다. 서비스 워커 우회는 측정 조건(실제 헤더)과 달라 P95 근거로 쓰기 어렵다. 반려.
- Vercel Hobby: 기술적으로 가능하지만 사용 조건이 좁다. 반려.
- Cloudflare: 25 MiB 제한 때문에 WebGPU용 wasm(29.5 MB)을 같이 올릴 수 없다. 사전 실측상 wasm 다중 스레드가 WebGPU보다 빨랐으므로 감수한다.

## 4. 검증 결과

실제 배포 주소에서 `crossOriginIsolated = true`, 추론 P95 4스레드 `48.7 / 72.0 ms`, 6스레드 `67.7 / 53.9 ms`로 KPI를 통과했다. 헤더가 없는 서버에서는 격리가 꺼지고 P95 `260.3 ms`(로컬 4코어 가상 머신)로 떨어졌다. Python 대비 최대 절대오차 4.0e-5 이하, argmax 일치율 1.0. 자세한 수치는 근거 폴더의 보고서를 본다.

## 5. 남은 일과 조건

- Phase 7 웹앱도 같은 `_headers` 구성으로 배포한다. 외부 출처 리소스(CDN 폰트·스크립트 등)를 쓰면 COEP에 막히므로 같은 출처에 두거나 CORP/CORS 헤더가 있는 것만 쓴다.
- WebGPU가 필요해지면 `jsep` wasm을 R2 같은 별도 저장소에 `Cross-Origin-Resource-Policy: cross-origin`으로 두고 `ort.env.wasm.wasmPaths`로 가리킨다(미검증).
- 4스레드와 6스레드의 우열은 미확정. 기본값은 `min(navigator.hardwareConcurrency, 6)`으로 두고 실제 기기에서 다시 잰다.
- 다른 브라우저(Edge, Firefox, Safari)와 모바일은 미확인.
