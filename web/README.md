# LeafTrace 웹 애플리케이션

토마토 단일 잎 사진 한 장 또는 여러 장에서 잎과 병반 영역을 분리하고, 잎 면적 대비 병반 면적 비율(%)과 촬영 품질(QC) 9종을 브라우저 내부에서 계측·기록하는 비진단 웹 애플리케이션입니다(`NON_DIAGNOSTIC_V1`).

> 이 애플리케이션은 정량 측정·기록 목적의 비진단 도구이며, 병명을 알려 주거나 방제 방법을 권하지 않습니다. 모든 이미지 디코드와 신경망 추론은 브라우저 내부에서만 실행되며 외부 서버로 사진을 전송하지 않습니다.

- **프로덕션 주소**: [`https://leaftrace-web.leaftrace.workers.dev`](https://leaftrace-web.leaftrace.workers.dev)
- **배포 기록(2026-12-16 기준)**: Cloudflare Workers 배포 버전 ID `7de2e8d9-e53d-42a8-aacf-ab4655362b74`, 서비스 워커 캐시 버전 `dd3ebe0830ed8571`. 서비스 워커 버전은 빌드 출력 파일 내용으로 계산되므로 로컬 빌드에서는 달라질 수 있다.
- **배포 모델 고정 해시**: C3 U-Net ONNX `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149` (14.4 MB, 256×256 입력 3클래스). `build.mjs`와 브라우저가 `public/config.json`의 `modelSha256`과 대조하며, 다르면 빌드 또는 로드가 중단된다.
- **Rust WASM 코어 해시**: 빌드 시 `--wasm`으로 넣은 `lt_core.wasm`의 SHA-256을 `dist/config.json`의 `coreWasmSha256`에 기록하고, 브라우저는 받은 WASM 해시를 그 기록값과 대조한다. 2026-12-16 배포 기록의 기준 해시는 `ada2db7538f69853ba071bf4f3263a7ce421abadbdfb33446846f2e30ebf2046`이며, 빌드 결과 `dist/wasm/lt_core.wasm`·`dist/config.json`과 별도로 대조한다.

---

## 처리 파이프라인

1. **비동기 디코드 및 축소 (`decode_worker.js`, `decode_client.js`, `image.js`)**: EXIF 방향을 적용해 디코드하고(ICC 색 변환 없음), 정수 면적 누적합(`resizeAreaInt`)으로 긴 변 1024 px 이하 작업 해상도로 축소한 RGB 버퍼를 Transferable로 메인 스레드에 전달합니다.
2. **전처리 (`pipeline.js`)**: `SPEC-unet-preprocess.md` 규격에 맞춰 256×256 레터박스 패딩과 ImageNet 평균·표준편차 정규화를 수행합니다.
3. **브라우저 내 추론 (`engine.js`, `rule_engine.js`)**: `onnxruntime-web` 1.31.1 WASM 백엔드(다중 스레드, 모델 SHA-256 무결성 검증)로 U-Net을 실행합니다. 모델을 불러오지 못하면 Rust WASM 규칙 엔진이 준비된 환경에서 사용자가 모델 없이 규칙 엔진(`lt_analyze`, `wasm_rule`)으로 계측하는 방식을 선택할 수 있습니다. 자동으로 전환하지 않습니다.
4. **0화소 정합 후처리 (`postprocess.js`, `core_wasm.js`, `pipeline.js`)**: 기본 경로는 Rust WASM 코어(`lt_unet_post`, `wasm_unet`)가 float32 softmax·이중선형 크롭 확대·이중 임계 히스테리시스·정량·QC 9종·32열 레코드를 계산합니다. JS 후처리(`pipeline.js`)는 Rust·Python과 동일한 float32 연산 순서를 적용해 실사진 95장 기준 마스크·면적비 0화소 일치를 보장합니다. 단 JS 후처리(`?post=js`)는 QC 9종을 계산하지 않아 `qc_flags`가 공백이며, Python ↔ Rust WASM은 QC 9종을 포함한 결정적 32열 레코드 차이 0건입니다(근거: `docs/evidence/phase5/2026-12-16_c3_parity.json`).
5. **안전 게이트 및 Smart Triage (`gate.js`, `triage.js`)**: 게이트 검사 후 다건 배치 항목을 `auto`(자동 확정) · `review`(검토 필요) · `retake`(재촬영 권고) 3단으로 자동 분류합니다.
6. **시각화 및 다중 내보내기 (`overlay.js`, `sensitivity.js`, `record.js`, `report.js`)**: 겹쳐 보기·분할 비교·영역만 보기·X-Ray 확률 히트맵과 256-bin 1패스 민감도 곡선을 렌더링하며, 32열 CSV(UTF-8, 수식 인젝션 방어)·TSV 클립보드 복사·JSONL·주석 포함 PNG·A4 인쇄 리포트를 생성합니다.
7. **오프라인 캐시 및 안전한 갱신 (`sw.js`, `main.js`)**: 첫 로드 이후 오프라인에서도 동작하며, 새 버전 감지 시 계측·결과 화면이 열려 있으면 상단 업데이트 배너(`#swUpdate`)를 표시해 작업을 보호하고 유휴 상태에서만 자동 갱신합니다. `?nosw` 쿼리 접속 시 기존 서비스 워커를 해제하고 캐시를 우회합니다.

---

## 핵심 기능

- **단건·다건 배치·합성 샘플**: 파일 선택·드래그 앤 드롭(최대 50장 순차 큐, Smart Triage 필터 및 일괄 32열 CSV/요약 인쇄), 내장 결정적 합성 샘플(`sample.js`)을 지원합니다.
- **3단 워크스테이션 & 반응형 UI**:
  - **고정 1600px 스테이지 · 균일 스케일**: 전체 앱을 1600px 고정 스테이지로 렌더링해 창 크기·브라우저 배율과 무관하게 통째로 균일 확대·축소한다(재배치 없음). `#result`는 내부 스크롤 없이 한 화면에 들어가게 압축한다. 확대 버튼·Ctrl+휠은 분석 뷰가 아닌 전체 화면 배율(50~300%)을 조절한다.
  - **모바일 375~390 px 대응**: 중복 하단 액션 버튼·빈 이력 섹션 자동 숨김 및 결과 화면 자동 스크롤. 레이아웃 시험은 320·360·390 px, E2E 모바일은 375 px 뷰포트를 사용한다.
  - **분석 뷰 인터랙션**: `#xrayBar`는 스테이지 안에 떠 있고, 최근 계측 8건 메타데이터 이력(`history.js`), 보기 설정(`prefs.js`)·테마(`theme.js`, 라이트/다크/시스템) 저장(이미지 픽셀·결과 수치 비저장).
- **12MP 대용량 성능 최적화**: Worker 오프로드 디코드, 256-bin 1패스 히스토그램 기반 `sensitivityCurve`, `#view` 캔버스 재사용 썸네일 생성, 단계 간 `nextTask()` 이벤트 루프 양보로 메인 스레드 Long Task를 억제합니다.
- **보안 정책 (`public/_headers`, `config.js`)**: `COOP: same-origin`, `COEP: require-corp`, `CORP: same-origin`, `CSP: connect-src 'self'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`를 적용하며, 쿼리 파라미터 URL은 동일 출처 경로만 허용합니다.

---

## 모듈 구조 (`web/src/` · `web/public/` · `web/scripts/` 전체)

### `web/src/` (25개 모듈)

| 파일 | 역할 |
|---|---|
| `analyze.js` | 단건 사진 측정 오케스트레이터(추론·후처리·게이트 주입 구조) |
| `batch.js` | 최대 50장 순차 배치 큐, Smart Triage 필터·정렬, 일괄 32열 CSV 데이터 구성 |
| `config.js` | `DEFAULT_CONFIG` ← `config.json` ← 동일 출처 URL 쿼리 병합, 스레드 수 결정 |
| `core_wasm.js` | Rust 코어 `lt_core.wasm` 로더, SHA-256 검증 및 `lt_unet_post` 어댑터 |
| `decode_client.js` | Web Worker 디코드 클라이언트(미지원·오류 시 메인 스레드 자동 전환) |
| `decode_worker.js` | 백그라운드 이미지 디코드·`resizeAreaInt` 축소 및 Transferable 반환 |
| `engine.js` | `onnxruntime-web` WASM 세션 초기화, 모델 SHA-256 검증 및 추론 실행 |
| `gate.js` | 추론 후 안전 게이트 인터페이스 및 기본 통과 어댑터 |
| `gauge.js` | 면적 구간(`G0`~`G4`) 선형 게이지 좌표 계산 |
| `history.js` | 최근 계측 최대 8건을 세션 메모리에 유지(썸네일·메타데이터·수치·작업 RGB·마스크; `localStorage`에는 RGB 미저장) |
| `image.js` | EXIF 방향 반영 sRGB 8비트 디코드(`colorSpaceConversion: 'none'`) |
| `main.js` | DOM 이벤트 바인딩, `swUpdate` 배너·`?nosw` 제어, PNG 저장, 12MP 양보 스케줄링 |
| `overlay.js` | 잎·병반·X-Ray 확률 히트맵 오버레이 RGBA 버퍼 생성 |
| `pipeline.js` | Python·Rust와 0화소 일치하는 순수 JS 전처리·후처리·정량 파이프라인 |
| `postprocess.js` | `wasm_unet`(`core_wasm.js`) / `js`(`pipeline.js`) 후처리 라우터 |
| `prefs.js` | `localStorage` 보기 설정(모드·불투명도·윤곽선) 저장 및 복원 |
| `qc_text.js` | QC 9종 코드의 사용자 안내 문구 및 수준(`warn`/`exclude`/`note`/`na`) 매핑 |
| `record.js` | 32열 정본 CSV·TSV·JSONL 직렬화, 수식 인젝션 방어, `NON_DIAGNOSTIC_V1` 문구 |
| `report.js` | 단건 A4 인쇄 리포트(`buildReportModel`) 및 다건 요약 인쇄 DOM 렌더러 |
| `rule_engine.js` | 모델을 불러오지 못했을 때 사용자가 선택하는 `lt_core.wasm` 규칙 엔진(`lt_analyze`, `wasm_rule`) 어댑터 |
| `sample.js` | 결정적 시드 기반 내장 합성 토마토 잎 샘플 생성기 |
| `sensitivity.js` | 256-bin 1패스 히스토그램 기반 X-Ray 기준 확률별 면적비 민감도 곡선 계산 |
| `theme.js` | 라이트/다크/시스템(`auto`) 테마 전환 및 `localStorage` 저장 |
| `triage.js` | Smart Triage 3단 분류(`triageItem`, `triageCounts`, `triage_v0_c3oof95`) |
| `zoom.js` | 분석 뷰 확대·이동 변환 행렬 계산 및 경계 클램핑 |

### `web/public/` (8개 정적·템플릿 파일)

| 파일 | 역할 |
|---|---|
| `index.html` | 3단 워크스테이션 마크업, `#swUpdate` 배너, `#helpPop` 모델 고지, 인쇄 컨테이너 |
| `app.css` | 고정 스테이지(1600px)·균일 스케일, 결과 패널 한 화면 압축, `@media print`, 다크 모드 스타일 |
| `tokens.css` | 색상·타이포그래피·간격·고대비 디자인 토큰 |
| `config.json` | 기본 설정 및 고정 모델 해시(`16c7e39e…`) 핀 정의 |
| `sw.js` | 빌드 해시(`dd3ebe0830ed8571`) 프리캐시, `?nosw` 바이패스, 구버전 캐시 정리 |
| `_headers` | Cloudflare Workers 보안 헤더(COOP/COEP/CORP/CSP), `/ort/*` immutable, `/sw.js` no-cache |
| `manifest.webmanifest` | PWA 매니페스트(앱 이름, 아이콘, `standalone` 표시 모드) |
| `icon.svg` | 앱 및 PWA 벡터 아이콘 |

### `web/scripts/` (4개 빌드·검증 스크립트)

| 파일 | 역할 |
|---|---|
| `build.mjs` | `dist/` 번들 생성, `--model` / `--wasm` 해시 핀 검증, `sw.js` 프리캐시·`SHA256SUMS.txt` 생성 |
| `serve.mjs` | `public/_headers`와 동일한 보안 헤더를 적용하는 로컬 정적 미리보기 서버(`127.0.0.1:8788`) |
| `e2e.mjs` | 헤드리스 Chromium/Edge E2E 검증(오프라인·모바일·배치·모델 미로드 시 규칙 엔진 선택·12MP Long Task 측정) |
| `parity_cli.mjs` | `tests/test_web_parity.py`가 호출하는 Python ↔ JS 정합성 대조 CLI |

- **루트 설정 및 테스트**: `wrangler.jsonc`(Cloudflare Workers 자산 설정), `package.json`, `eslint.config.js`, 단위 테스트 14개 모듈(`web/test/*.test.mjs`) 및 비진단 금지어 공용 검사기(`web/test/nondiag_words.mjs`).

---

## 빌드 · 실행 · 배포 · 검증

### 지원 URL 쿼리 파라미터

| 파라미터 | 동작 |
|---|---|
| `?model=./경로.onnx` | 같은 출처 상대 경로의 실험용 ONNX 모델 로드(`modelSha256` 고정 검증 해제, 정식 배포에는 사용하지 않음) |
| `?threads=N` | ORT WASM 스레드 수 지정(`1~16`, 기본 `0` = `min(코어 수, 6)`) |
| `?post=wasm` / `?post=js` | 후처리 경로 선택(기본 `wasm`, 빌드 시 `--wasm` 미지정이면 `js`) |
| `?nosw` | 서비스 워커 등록 해제 및 프리캐시 우회 |

### 빌드 · 로컬 실행 · Cloudflare 배포

```powershell
Set-Location web
npm ci

# 프로덕션 번들 빌드 (고정 모델 C3 16c7e39e + Rust WASM 코어 ada2db75)
node scripts/build.mjs --model <leaftrace_unet.onnx 경로> --wasm <lt_core.wasm 경로>
# 실험 모델 테스트 시 --allow-other-model 추가

# 로컬 보안 헤더 포함 미리보기 (http://127.0.0.1:8788/)
npm run serve

# Cloudflare Workers 프로덕션 배포 (wrangler.jsonc 기준)
npx wrangler deploy
```

### 린트 · 단위 · 대조 · E2E 검증

```powershell
# ESLint 및 Node 단위 테스트 (14개 테스트 파일)
Set-Location web
npm run lint
npm test

# Python ↔ JS ↔ Rust WASM 0화소 대조 테스트
Set-Location ..
$env:LT_CORE_WASM = "<lt_core.wasm 경로>"
uv run pytest tests/test_web_parity.py -v

# Playwright 기반 E2E 및 12MP Long Task 점검 (저장소 외부 Playwright 필요)
Set-Location web
node scripts/e2e.mjs <사진 경로> --offline --freeze <고해상도 12MP 사진>
```

---

## 동작 환경 및 제약

- **브라우저 요구 사항**: ES Modules, WebAssembly SIMD/Threads(`SharedArrayBuffer`), Web Worker, Canvas 2D를 지원하는 최신 데스크톱·모바일 브라우저가 필요합니다. COOP/COEP 격리가 비활성인 환경에서는 자동으로 단일 스레드 WASM으로 동작합니다.
- **실행 모드별 출력 범위**:
  - `wasm_unet` (프로덕션 기본): U-Net 추론 + `lt_core.wasm` 후처리 + QC 9종 + 32열 정본 레코드 전체 생성.
  - `?post=js`: Python/Rust와 0화소 일치하는 JS 후처리를 수행하며, QC 9종은 비활성화(`qc_flags` 공백, `extra_json.qc_flags_available: false`)됩니다.
  - `wasm_rule` (모델 로드 불가 시 사용자가 선택): `lt_core.wasm` 규칙 엔진으로 32열 레코드와 QC 9종을 생성하며, 확률 히트맵(X-Ray·민감도 곡선·평균 확신도)은 제공하지 않습니다.
- **색상 및 디코드 특성**: Python 정본과 동일하게 EXIF 회전만 반영하고 ICC 색 변환은 생략(`colorSpaceConversion: 'none'`)합니다. 브라우저별 JPEG 디코더 구현이나 지문 방지(canvas noise) 설정에 따라 최하위 화소 경계에서 미세한 차이가 발생할 수 있습니다.
- **정적 자산 제약**: `*.onnx`, `*.wasm` 바이너리는 Git에 커밋하지 않으며, Cloudflare Workers 정적 자산 제한에 따라 단일 파일 크기는 25 MiB 이하로 유지합니다.

---

## 라이선스 및 서드파티 고지

웹 앱 내 도움말 팝업(`#helpPop`)과 루트 [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)에 아래 서드파티 라이선스를 고지합니다.

- **MobileNetV3-Small (`tu-tf_mobilenetv3_small_100`)**: `timm` (Apache License 2.0) / `segmentation-models-pytorch` (MIT License) 기반 U-Net 인코더 백본.
- **ONNX Runtime Web (`onnxruntime-web` 1.31.1)**: Microsoft Corporation, MIT License.

## 배포 전 빌드·대조 절차 (필수)

프로덕션 빌드는 **JS-only가 아니다**. `--model`과 `--wasm`을 모두 줘야 한다:

```
node scripts/build.mjs --model <C3 model.onnx 경로> --wasm <lt_core.wasm 경로>
```

- 모델 해시가 `public/config.json`의 고정값(`16c7e39e…`)과 다르면 빌드가 중단된다. 실험 모델은 `--allow-other-model`이 필요하며 프로덕션에 쓰지 않는다.
- `build.mjs`는 `--wasm` 파일의 해시를 `dist/config.json`의 `coreWasmSha256`에 기록할 뿐, 배포 기록 해시와의 일치를 강제하지 않는다. 빌드 후 `dist/wasm/lt_core.wasm`의 SHA-256과 `dist/config.json`의 `coreWasmSha256`을 각각 계산해 2026-12-16 배포 기록의 기준 해시(`ada2db75…`)와 대조한다. 다르면 Rust 툴체인·소스·입력 파일을 확인하고 기대값을 임의로 고치지 않는다.
- 빌드 후 `dist/SHA256SUMS.txt`와 `dist/config.json`의 `modelSha256`·`wasmModuleUrl`·`coreWasmSha256`을 대조하고, 서비스 워커 버전(`sw.js` 캐시 이름)이 빌드 결과에 반영되었는지 확인한다.
- `wrangler deploy` 후 `https://leaftrace-web.leaftrace.workers.dev`에서 배지(준비됨·wasm 스레드·온라인)와 계측 1건을 확인한다. 배포·push는 사전 승인된 배포 절차에 따라 실행한다.
