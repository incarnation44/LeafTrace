# 웹 데모를 실무용 계측 화면으로 올리는 설계

> 이 문서는 2026-12-09 작성 당시의 설계 기준입니다. 여기 적힌 모델 해시와 `[미측정]` 상태는 역사적 기록이며, 현행 배포 모델과 사양은 [ADR-015](../DECISIONS/ADR-015-web-model-c3.md)를 따릅니다.

- 날짜: 2026-12-09
- 상태: 설계 확정, M1~M4 구현 완료(2026-12-09)
- 기준: main `2f64871`, 배포 모델 저장소 밖 작업 폴더의 `r0s27_leaftrace_unet.onnx`(SHA-256 `204221627ed41092c3ddc05d6b8c7dbfc7d653dc7c3d535a92b4f0bf0d5531e5`, 입력 256)
- 정본: `src/leaftrace/constants.py`, `profiles/tomato_v1.json`, `docs/plans/web-rust-contract.md`, `docs/DECISIONS/SPEC-unet-preprocess.md`, `src/leaftrace/record/csv_io.py`·`schema.py`
- 범위 밖: 트랙 B(라벨링·재학습·새 모델). 새 모델이 있어야 나오는 수치는 `[미측정]`.

## 1. 현재 코드 진단

읽은 파일: `web/src/*.js`, `web/public/*`, `web/scripts/*.mjs`, `web/package.json`, `rust/lt_core/src/wasm_api.rs`·`lib.rs`·`qc.rs`·`quantify.rs`·`record.rs`·`cvlite.rs`, `rust/rust-toolchain.toml`, `src/leaftrace/constants.py`, `src/leaftrace/record/*`, `src/leaftrace/unet/ort_runner.py`(`_analyze_core`), `docs/plans/web-rust-contract.md`, `tests/test_web_parity.py`, `.github/workflows/ci.yml`.

| 항목 | 지금 상태 | 근거 |
|---|---|---|
| 추론 | ORT web 1.31.1, 격리 시 다중 스레드, 모델 SHA-256 검사 | `engine.js`, `config.js` |
| 전처리·디코딩·정량 | JS 구현, Python과 합성 logits 대조 통과 | `pipeline.js`, `test_web_parity.py`(op 9종) |
| 후처리 교체 지점 | 단계별 4함수 규격(`resizeAreaInt/preprocess/decode/quantify`), 기본 JS | `postprocess.js` |
| Rust 입구 | `lt_analyze`(규칙 엔진 전체), `lt_selfcheck`, `lt_int_area`만. U-Net 입구 없음 | `wasm_api.rs` |
| QC 9종 | 웹은 미계산, `qc_flags: null` | `record.js` |
| 기록 | 32열 중 일부만, `extra`가 객체(정본은 `extra_json` 문자열). CSV·JSONL 없음 | `record.js` `buildRecord` |
| 규칙 엔진 어댑터 | `web/src/rule_engine.js` 없음 | 파일 목록 |
| 디자인 토큰 | `app.css` 안에 섞여 있음. `tokens.css` 없음. 구간 색 G0~G4가 초록→빨강(적록 색각 이상 구분 어려움) | `app.css` 5~43행 |
| 화면 | 단건. 겹쳐/분할/영역만, X-Ray 슬라이더, 최근 8건, PNG·JSON 저장 | `main.js`, `index.html` |
| 배치·리포트·샘플·온보딩 | 없음 | - |
| E2E | `e2e.mjs`가 `window.__leaftrace`(`last`, `busy`) 계약으로 측정. Playwright는 저장소 의존성에 없음 | `e2e.mjs` 1~40행, `main.js:403` |

**갭 4가지**

1. QC 9종이 웹 결과에 없다(흐리거나 반사 심한 사진도 경고 없이 값이 나온다).
2. Rust 코어에 U-Net 후처리 입구(`lt_unet_post`)가 없어 계약서 계획이 미이행.
3. 기록이 32열 정본이 아니고 CSV·JSONL 내보내기가 없다(Python `read_csv` 라운드트립 불가).
4. 단건 데모 UI: 배치·인쇄 리포트·온보딩·모델 실패 복구·실기기 점검이 없다.

**CI 제약(ci.yml 확인)**

- `web` job: Node 22만, Rust 없음 → `npm run lint && npm test && npm run build`는 wasm 없이 통과해야 한다.
- `python-core` job: Rust 없음 → 새 wasm 대조 테스트는 `lt_core.wasm`이 없으면 `skip`해야 한다.
- `wasm-gate`: `vars.ENABLE_WASM=='1'` 또는 수동 실행일 때만. rustc 1.97.0 고정 + wasm32. 여기서 `run_port_checks`로 대조.

**노트북 도구 실측(2026-12-09)**

- 기본 rustc는 1.100이지만 `rust/rust-toolchain.toml`이 1.97.0 + wasm32를 고정하고, 1.97.0 툴체인에 wasm32 대상이 설치돼 있다 → `rust/` 안에서는 문제 없음.
- node v24.22.2, uv 0.12.17.
- Playwright: `web/` 의존성에는 없고 저장소 밖에서 `NODE_PATH`로 실행한다(2026-12-09 E2E 완료, 5절).

**덧붙인 위험**

- QC 기준값(`blur_laplacian_p01=788.29`, `bg_lab_std_p99=25.547`)은 규칙 엔진 보정 세트 기준. 현장 폰 사진에서 `BLUR`·`BG_NONUNIFORM` 발동률 `[미측정]`.
- 지금 실측 P95는 추론만이다(ADR-009: 배포 4스레드 48.7/72.0 ms). 1024² 작업 해상도의 Rust 후처리(Lab·라플라시안·연결 요소)를 더한 P95는 `[미측정]`.

## 2. UI/UX 설계 명세

**tokens.css(새 파일)**: `app.css` 5~43행 토큰을 옮기고 아래를 고정. `app.css`는 토큰을 참조만 한다.

- 간격 4px 단위(4/8/12/16/24/32). 버튼 높이 40px, 모바일 터치 대상 44px 이상.
- 글자 크기 12/14/16/20/28/40(40은 결과 숫자만), 숫자는 `tabular-nums`. 글꼴은 기존 시스템 글꼴 스택 그대로.
- 대비 WCAG AA(본문 4.5:1, 큰 글씨 3:1). 그라데이션·네온 그림자·장식 카드 없음. 그림자 1단계만.
- 구간 팔레트를 색각 이상 배려형으로 교체(명도 단계가 다른 청록→호박→자홍 계열) + 칸마다 `G0~G4` 글자.
- 상태 배지 4가지: 통과(✓), 주의(!), 해당 없음(–), 꺼짐(○, wasm 미로드). 색과 기호를 함께.
- 라이트/다크 두 벌, `prefers-color-scheme` + 수동 전환(기존 `theme.js` 유지).

**3단 워크스테이션**

| 영역 | 데스크톱(≥1024px) | 모바일(<768px) |
|---|---|---|
| ① 입력 | 왼쪽 열: 끌어다 놓기, 사진·폴더 고르기, 합성 샘플, 단건/배치 전환 | 맨 위 사진 고르기 버튼 + 접히는 입력 패널 |
| ② 분석 뷰 | 가운데: 원본/겹쳐/분할/영역만/X-Ray, 휠 줌·드래그 팬 | 전체 폭, 보기 전환은 아래 탭, 핀치 줌 |
| ③ 결과 | 오른쪽 열: 비율 카드, 구간, 범위, QC 9종 배지, 민감도, 내보내기 | 분석 뷰 아래로 쌓음 |
| 배치 표 | 하단 전체 폭(정렬·필터) | 카드 목록 |

**컴포넌트**: 빈 상태(한 줄 안내 + `사진 고르기`·`샘플로 해 보기`), 모델 받기 진행률 막대, 오프라인 띠, 오류 패널(원인 한 줄 + `다시 받기`), QC 배지 목록(주의 항목마다 재촬영 안내), 민감도 미니 그래프, 내보내기 묶음(CSV·JSONL·PNG), 인쇄 버튼.

**QC 배지 문구**

| 플래그 | 주의 문구 | 재촬영 안내 | 기록 표시 |
|---|---|---|---|
| BLUR | 초점이 흐립니다 | 잎에 초점, 흔들림 없이 | 주의 |
| OVEREXP | 밝게 날아간 부분이 많습니다 | 직사광선 피해 그늘에서 | 주의 |
| LOW_CHROMA | 색이 옅게 찍혔습니다 | 필터 끄고 자연광 | 주의 |
| SPECULAR | 반사광이 많습니다 | 각도 바꿔 반짝임 없애기 | 주의 |
| MULTI_LEAF | 잎이 여러 장 보입니다 | 잎 한 장만 | 제외 권장 |
| BG_NONUNIFORM | 배경이 고르지 않습니다 | 단색 종이 위 | 주의 |
| LEAF_TOUCHES_BORDER | 잎이 가장자리에 닿습니다 | 조금 멀리서 전체가 들어오게 | 제외 권장 |
| GRADE_AMBIG | 구간 경계 근처입니다 | 재촬영 불필요, 범위 함께 기록 | 참고 |
| GATE_ZEROED | 해당 없음(U-Net 경로) | - | - |

"제외 권장"은 화면·배치 표 표시만이다. 기록 값은 바꾸지 않는다(Python과 같음).

**모바일·인쇄·COEP 규칙**

- 360/768/1280px 세 폭에서 가로 스크롤 없음.
- `@media print`: 입력·버튼 숨김, A4 한 장(분석 일시, 프로필 버전·`params_hash`, 모델 SHA-256, 원본/오버레이 나란히, QC 9종, 32열 핵심 요약, `NON_DIAGNOSTIC_V1` 고지). 배치는 요약 표 + 행별 썸네일.
- 외부 CDN·폰트·아이콘 0. 아이콘은 인라인 SVG, 샘플은 코드로 그리는 합성 잎(파일 없음). `_headers` COOP/COEP 그대로.

## 3. M1~M4 기술 구조와 파일별 변경

### 3.1 `lt_unet_post` 계약(계약서 §2.2 그대로)

```
lt_unet_post(logits_ptr, in_h, in_w, work_rgb_ptr, w, h, meta_ptr, meta_len) -> i32
  안쪽: softmax → 쌍선형 확대(여백 캔버스로 올린 뒤 원본 위치만 자름, SPEC-unet-preprocess)
        → 3단 마스크 → quantify → Lab(det_lab) → 잎 덩어리 수·반사광 비율
        → compute_qc_flags(otsu_eta=0, gate_zeroed=false) → 32열 레코드(engine=wasm_unet)
  슬롯(항상 채움): 0 = 32열 레코드 JSON, 3 = 잎, 4 = lo, 5 = mid, 6 = hi(0/1 u8),
        7 = quantify JSON, 8 = QC JSON, 10 = 오류,
        11 = confidence(f32le, 화소별 최대 클래스 확률), 12 = lesionProb(f32le, 병반 클래스 확률)
```

- JS는 슬롯 3~6·11·12를 그대로 받아 `analyzeRgb`의 기존 반환 구조(`masks.{leaf, lo, mid, hi, confidence, lesionProb}`, `quant`, `timings`)를 채운다. wasm 경로에서 JS softmax·확대는 다시 돌리지 않는다. `lesionProb`는 화면 코드와 맞추려고 JS 경로와 같은 식(`round(clamp(p)·255)`)으로 u8로 바꾼다.
- meta JSON(호스트 → Rust): `model_sha`, `ort_infer_ms`, `preprocess_ms`, `decode_resize_ms`, `wasm_threads`, `cross_origin_isolated`, `ort_web_version`, `unet_input_hw`, `postprocess`와 기록용 `result_id`·`run_id`·`ts_utc`·`file_path`·`file_sha256`·`sample_id`·`leaf_id`·`condition`·`image_w`·`image_h`.
- `extra_json`(순서 고정): 기존 웹 항목 `grade_ambig`, `ort_infer_ms`, `decode_resize_ms`, `mean_confidence`, `model_sha16`, `postprocess`, `wasm_threads`, `cross_origin_isolated`, `ort_web_version`, `unet_input_hw` + `qc_flags_available: true` + Python U-Net과 같은 `profile_version`, `specular_ratio`, `multi_leaf_count`. `analyze_ms` = 전처리 + 추론 + Rust 후처리(Python과 같은 범위).

- 재사용: `qc.rs`(Python과 0차이, ADR-010), `quantify.rs`, `det_lab.rs`, `cvlite.rs`(연결 요소), `record.rs`·`profile.rs`(`params_hash`, `extra_json`).
- 새로 쓰는 것: Rust softmax·쌍선형 확대(`unet_post.rs`). cv2 float 경로와 ulp 차이가 날 수 있어 계약서 §2.4대로 **허용 범위를 테스트로 먼저 고정**: 마스크 불일치는 경계 화소만, 개수 상한을 사례별로 기록(값은 첫 실측 후 확정), QC 플래그·구간은 완전 일치, 비율 차이 상한도 같이 기록.
- 잎 미검출: 비율·구간 `null`(0 아님), `status=no_leaf`.

### 3.2 JS 폴백과 CI

- `postprocess.js` 규격을 계약서 §2.3대로 `analyzeUnet(logits, inH, inW, workRgb, w, h, meta) → { record, masks, qcFlags }` 하나로 줄인다. 기존 4함수는 JS 구현 안쪽으로.
- wasm 로드 성공: `qc_flags` 채움, `extra.qc_flags_available: true`.
- wasm 없음(CI `web` job, 로드 실패): JS 정량 + `qc_flags: null`, `extra.qc_flags_available: false`, `extra.qc_flags_missing`, 화면 "품질 점검 꺼짐" 배지, 내보내기·리포트에 "정본 아님" 표시.
- `build.mjs`: `--wasm <경로>`가 있을 때만 `dist/wasm/lt_core.wasm` + SHA-256을 `config.json`에 기록. 없으면 `postprocess: 'js'`로 빌드(지금 CI 그대로 통과).
- 모델 비종속: `config.json`의 `engine.inputHW`·`model_sha`는 `--model`에서 읽어 동적으로 채우는 현행 방식 유지.

### 3.3 32열 CSV·JSONL 라운드트립

- 레코드는 `constants.py COLS` 순서 32열 전부. `result_id` 16자리 무작위, `run_id` 배치당 하나, `sample_id`·`leaf_id`·`condition`은 입력(기본값 정본 따름), `px_per_cm` `null`, `extra_json` 문자열, `file_path`는 파일명만(절대 경로 금지 규칙).
- CSV: UTF-8 BOM 없음, 머리줄 = `COLS`, `None` → 빈칸, `=`·`+`·`-`·`@` 앞 작은따옴표(`csv_io._encode_cell(spreadsheet_safe=True)`와 같은 규칙), RFC 4180 따옴표 처리.
- 테스트: Node가 만든 CSV를 pytest에서 `read_csv` → `validate_record` 0오류. 작은따옴표는 Python도 되돌리지 않으므로, 엄밀 일치는 `spreadsheet_safe` 끈 파일로, 안전 모드 파일은 검증 통과 + 접두 처리 칸만 차이로 검사.

### 3.4 파일별 변경(최소 침습)

| 마일스톤 | 파일 | 변경 |
|---|---|---|
| M1 | `rust/lt_core/src/unet_post.rs`(새), `lib.rs`, `wasm_api.rs` | softmax·확대·U-Net 단계 묶음, `lt_unet_post` 추가. `lt_analyze` 불변 |
| M1 | `web/src/core_wasm.js`(새) | wasm 불러오기·메모리 복사·슬롯 읽기, 실패 시 `null` |
| M1 | `web/src/postprocess.js`, `record.js` | `analyzeUnet` 규격, 32열 레코드, CSV·JSONL 직렬화 |
| M1 | `web/scripts/parity_cli.mjs`, `build.mjs` | `unet_post`·`csv` op, `--wasm` 옵션 |
| M1 | `tests/test_web_parity.py` | `lt_unet_post`·QC 9종 Python 대조, CSV 라운드트립(wasm 없으면 skip). 기존 항목 불변 |
| M1 | `tools/phase5/run_port_checks` | wasm-gate에서 위 대조 포함 |
| M2 | `web/src/batch.js`(새) | 순차 큐, 취소·진행률, 사진마다 `ImageBitmap.close()`·캔버스 해제, 12MP 축소 유지, 축소본만 보관 |
| M2 | `web/src/gate.js`(새) | `gateAdapter` 규격(기본 통과). 비잎 문지기·CRC 자리 |
| M2 | `web/src/rule_engine.js`(새, 선택) | `lt_analyze` 어댑터. 모델 없거나 실패 시 규칙 엔진 측정 |
| M2 | `main.js` | 배치 표(정렬·필터·행 클릭), 민감도(기존 `thresholdLesionStats`), 재촬영 안내 |
| M3 | `web/public/tokens.css`(새), `app.css`, `index.html` | 토큰 분리, 3단 레이아웃, 온보딩·복구 UI, `@media print` |
| M3 | `web/src/report.js`, `web/src/sample.js`(새) | 인쇄 리포트, 합성 잎 생성 |
| M3 | `web/test/m3.test.mjs`(새) | `web/public`·`web/src` 금지어 검사 |
| M3 | `docs/plans/web-ui-spec.md`(새) | 2절 UI 규격 정리 |
| M4 | `web/scripts/e2e.mjs` | 오프라인·모바일·모델 실패·배치·P95 측정 추가. `window.__leaftrace` 기존 키 유지. Playwright는 저장소 밖 폴더에 두고 `NODE_PATH`(예: `<작업 폴더>/e2e_tools/node_modules`)로 찾는다. 못 찾으면 설치 위치 안내 후 종료 |
| 공통 | `web/README.md`, `web-rust-contract.md` | 상태 갱신 |

Python 정본 `src/leaftrace/core`는 고치지 않는다. 런타임 의존성은 `onnxruntime-web` 단독.

## 4. 완료 기준(DoD)과 테스트 계획

| 항목 | 기준 |
|---|---|
| Python | `uv run ruff check src tools tests` 0건, `QT_QPA_PLATFORM=offscreen uv run pytest` 전부 통과(기존 수 유지 + 새 항목) |
| 웹 | `cd web && npm run lint && npm test && npm run build` 통과(wasm 없이) |
| Rust | `cargo fmt --all -- --check`, clippy native·wasm32 `-D warnings`, `cargo test --locked` |
| 대조 | `uv run python -m tools.phase5.run_port_checks --work <작업 폴더>\port_checks_v2` 통과, `lt_unet_post` 허용 범위 내 + QC 플래그 완전 일치 |
| CSV | 웹 CSV가 `read_csv`·`validate_record` 0오류 |
| 비진단 | 금지어 테스트 0건(화면·리포트·내보내기) |
| 회귀 | 기존 `test_web_parity.py` 항목·`e2e.mjs` 계약 불변 |
| 브라우저 | 콘솔 오류 0, `crossOriginIsolated=true`, 스레드 >1, 오프라인 SW, 360/768/1280px, 모델 실패 복구, 배치 |
| 속도 | 단건 추론+후처리 P95 ≤ 150 ms(재현 명령 + 모델·입력 SHA-256 첨부). 작성 당시 `[미측정]` (현행 실측은 ADR-015) |
| 메모리 | 배치 처리 전후 힙 `[미측정]` → M4 실측 |
| 정확도 | Dice·MAE `[미측정]`(범위 밖) |

새 로직(QC 9종, `lt_unet_post`, 32열 CSV, 배치 큐, 금지어)마다 실패하는 테스트(`cargo test`, `node --test`, `pytest`)를 먼저 쓴다.

## 5. 결정 사항(2026-12-09)

1. **`lt_unet_post` 입력**: 계약서대로 logits 입력 + Rust 확대(허용 범위 먼저 고정). 대조가 허용 범위를 못 맞추면 JS 마스크를 받는 방식으로 좁힌다.
2. **E2E 도구**: Playwright를 저장소 밖 `<작업 폴더>\e2e_tools`에 로컬 설치(전역 아님). 채택함.
3. **QC "제외 권장" 범위**: `MULTI_LEAF`·`LEAF_TOUCHES_BORDER`만. 채택함.

## 6. 12MP 디코드 Worker 분리(2026-12-10)

- 바꾼 것: 사진 디코드·RGBA→RGB·작업 크기 축소(`resizeAreaInt` 그대로)를 모듈 Worker(`web/src/decode_worker.js`)로 옮겼다. 작업 크기 RGB 버퍼는 Transferable로 넘긴다. `analyzeRgb`는 `workW`가 있으면 다시 줄이지 않으며, 32열 `image_w`·`image_h`는 원본 크기를 유지한다. Worker를 만들 수 없거나 Worker가 죽으면 메인 스레드 디코드로 돌아간다(`web/src/decode_client.js`). 추론과 후처리 사이, 계측과 화면 그리기 사이에 이벤트 루프에 한 번씩 양보한다.
- 결과 동일성: `web/test/decode_worker.test.mjs`. JS 후처리와 Rust `lt_unet_post`(wasm SHA-256 `ada2db7538f69853ba071bf4f3263a7ce421abadbdfb33446846f2e30ebf2046`) 모두 축소본 입력과 원본 입력의 마스크·정량·32열 값(시간 열 제외)·QC가 같다. 규칙 엔진(`lt_analyze`)도 같은 방식으로 대조해 32열·QC·마스크가 같았다. 단, `extra_json.decode_resize_ms`는 Rust 안에서 잰 값이라 축소본 입력이면 0에 가깝다.
- 실측(Edge 헤드리스, 6스레드, crossOriginIsolated, 모델 r0 s27 `204221627ed41092c3ddc05d6b8c7dbfc7d653dc7c3d535a92b4f0bf0d5531e5`, 12MP 입력 4000×3000 JPEG `f18118c28ab984d542cc4bc380c7df8a7735bfc45d7774994e516b65c24b0da9`, 1회 데우기 뒤 3회):

| 빌드 | Long Task 최대(ms) | Long Task 합(ms) | decode_mode |
|---|---|---|---|
| main `20b5679` | 545 / 434 / 414 | 545 / 434 / 414 | (메인 스레드) |
| 이 변경 | 78 / 91 / 86 | 223 / 243 / 232 | worker |

- 같은 빌드의 단건 추론+후처리 P95(12회) 69.7 ms, 콘솔 오류 0, 오프라인·모바일·배치 3장·모델 실패 복구 통과.
- 재현:
  - `node web/scripts/build.mjs --model <r0 s27 ONNX> --wasm <lt_core.wasm> --out <작업 폴더>/dist_new`
  - `NODE_PATH=<작업 폴더>/e2e_tools/node_modules PW_CHANNEL=msedge node web/scripts/e2e.mjs <작은 사진> --dist <작업 폴더>/dist_new --repeat 12 --freeze <12MP 사진>`
