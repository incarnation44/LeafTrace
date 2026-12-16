# 웹 데모 후처리와 Rust 코어 규격 정리 계획

- 날짜: 2026-12-05
- 상태: 2번(`lt_unet_post`)·4번(대조)·3번(웹 규격)·1번(규칙 엔진 어댑터) 모두 구현(2026-12-09)
- 관련: `web/src/postprocess.js`, `rust/lt_core/src/wasm_api.rs`, ADR-009(호스팅), ADR-010(Rust 코어 대조)

## 1. 계획 당시 상태: 두 규격이 서로 다른 일을 한다

| 항목 | 웹 `postprocess.js` | Rust `wasm_api.rs` |
|---|---|---|
| 엔진 | U-Net(`wasm_unet`): ONNX 추론 뒤 후처리 | 규칙 엔진(`wasm_rule`): 사진 → 7단계 전부 |
| 호출 단위 | 단계별 함수 4개: `resizeAreaInt`, `preprocess`, `decode(logits…)`, `quantify(leaf, lo, mid, hi…)` | 한 번에: `lt_analyze(rgb, w, h, meta)` |
| 입력 | 작업 RGB, 모델 logits | 원본 RGB + 메타 JSON |
| 출력 | JS 객체(마스크 `Uint8Array`, 수치) | 슬롯 0 = 32열 레코드 JSON, `dump_stages`일 때 슬롯 1~9 = 작업 RGB·Lab·마스크·quantify·QC·안정 레코드, 슬롯 10 = 오류 |
| 묶는 방법 | ES 모듈 `createPostprocessBackend()` | C ABI(bindgen 없음), 호스트가 `env.lt_now_ms` 제공 |
| QC 9종 | 없음 | 있음(`qc.rs`) |
| U-Net logits 처리 | 있음(JS) | 없음 |

그래서 `postprocess.js`의 단계별 규격에 지금 Rust 코어를 그대로 꽂을 수 없다(머리 주석에도 이 주의와 이 문서 경로를 적어 두었다). Rust 코어에는 U-Net 출력(logits)을 받는 입구가 없고, 웹 쪽에는 규칙 엔진 전체를 부르는 입구가 없다.

## 2. 정리 방향

두 엔진을 억지로 한 규격에 넣지 않고, 웹에서 엔진을 나눠 둔다.

1. **웹 규칙 엔진 어댑터 추가(웹)**: `web/src/rule_engine.js`가 `lt_core.wasm`을 불러 `lt_alloc` → `lt_analyze` → 슬롯 0(레코드), `dump_stages: true`면 슬롯 3·5(잎·병반 mid 마스크)와 슬롯 8(QC)을 읽는다. 화면에서 "U-Net / 규칙 엔진"을 고를 수 있게 하고, 결과 표시·JSON 저장은 같은 코드를 쓴다.
2. **U-Net 후처리 입구 추가(Rust)**: `lt_unet_post(logits_ptr, in_h, in_w, work_rgb_ptr, w, h, meta_ptr, meta_len)`를 새로 내보낸다. 안에서 softmax → 쌍선형 확대(여백 캔버스 크기로 올린 뒤 원본 위치만 잘라냄, `SPEC-unet-preprocess.md`) → 3단 마스크 → `quantify` → Lab → QC 9종(`ort_runner._analyze_core`와 같이 `otsu_eta=0`, `gate_zeroed=false`) → 32열 레코드(`engine=wasm_unet`)를 만든다. 출력 슬롯 번호는 `lt_analyze`와 같게 맞춘다.
3. **웹 `postprocess.js` 규격 축소**: Rust 입구가 생기면 웹 후처리 규격을 `{ name, analyzeUnet(logits, inH, inW, workRgb, w, h, meta) → { record, masks, qcFlags } }` 하나로 줄이고, 지금의 단계별 4함수는 JS 구현 안쪽으로 숨긴다. Rust 쪽 어댑터는 이 함수 하나만 채우면 된다.
4. **대조 시험**: `tests/test_web_parity.py`에 `lt_unet_post` 결과를 Python `UnetOnnxRunner`(같은 logits 주입)와 비교하는 항목을 더한다. 기존 `run_port_checks`처럼 마스크·수치·QC가 0픽셀 차이여야 통과로 본다. 쌍선형 확대는 cv2 float 경로와 ulp 수준 차이가 있어(현재 JS도 신뢰도 맵 오차 1e-5 이내) 경계 화소 몇 개는 허용 범위를 먼저 정한다.

## 3. 순서와 선행 조건

1. 비정사각 사진 전처리 통일(여백 채우기)은 끝났다: 규격 `SPEC-unet-preprocess.md`, 웹 반영 `3406d94`. Rust 입구는 이 규격의 `preprocess`·`decode`(여백 영역 잘라 내기 포함)를 그대로 따른다.
2. 위 2번(Rust `lt_unet_post`)과 4번(대조) → 3번(웹 규격 축소) → 1번(규칙 엔진 어댑터) 순서로 진행한다.
3. 끝나면 웹 기록의 `qc_flags`가 채워지고 `extra.qc_flags_available`이 `true`가 된다.

## 4. JS 후처리 경로에서 하지 않는 것: QC 9종

JS 후처리 경로(`?post=js`, Rust 코어 없음)는 Python과 Rust 코어가 계산하는 품질 점검 9종을 **하나도 계산하지 않는다**. 결과 JSON에는 `qc_flags: null`, `extra.qc_flags_available: false`, `extra.qc_flags_missing`(아래 9개 이름)으로 남기고, 화면에도 안내한다.

| 플래그 | 뜻 | 웹 상태 |
|---|---|---|
| `BLUR` | 초점 흐림 | 미계산 |
| `OVEREXP` | 과노출 | 미계산 |
| `LOW_CHROMA` | 채도 부족 | 미계산 |
| `SPECULAR` | 반사광 | 미계산 |
| `MULTI_LEAF` | 잎 여러 장 | 미계산 |
| `BG_NONUNIFORM` | 배경 고르지 않음 | 미계산 |
| `LEAF_TOUCHES_BORDER` | 잎이 화면 가장자리에 닿음 | 미계산 |
| `GRADE_AMBIG` | 면적 구간 경계 근처 | 플래그로는 없음. 같은 판단을 `extra.grade_ambig`와 화면 "경계 근처" 문구로만 보여 줌 |
| `GATE_ZEROED` | 규칙 엔진 게이트로 0 처리 | U-Net 경로에는 해당 없음(Python U-Net도 항상 false) |

따라서 JS 후처리 경로의 웹 결과는 흐린 사진이나 반사가 심한 사진에서도 경고 없이 값을 낸다. QC가 붙기 전까지 이 경로의 웹 수치는 데모용이며 기록 정본으로 쓰지 않는다.


## 5. 구현 결과(2026-12-09)

- `rust/lt_core/src/unet_post.rs` + `wasm_api.rs`의 `lt_unet_post(logits_ptr, in_h, in_w, work_rgb_ptr, w, h, meta_ptr, meta_len)`. 슬롯 0 기록, 3~6 잎·lo·mid·hi, 7 정량, 8 QC, 10 오류, 11 확신도(f32le), 12 병반 확률(f32le).
- 웹 어댑터 `web/src/core_wasm.js`. `postprocess.js` 규격에 `analyzeUnet`이 더해졌고 단계별 4함수는 호환용으로 남았다.
- 대조: `tests/test_web_parity.py::test_unet_post_matches_python`(합성 9사례, 마스크·QC 플래그·구간 완전 일치, 비율 차이 0.001 이내). `tools.phase5.run_port_checks`가 새로 만든 wasm으로 이 시험을 skip 없이 돌린다.
- 4절 표의 "미계산"은 JS 후처리 경로(Rust 코어 없음)에만 해당한다.
