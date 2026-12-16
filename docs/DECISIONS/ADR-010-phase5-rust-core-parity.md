# ADR-010: Phase 5 Rust 코어 7단계 이식과 Python 정본 대조

- 날짜: 2026-12-05
- 상태: 구현·대조 완료. 실사진 DS-19 106장 Python↔WASM 대조 완료(2026-12-05, 아래 6-1 갱신). CI `wasm-gate` 상시 활성화(`ENABLE_WASM=1`)는 저장소 설정 몫.
- 근거 폴더: `docs/evidence/phase5/2026-12-05_rust_core/` (대조 결과 JSON, 골든 체크섬, 오류 주입 표, 속도 측정, `SHA256SUMS_evidence.txt`)
- 이전 기록: ADR-002(정수 면적 축소·결정적 Lab), `docs/evidence/phase5/2026-12-04_preflight/parity_audit_report.md`(0픽셀 함정 사전 감사)
- 관련 코드: `rust/lt_core`(코어), `rust/lt_check`(대조·벤치 도구), `tools/phase5/*.py`(Python 덤프·실행 스크립트), `.github/workflows/ci.yml`의 `wasm-gate`

## 1. 한 줄 결론

Python 규칙 코어 7단계(정수 축소 → Lab → 잎 분할 → 병반 3단 → 정량 → QC 9종 → 32열 레코드)를 외부 크레이트 없이 Rust로 옮겼다. 같은 소스의 네이티브 빌드와 WASM 빌드가 DS-11 55건, 추가 합성 221건, 부품 단위 약 130만 값에서 Python과 모두 같았다. 마스크는 0픽셀 차이, 정량·QC·32열 JSON은 바이트 단위로 같다.

## 2. 검증 결과

| 대조 | 규모 | 네이티브 | WASM |
| --- | --- | --- | --- |
| DS-11 골든 (7단계 각각) | 55건 × 7 = 385 | 불일치 0 | 불일치 0 |
| └ 그중 보류 11건 (5번째마다, 구현 중 보지 않고 마지막에만 대조) | 11건 × 7 = 77 | 불일치 0 | 불일치 0 |
| 추가 합성 골든 (7단계 각각) | 221건 × 7 = 1,547 | 불일치 0 | 불일치 0 |
| 부품 단위 (판정 항목 14종) | 약 130만 값 | 불일치 0 | 불일치 0 |

단계별 판정 방법:

- 1단계 `int_area`: 축소 결과 바이트 비교
- 2단계 `det_lab`: f64 Lab 배열 바이트(비트) 비교
- 3단계 `leaf_seg`: 잎 마스크 0픽셀 + `multi_leaf_count`·`fallback_used`
- 4단계 `lesion_rule`: lo/mid/hi 마스크 0픽셀 + `otsu_eta`·`specular_ratio` 비트 일치 + `gate_zeroed`
- 5·6·7단계: `05_quantify.json`, `06_qc_flags.json`, `07_record.json`을 Python `json.dumps(indent=2, sort_keys=True)`와 같은 형식으로 써서 바이트 비교. 실행마다 바뀌는 열(`result_id`, `run_id`, `ts_utc`, `analyze_ms`, `decode_resize_ms`)만 비교에서 뺀다

추가 합성 221건은 DS-11에 없던 조건을 일부러 넣었다.

| 묶음 | 건수 | 노린 것 |
| --- | --- | --- |
| 크기 변경 13종 × 11크기 | 143 | 긴 변 128·320·576·640·832, 짧은 변 50·90·130·170·210·250·290 (Python `round()`와 0에서 먼 쪽 반올림이 갈리는 크기) |
| 음영·잡음 13종 × 3 | 39 | 색 종류를 늘려 색상각·채도 문턱 근처 값 만들기 |
| 1024 초과 | 5 | 1500×1125, 1125×1500, 2048×1536, 1030×1031, 1600×900 (정수 면적 축소 경로) |
| 순수 잡음·그라데이션 | 10 | Otsu, 빈 마스크, 동점 |
| 다른 방식 | 24 | 잎 `exg_exr`·`lab_chroma_otsu`, 병반 마할라노비스 방식 |

부품 단위 판정 항목: `round()` 20만, `round(x,6/4/3)` 75만(십진 반올림 경계값 30만 포함), `repr` 5만, 백분위·중앙값·분산·합·평균(길이 1~100,003) 1,071, `std(axis=0).sum()` 6, OpenCV Otsu 300, 타원 커널 침식·팽창·열림+닫힘 720, 8연결 성분(면적과 라벨 순서) 400, 구멍 메우기 200, 회색 변환+라플라시안 분산 60, `otsu_eta` 200, `np.degrees` 22만.

## 3. 오류 주입 시험 (검사가 실제로 잡는지)

정상 코드에 틀린 구현을 하나씩 넣고 세 대조를 다시 돌렸다(`mutation_test.tsv`).

| 주입 | DS-11 | 추가 221건 | 부품 대조 |
| --- | --- | --- | --- |
| 변경 없음(대조군) | 0 | 0 | 0 |
| `round()` → 0에서 먼 쪽 | 0 | 4 | 26,194 |
| 회색 변환 14비트 계수 | 0 | 0 | 60 |
| 분산 순차 합 | 0 | 0 | 127 |
| `round(x,N)` → `(x*10^N).round()/10^N` | 0 | 0 | 144,316 |
| 연결 성분 라벨 행 우선 순서 | 0 | 0 | 164 |
| 도 변환 `x*180/pi` | 0 | 0 | 56,343 |
| 라플라시안 테두리 REFLECT | 0 | 0 | 60 |
| Otsu FLT_EPSILON 조건 제거 | 0 | 0 | 7 |
| `std(axis=0)` 쌍별 합 | 0 | 0 | 4 |
| 백분위 보간 분기 제거 | 0 | 0 | 14 |
| `repr` 17자리 처리 제거 | 0 | 0 | 11 |
| 구멍 메우기 8연결 | 0 | 52 | 132 |
| 타원 커널 행 폭 버림 | 0 | 6 | 84 |
| `hypot` → 시스템 libm | 0 | 0 | 0 (참고 항목) |
| `atan2` → 시스템 libm | 0 | 0 | 0 (참고 항목) |

DS-11 55건만으로는 15종 중 하나도 못 잡았다. 마스크·레코드 비교는 문턱에서 먼 값의 차이를 보지 못한다. 그래서 부품 단위 대조를 따로 두었고, 이것으로 13종을 잡는다. 남은 2종은 4절 이유로 판정에 넣지 않았다.

## 4. 결정 사항

### 4-1. 외부 크레이트 0개, wasm-bindgen 없이 C ABI

JSON 읽기·SHA-256·이중 정밀도 연산까지 표준 라이브러리로 직접 구현했다. 오프라인 빌드가 되고, 의존성 버전 때문에 결과가 바뀔 여지가 없다. WASM은 `lt_alloc`/`lt_analyze`/`lt_slot_ptr` 식의 C ABI로 내보낸다(`rust/README.md`). 비교한 대안은 `wasm-bindgen`이다. 웹 화면을 만들 때 편하지만 지금 단계에서는 필요 없어 미뤘다.

### 4-2. `hypot`은 `sqrt(a*a + b*b)`, `atan2`는 직접 구현

- 사전 감사에서 테스트 PC(Windows) numpy의 `np.hypot`은 `sqrt(a*a+b*b)`와 25,973쌍 모두 같았다. 그 식을 그대로 쓴다.
- 이번 Linux(AVX-512) numpy는 `hypot`이 그 식과 약 16% 쌍에서 1 ULP, `arctan2`는 약 3.6% 쌍에서 최대 2 ULP 다르다. 즉 **Python 정본 자체가 CPU에 따라 마지막 비트가 바뀐다**. 그래도 Windows 골든과 Linux 골든은 606파일 모두 같았다(마스크 영향 0).
- 그래서 비트 기준은 정할 수 없고, 대신 Rust 쪽은 "어느 기기에서나 같은 비트"를 목표로 했다. `atan2`를 이중-이중(double-double) 산술과 표 기반 축소로 직접 구현했다. 사칙연산과 `sqrt`만 써서 네이티브와 WASM 결과가 같다(50만 값 해시 일치).
- 정확도: mpmath 200비트 기준 2만 쌍에서 정확 반올림이 아닌 값 0건(시스템 glibc 23건, 이 환경 numpy 826건, `atan2_cr_check.json`).
- 두 함수는 판정에서 빼고 차이 수만 참고로 남긴다. DS-11·추가 221건에서 마스크·레코드 차이를 만든 적은 없다.

### 4-3. 반올림과 합 순서

- 맨 `round()` 5곳은 `round_ties_even`.
- `round(x, 6)`, `round(x, 4)`는 십진 정확 반올림(Rust `{:.N}` 형식화 후 다시 읽기). 곱하고 나누는 방식은 경계값 30만 개 중 약 14만 개가 틀렸다.
- numpy 1차원 `sum`/`mean`/`var`는 numpy 쌍별 합(8개 누산기, 128 블록)을 그대로, `std(axis=0)`는 행 순서 누적으로 옮겼다.
- 32열 JSON의 실수는 CPython `repr`과 같은 문자열로 쓴다. Rust의 최단 표기만 쓰면 17자리가 필요한 값 5만 개 중 17개가 Python과 달랐다. 같은 자릿수로 정확 반올림한 문자열을 쓰도록 고쳤다.

### 4-4. OpenCV 동작

- 연결 성분 라벨 순서: OpenCV는 2×2 블록 단위로 훑는다. 면적이 같은 성분 중 "가장 큰 잎"을 고를 때 순서가 결과를 바꾸므로, 성분의 첫 블록 위치로 순서를 정했다. 행 우선 순서로 바꾸면 400건 중 164건이 달라진다.
- Otsu: pip용 OpenCV는 Intel IPP의 Otsu를 쓴다. 두 분할의 클래스 간 분산이 수학적으로 정확히 같은 경우(대칭 히스토그램)에만 IPP가 OpenCV 일반 경로와 다른 쪽을 고른다. 정확 동점 30건 중 10건이 그랬다. IPP 내부 식은 공개되지 않아 Rust는 OpenCV 일반 경로를 따랐고, 정확 동점은 유리수 계산으로 따로 표시해 판정에서 뺐다. 정확 동점이 아닌 270건은 IPP 결과와도 모두 같다.
- 형태학: 타원 커널 행 폭은 `cvRound`(짝수 반올림), 침식은 바깥을 1, 팽창은 0으로 본다. 속도를 위해 64픽셀을 한 워드로 묶어 계산한다.

### 4-5. 정수 면적 축소 계산 방식

Python은 누적합 배열을 만든 뒤 차분한다. Rust는 같은 정수 가중치(출력 화소마다 입력 화소 가중치 `out_len`, 양끝 `-r0`/`+r1`)를 행 단위로 바로 더한다. 정수 계산이라 결과는 비트까지 같고, 3024×4032 입력에서 큰 임시 배열이 사라져 빨라졌다.

## 5. 속도

같은 입력을 Python, Rust 네이티브, Rust WASM(Node)에 넣고 쟀다. 워밍업 5회, 반복 30회. 결과 해시·화소 수는 세 엔진 모두 같다. Linux x86_64 4코어 클라우드 빌드 환경 기준이라 테스트 PC나 브라우저 값과는 다를 수 있다.

| 입력 | 측정 | Python P50 / P95 (ms) | Rust 네이티브 | Rust WASM (Node v22) |
| --- | --- | --- | --- | --- |
| 3024×4032 | 1024로 정수 축소만 | 991.0 / 1302.2 | 38.8 / 41.4 | 65.9 / 80.1 |
| 3024×4032 | 분석(2~6단계) | 530.6 / 593.8 | 257.4 / 289.3 | 261.6 / 294.7 |
| 1024×768 | 분석(2~6단계) | 509.6 / 574.8 | 203.3 / 246.0 | 244.5 / 277.0 |
| 256×256 | 분석(2~6단계) | 31.8 / 36.0 | 14.5 / 14.9 | 17.0 / 18.7 |

- KPI `cpu1024_p95_ms ≤ 1000`, `cpu256_p95_ms ≤ 150`을 WASM도 넉넉히 통과한다.
- 사전 보고서의 Python `int_area` 1,370.68 ms(실사진 `AL.jpg`)와는 입력이 다르다. 이번 값은 합성 입력이다.
- WASM은 `simd128`을 켜고 빌드했다. simd128에는 FMA가 없어 결과 비트는 그대로다(대조 결과 동일).

## 6. 미확인·한계

1. **실사진 대조 (2026-12-05 갱신)**: DS-19 실사진 106장(인벤토리 해시 106/106 일치)을 Windows에서 Python 정본과 WASM으로 단계별 대조해 742개 비교 전부 일치(0픽셀·바이트·비트). 근거와 재현은 `docs/evidence/phase5/2026-12-05_ds19_parity/README.md`. 남은 한계: 그 기기에 Rust 도구가 없어 실사진 네이티브 대조는 빠졌고(네이티브=WASM은 합성 1,932건(276건 × 7단계)으로 확인), 이미지 디코딩(Pillow)은 대조 범위 밖이다.
2. **Windows에서 추가 221건 골든을 만들지 않음**: DS-11은 Windows 골든과 비트까지 같음을 확인했지만, 추가 221건은 Linux에서만 만들었다.
3. **브라우저 실행 안 함**: WASM은 Node에서만 돌렸다. 같은 `.wasm` 파일이라 브라우저도 같은 결과일 것으로 보지만 확인 전이다.
4. **`hypot`/`atan2` 비트 차이**: Python 자체가 CPU마다 달라 판정 기준으로 쓸 수 없다. 마스크 영향은 합성 276건에서 0이었고, DS-19 실사진 106장 WASM 대조(742개 비교)에서도 0이었다(1번 참고).
5. **Otsu 정확 동점**: 실사진 히스토그램이 정확히 동점이 될 가능성은 매우 낮지만 0은 아니다. 그 경우 Python 쪽도 IPP 버전·CPU에 따라 바뀔 수 있다.
6. **WASM 파일 해시는 rustc 버전과 소스에 따라 바뀐다**: 이번 빌드 `rustc 1.97.0` 기준 `lt_core.wasm` SHA-256은 `f1c4e6d19a98a401ea8bba07e7a534c9aea09f621ab2f99c94ee0186b952800b`(처음 빌드 `98a1a1cb…1b0d`에서 `chunks_exact`를 `as_chunks`로 바꾼 뒤 값, 대조 결과는 그대로 전부 일치). 결과 비트는 대조로 확인하고, 파일 해시 자체를 기준으로 삼지 않는다. 툴체인은 `rust/rust-toolchain.toml`과 CI에서 1.97.0으로 고정한다. stable 1.100의 새 clippy 규칙 `chunks_exact_to_as_chunks`로 CI가 깨졌던 10곳(+검사 도구 2곳)은 코드에서 고쳐 1.97.0과 최신 stable 둘 다 경고 0이다.

## 7. 재현 방법

저장소 루트에서 (cargo + `wasm32-unknown-unknown` 타깃 + Node 18 이상 필요):

```bash
uv sync --locked
uv run python -m tools.phase5.run_port_checks --work <저장소 밖 폴더> --fresh
uv run python -m tools.phase5.bench_core --out <저장소 밖 폴더>/bench --warmup 5 --repeats 30
cd rust
./target/release/bench_core <저장소 밖 폴더>/bench 5 30
node lt_check/js/bench_wasm.mjs target/wasm32-unknown-unknown/release/lt_core.wasm <저장소 밖 폴더>/bench 5 30
cd ..
uv run --with mpmath python -m tools.phase5.check_atan2_cr
```

기대값:

| 항목 | 값 |
| --- | --- |
| `port_check_summary.json`의 `ok` | `true` |
| DS-11 골든 집계 SHA-256 (`dump_golden --set ds11`) | `89fa4596d12ac2c44e52ec6090dc7187c6863937193b0dc780dfba87c909053e` |
| 추가 골든 집계 SHA-256 (`--set ext`) | `dec46f16c4a13dafcf0010235c6976e86d3aa1bb82b366e8f1f4cdc4fbbd65ed` |
| 부품 값 파일 SHA-256 (`dump_primitives`) | `96941b00afe12122c37c41e03ccf6b2f6e08c6055204d7cf57c580234821345a` |
| 네이티브·WASM 색상각·hypot 50만 값 해시 (`primitives_*.json` 참고 항목) | `0867aae4668067d2fefc796ce1fa9c95e2cdaf6f5edb131ae2ce97329420a59e` |
| 3024×4032 축소 결과 SHA-256 (세 엔진 동일) | `1f464f619fcea643ef93abfe9b99d32420f34fb30a4cc6e487328e15ee70a113` |

DS-11 새 덤프의 단계별 파일 606개 중 `case.json` 55개와 `cases.tsv`를 뺀 550개는 사전 감사 때 Windows 골든(`2026-12-04_preflight/golden_ds11_SHA256SUMS.txt`)과 해시가 같다. `case.json`에는 이번에 `leaf_method`·`profile` 칸을 추가해 해시가 바뀌었다. 부품 값과 골든 해시는 numpy·OpenCV 버전과 CPU에 따라 달라질 수 있다(4-2절).

## 8. 다음 단계

1. `wasm-gate`를 PR마다 켜기: 저장소 변수 `ENABLE_WASM=1` (`gh variable set ENABLE_WASM --body 1`, 되돌리기 `gh variable delete ENABLE_WASM`). 그 전에 Actions 탭에서 수동 실행(workflow_dispatch)으로 한 번 확인할 수 있다.
2. Windows용 추가 골든 생성, 실사진 네이티브 대조(Rust 도구 있는 기기), 브라우저 디코더와 Pillow 디코딩 차이 확인.
3. 브라우저(Chrome·Edge)에서 같은 `.wasm`으로 대조·속도 측정 후 웹 화면(Phase 7)에 연결.
