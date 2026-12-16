# LeafTrace

토마토 단일 잎 사진에서 잎·병반 영역을 분리해 병반 면적 비율(%), 병반 수, 내부 등급(G0~G4), 촬영 품질 점검(QC) 결과를 32열 정본 스키마로 계측·기록하는 비진단 영상 분석 시스템입니다(`NON_DIAGNOSTIC_V1`).

> 이 도구는 정량 측정·기록 목적의 비진단 시스템이며, 병명을 알려 주거나 방제 방법을 권하지 않습니다.

- **로컬 0바이트 전송**: Python CLI/GUI, Rust 코어, 웹 애플리케이션 모두 이미지를 외부 서버로 전송하지 않고 기기 내부에서 처리합니다(웹 프로덕션 `CSP connect-src 'self'`).
- **3종 엔진 0화소 정합(실사진 95장)**: Python 정본 ↔ Rust WASM(`lt_core.wasm`)은 마스크 불일치 0화소·결정적 32열 레코드 차이 0건(QC 9종 포함)입니다. Web JS 폴백(`?post=js`)은 마스크·면적비가 0화소 일치하지만 QC 9종을 계산하지 않아 `qc_flags`가 공백입니다(근거: `docs/evidence/phase5/2026-12-16_c3_parity.json`).
- **프로덕션 웹 서비스**: [`https://leaftrace-web.leaftrace.workers.dev`](https://leaftrace-web.leaftrace.workers.dev) (Cloudflare Workers 정적 자산, 버전 `7de2e8d9-e53d-42a8-aacf-ab4655362b74`, ONNX `16c7e39e`, WASM `ada2db75`, 서비스 워커 `dd3ebe0830ed8571`).

---

## 전체 아키텍처 (Python · Rust · Web 3종)

LeafTrace는 동일한 전처리·후처리·정량 계측 규격을 Python, Rust, Web 3종 런타임에서 일관되게 실행합니다.

| 계층 | 구현 경로 | 핵심 엔진 및 역할 |
|---|---|---|
| **Python 정본** | `src/leaftrace/` | 규칙 엔진(`core/`, `python_rule`), U-Net ONNX 추론(`unet/`, `python_unet`), PySide6 데스크톱 앱(`gui/`), 일괄 분석 CLI(`cli/`), 32열 SQLite·CSV 입출력(`record/`), 평가·교란 키트(`evalkit/`) |
| **Rust 코어** | `rust/lt_core/` | 외부 크레이트 없이 구현한 규칙 엔진(`lt_analyze`, `wasm_rule`) 및 U-Net 후처리·QC 9종·32열 생성 코어(`lt_unet_post`, `wasm_unet`). 네이티브 라이브러리와 `lt_core.wasm`(`ada2db75`)으로 빌드 |
| **Web 앱** | `web/` | 브라우저 내 `onnxruntime-web` 1.31.1 WASM 다중 스레드 추론 + `lt_core.wasm` 후처리(`wasm_unet`), 오프라인 서비스 워커, 50장 배치·Smart Triage·A4 리포트 인쇄 |

### 분석 파이프라인

1. **U-Net AI 파이프라인 (`python_unet` / `wasm_unet`)**:
   - EXIF 방향 보정(ICC 색 무변환) → 작업 해상도 축소(긴 변 1024 px 이하 정수 면적 누적합 `int_area`) → 256×256 레터박스 및 ImageNet 정규화(`docs/DECISIONS/SPEC-unet-preprocess.md`) → 3클래스(배경·잎·병반) U-Net ONNX(`16c7e39e`) 추론 → float32 softmax·이중선형 크롭 복원·이중 임계 히스테리시스 → 면적비·병반 수·등급·QC 9종·32열 레코드 생성.
2. **규칙 엔진 파이프라인 (`python_rule` / `wasm_rule`)**:
   - 정수 면적 축소(`int_area`) → 공유 표(`profiles/lab_tables.json`)와 고정 반복 세제곱근 기반 결정적 Lab 변환(`det_lab`) → 테두리 배경 모델(`border_mad16`) 및 `lab_chroma_otsu` 잎 분할(`leaf_seg`) → 건강 잎 색조 이동량·이중 임계 병반 판정(`lesion_rule`) → 정량(`quantify`) → QC 9종(`qc`) → 32열 레코드 생성. 규칙 매개변수는 `profiles/tomato_v1.json`에 고정됩니다.

### 정합성 및 성능 실측 요약 (ADR-014 · ADR-015)

| 평가 항목 | 실측 결과 | 비고 |
|---|---|---|
| **Python ↔ Rust WASM 정합성 (실사진 95장)** | 마스크 불일치 0화소 / 결정적 32열 레코드 차이 0건 | Python 정본 · Rust WASM(`ada2db75`) float32 softmax·보간·임계 비교 일치, QC 9종 포함 |
| **Web JS 폴백 정합성 (`?post=js`, 실사진 95장)** | 마스크·면적비 0화소 일치 | float32 softmax·보간·임계 비교 일치, QC 9종 미계산으로 `qc_flags` 공백 |
| **5겹 OOF 교차검증 병반 Dice** | `0.631` | MAE `4.00 pp`, 작은 병반 화소 재현율 `0.35` |
| **건강 잎 과검률 / 잎 Dice** | PlantVillage `0/75` (0%) / 잎 Dice `0.975`, 5겹 OOF 최대 `1/48` (2.1%) | 과검은 데이터셋 기준 라벨 참조: PlantVillage segmented 75장 vs OOF devval 48장 |
| **15종 교란 면적비 변화** | 중앙값 `0.39 pp` / P95 `2.96 pp` | 300장 × 15종 기준 |
| **웹 추론 P95** | 사전 실측 `55.4 ms` (추론 단독, 6스레드) / C3 `56.1 ms` (추론 단독, 6스레드) | ADR-009·ADR-015 |
| **웹 추론+후처리 P95** | 온라인 `69.9 ms` (C3, 6스레드) | 기준 `≤ 150 ms` (COOP/COEP 다중 스레드 WASM) |

---

## 디렉터리 구조

| 경로 | 역할 |
|---|---|
| `src/leaftrace/` | 루트 패키지(`constants.py`, `hashing.py`, `paths.py`) |
| `src/leaftrace/core/` | 규칙 엔진 정본(`int_area`, `det_lab`, `leaf_seg`, `lesion_rule`, `letterbox`, `quantify`, `qc`, `pipeline`, `io`, `types`) |
| `src/leaftrace/unet/` | U-Net ONNX CPU 추론기 및 Rust/JS 정합 후처리(`ort_runner.py`) |
| `src/leaftrace/record/` | 32열 스키마 검증(`schema.py`), UTF-8 CSV 입출력(`csv_io.py`), SQLite WAL 입출력(`sqlite_io.py`) |
| `src/leaftrace/cli/` | 명령줄 분석 인터페이스(`main.py`, `leaftrace analyze`) |
| `src/leaftrace/gui/` | PySide6 데스크톱 앱(`app.py`, `overlays.py`, `widgets.py` — 입력·분석·이력·환경 4화면) |
| `src/leaftrace/evalkit/` | 평가 지표(`metrics.py`), 신뢰구간 통계(`stats.py`), 교란 생성(`perturb.py`), 기준선(`baselines.py`) |
| `rust/lt_core/` | Rust 1.97.0 무의존 코어(`det_lab`, `detmath`, `int_area`, `leaf_seg`, `lesion_rule`, `quantify`, `qc`, `record`, `unet_post`, `wasm_api`, `selfcheck` 등) |
| `rust/lt_check/` | Python ↔ Rust 골든/벤치 대조 바이너리(`golden_check`, `prim_check`, `bench_core`, `atan2_eval`) 및 WASM 검증 스크립트 |
| `web/` | Cloudflare Workers 정적 웹 앱 및 단위·E2E 검증 도구([`web/README.md`](web/README.md)) |
| `profiles/` | 규칙 엔진 프로파일(`tomato_v1.json`) 및 결정적 Lab 변환 테이블(`lab_tables.json`) |
| `tools/data/`, `tools/synth/` | 데이터 무결성(`inventory.py`), CCMT 정제(`clean_ccmt.py`), 잎 단위 분할(`split_v1.py`), 합성 골든 데이터(`ds11_golden.py`) |
| `tools/phase4/`, `tools/phase5/` | DS-18 학습·게이트 평가(`train_unet_kaggle.py`, `eval_unet_gates.py`), 포트·실사진 대조(`run_port_checks.py`, `run_photo_parity.py`) |
| `data/` | `DATASET_MANIFEST.json` (원본 이미지·모델 파일은 저장소 외부 경로에서 관리) |
| `tests/` | Python pytest 회귀 테스트 19개 모듈 (`tests/test_*.py`) |
| `docs/` | 설계 결정(`DECISIONS/` ADR 및 `SPEC-unet-preprocess.md`), 실측 근거(`evidence/`), 구현 계획(`plans/`), 발표 자료(`presentation/`) |
| `THIRD_PARTY_NOTICES.md` | MobileNetV3-Small, ONNX Runtime Web 라이선스 고지 |

---

## 핵심 사양

### 1. 32열 정본 기록 스키마 (`schema_version = 2`, `COLS`)

`src/leaftrace/constants.py`와 `schema.py`가 강제하는 32열 고정 스키마입니다. SQLite(WAL)와 UTF-8 CSV(BOM 없음) 간 무손실 변환을 지원하며, `validate_record()`가 스키마 불일치·호스트 절대경로(`file_path`) 기록·미교정 `px_per_cm` 입력을 차단합니다.

- **식별·메타 (12열)**: `schema_version`, `result_id`, `run_id`, `ts_utc`, `file_path`, `file_sha256`, `sample_id`, `leaf_id`, `condition`, `leaf_method`, `lesion_method`, `params_hash`
- **해상도·상태 (6열)**: `image_w`, `image_h`, `work_w`, `work_h`, `status` (`ok` / `no_leaf` / `error`), `error_code` (열 순서는 `COLS` 정의를 따른다: `image_w`, `image_h`, `work_w`, `work_h`)
- **정량·품질 (8열)**: `leaf_px`, `lesion_px`, `ratio_pct`, `ratio_lo`, `ratio_hi`, `lesion_count`, `grade`, `qc_flags` (`no_leaf` 상태에서는 비율 3열과 `grade`를 `null`로 기록)
- **실행·안전 고지 (6열)**: `analyze_ms`, `px_per_cm` (`None`), `disclaimer_code` (`NON_DIAGNOSTIC_V1`), `extra_json`, `engine` (`python_rule` | `python_unet` | `wasm_rule` | `wasm_unet`), `model_sha`

내부 면적 구간(`grade`)은 `GRADE_EDGES = (1.0, 5.0, 15.0, 30.0)`에 따라 `G0`(< 1%), `G1`(1~5%), `G2`(5~15%), `G3`(15~30%), `G4`(≥ 30%)로 구분합니다.

### 2. 촬영 품질 점검 QC 9종 (`QC_FLAGS`)

| 코드 | 의미 | 판정 성격 |
|---|---|---|
| `BLUR` | 초점 흐림 | 촬영 주의 (수치 보존) |
| `OVEREXP` | 과다 노출 | 촬영 주의 (수치 보존) |
| `LOW_CHROMA` | 저채도 환경 | 촬영 주의 (수치 보존) |
| `SPECULAR` | 강한 잎면 반사광 | 촬영 주의 (수치 보존) |
| `BG_NONUNIFORM` | 배경 불균일 | 촬영 주의 (수치 보존) |
| `GRADE_AMBIG` | 구간 경계 근접 | 촬영 주의 (수치 보존) |
| `GATE_ZEROED` | 게이트 기준 미달 | 촬영 주의 (수치 보존) |
| `MULTI_LEAF` | 다수 잎 검출 | 재촬영 / 제외 권장 |
| `LEAF_TOUCHES_BORDER` | 잎이 화면 테두리에 닿음 | 재촬영 / 제외 권장 |

### 3. Smart Triage 3단 자동 분류 (`web/src/triage.js`, `triage_v0_c3oof95`)

여러 장 배치 계측 결과를 촬영·계측 신뢰도에 따라 3단계로 자동 분류합니다.

- **재촬영 권고 (`retake`)**: 처리 오류, `status != "ok"`, 게이트 차단, 또는 `MULTI_LEAF` · `LEAF_TOUCHES_BORDER` 플래그 발생
- **검토 필요 (`review`)**: 나머지 QC 7종(`BLUR`, `OVEREXP`, `LOW_CHROMA`, `SPECULAR`, `BG_NONUNIFORM`, `GRADE_AMBIG`, `GATE_ZEROED`), JS 후처리 또는 규칙 엔진 결과, `ratio_hi - ratio_lo > 3.5 pp`, 또는 잎 영역 평균 확신도 `< 0.95`
- **자동 확정 (`auto`)**: 위 조건에 모두 해당하지 않는 고신뢰 계측 결과
- **실측 자동 확정 비율**: C3 5겹 OOF 95장에서 `32/95 = 33.7%`(in-sample)이며, 목표 `60%`에는 미달했습니다(`target_met: false`, fold CV pooled 36.8%). 자동 확정은 고신뢰 결과에만 제한적으로 적용합니다(근거: `docs/evidence/phase5/2026-12-10_c3_triage_fit.json`).

### 4. 목표 기준 (KPI, `src/leaftrace/constants.py`)

| 항목 | 목표 기준 |
|---|---|
| 잎 Dice / 병반 Dice | ≥ 0.90 / ≥ 0.60 |
| 병반 면적비 MAE | 코드 상한 ≤ 5.0 pp (발표 목표 3.0 pp는 미달, 현재 4.00 pp) |
| 교란 시 면적비 변화 (중앙값 / P95) | ≤ 2.0 pp / ≤ 5.0 pp |
| 건강 잎 과검률 | ≤ 5% |
| CPU 추론 P95 (256 / 1024) · 웹 추론 P95 | ≤ 150 ms / ≤ 1000 ms · ≤ 150 ms |

---

## 설치 · 실행 · 검증

### 요구 환경 및 경로 변수

- **Python**: 3.12 이상 (`uv` 패키지 관리, 핵심 의존성 `numpy`, `onnxruntime`, `opencv-python-headless`, `pillow`, `pyside6`)
- **Web**: Node.js 20 이상 (CI 기준 22, `onnxruntime-web` 1.31.1)
- **Rust (선택)**: 1.97.0 (`rust/rust-toolchain.toml`, `wasm32-unknown-unknown` 타깃)
- **경로 환경 변수 (`src/leaftrace/paths.py`)**: `LEAFTRACE_REPO`(저장소 루트), `LEAFTRACE_WORK`(모델·산출물 외부 폴더), `LEAFTRACE_DATA`(`<저장소>/data`), `LEAFTRACE_SEALED`(`assert_safe_path`로 파이프라인·도구 접근 차단)

### 실행 명령

```powershell
# 1. 환경 동기화 및 점검
uv sync --locked
uv run python tools/check_env.py

# 2. Python CLI 분석 (표준 출력 JSON + CSV/SQLite 저장)
uv run leaftrace analyze <사진 또는 폴더> --out-csv results.csv --out-db results.db --spreadsheet-safe

# 3. PySide6 데스크톱 앱 실행
uv run python -m leaftrace.gui.app

# 4. 웹 프로덕션 빌드 및 로컬 미리보기
Set-Location web
npm ci
node scripts/build.mjs --model <leaftrace_unet.onnx 경로> --wasm <lt_core.wasm 경로>
npm run serve   # http://127.0.0.1:8788/
```

### 검증 명령

```powershell
# Python 린트 및 전체 단위·WASM 대조 테스트 (19개 테스트 모듈)
uv run ruff check src tools tests
$env:QT_QPA_PLATFORM = "offscreen"
$env:LT_CORE_WASM = "<lt_core.wasm 경로>"
uv run pytest -v

# Web 린트 및 단위 테스트 (14개 테스트 모듈)
Set-Location web
npm run lint
npm test

# Rust ↔ Python 포트·실사진 대조
uv run python -m tools.phase5.run_port_checks --work <저장소 밖 작업 폴더>
```

모델 가중치(`*.onnx`, `*.pt`)와 5 MB 초과 바이너리 파일은 저장소에 커밋하지 않으며, 빌드 시 외부 경로에서 SHA-256 해시 검증을 거쳐 주입합니다.

---

## 라이선스 및 서드파티 고지

- **MobileNetV3-Small (`tu-tf_mobilenetv3_small_100`)**: `timm` (Apache License 2.0) / `segmentation-models-pytorch` (MIT License) 기반 U-Net 인코더 백본.
- **ONNX Runtime Web (`onnxruntime-web` 1.31.1)**: Microsoft Corporation, MIT License.

전체 라이선스 및 체크섬 상세 내용은 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에서 확인할 수 있습니다.
