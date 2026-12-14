# LeafTrace

토마토 단일 잎 이미지에서 잎·변색·병반 영역을 분리해 면적비, 병반 수, 내부 등급을 정량 기록하는 비진단 영상 분석 도구입니다(`NON_DIAGNOSTIC_V1`).

> 이 도구는 정량 측정·기록 목적이며, 병명 진단이나 방제 처방을 제공하지 않습니다.

## 무엇을 하나

사진 한 장을 받아 잎 영역과 병반으로 보이는 영역을 나누고, 그 결과를 숫자로 남깁니다.

- 잎 면적 대비 병반 면적 비율(%), 병반 수, 내부 등급
- 품질 점검(QC) 9종: `BLUR`, `OVEREXP`, `LOW_CHROMA`, `SPECULAR`, `MULTI_LEAF`, `BG_NONUNIFORM`, `LEAF_TOUCHES_BORDER`, `GRADE_AMBIG`, `GATE_ZEROED`
- 결과는 32열 고정 스키마로 SQLite(WAL)와 CSV에 기록하며, 두 형식은 손실 없이 서로 바꿀 수 있습니다
- 잎을 찾지 못하면 비율을 `0`이 아닌 빈 값(`null`)으로 남깁니다

## 구성

LeafTrace는 같은 측정을 세 곳에서 돌릴 수 있게 짜여 있습니다.

| 구성 요소 | 역할 |
| --- | --- |
| Python 코어 (`src/leaftrace/core`) | 규칙 엔진 정본. 다른 구현은 모두 이 결과와 대조합니다 |
| U-Net 추론기 (`src/leaftrace/unet`) | 3클래스(배경·잎·병반) U-Net ONNX 모델을 CPU에서 실행. 코어와 분리되어 있고 같은 32열 기록을 냅니다 |
| 데스크톱 앱 (`src/leaftrace/gui`) | PySide6 4화면: 입력, 분석(오버레이·QC), 이력(필터·비교·내보내기), 환경(버전·해시·자가 점검) |
| 명령줄 (`src/leaftrace/cli`) | 파일·폴더 일괄 분석, JSON 표준 출력, CSV·SQLite 저장 |
| Rust 코어 (`rust/`) | Python 코어 7단계를 외부 크레이트 없이 옮긴 구현. 네이티브와 WASM으로 빌드하며 Python과 비트 단위로 같아야 합니다 |
| 웹 데모 (`web/`) | 브라우저 안에서 U-Net을 `onnxruntime-web`으로 돌려 측정. 사진은 기기 밖으로 나가지 않습니다 |

### 측정 흐름 (규칙 엔진)

1. 정수 면적 축소(`int_area`): 긴 변을 작업 해상도(1024 px 이하)로 줄입니다. 나눗셈 없는 정수 누적합이라 플랫폼과 언어에 관계없이 같은 결과가 나옵니다.
2. 결정적 Lab 변환(`det_lab`): 공유 표(`profiles/lab_tables.json`)와 고정 반복 세제곱근으로 sRGB를 CIE Lab으로 바꿉니다.
3. 잎 분할(`leaf_seg`): 테두리 배경 모델(`border_mad16`)로 잎을 찾고, 필요하면 `lab_chroma_otsu`로 넘어갑니다.
4. 병반 판정(`lesion_rule`): 건강 잎 기준 색조 이동량과 이중 임계 히스테리시스로 lo/mid/hi 3단 마스크를 만듭니다(`lo ⊆ mid ⊆ hi ⊆ 잎`).
5. 정량(`quantify`): 면적비, 병반 수, 등급을 계산합니다.
6. QC 9종(`qc`)을 판정합니다.
7. 32열 기록을 만듭니다.

규칙 매개변수는 `profiles/tomato_v1.json` 한 파일에 있고, 기록마다 프로파일 해시와 모델 해시가 함께 남습니다.

### 설계 원칙

- 비진단: 측정값만 기록하고 병명이나 처방을 말하지 않습니다.
- 결정성: 같은 입력이면 Python, Rust 네이티브, WASM이 같은 마스크와 같은 기록 바이트를 냅니다. 이식 결과는 골든 세트로 단계마다 대조합니다.
- 데이터 누수 차단: 잎 단위로 학습·검증·시험을 나누고, 봉인 시험 데이터는 최종 평가 전까지 열지 않습니다.
- 근거 기록: 결정과 수치는 `docs/DECISIONS/`(ADR)에, 보고서·재현 명령·체크섬은 `docs/evidence/`에 남깁니다.

## 목표 기준 (KPI)

`src/leaftrace/constants.py`의 `KPI`가 정본입니다.

| 항목 | 기준 |
| --- | --- |
| 잎 Dice | ≥ 0.90 |
| 병반 Dice | ≥ 0.60 |
| 병반 면적비 MAE | ≤ 5.0 pp |
| 교란 시 면적비 변화 (중앙값 / P95) | ≤ 2.0 / 5.0 pp |
| 건강 잎 과검률 | ≤ 5% |
| CPU 추론 P95 (256 / 1024) | ≤ 150 / 1000 ms |
| 웹 추론 P95 | ≤ 150 ms |

웹 추론 P95 실측은 Cloudflare 배포본에서 4스레드 48.7 / 72.0 ms(2회 측정)로 통과, 1스레드는 미달이다. 교차 출처 격리 헤더가 있어야 다중 스레드가 켜진다. 근거: `docs/evidence/phase5/2026-12-05_cloudflare_deploy/cloudflare_deploy_report.md`.

## 폴더 구조

| 경로 | 내용 |
| --- | --- |
| `src/leaftrace/core/` | 규칙 엔진 정본: `int_area`, `det_lab`, `leaf_seg`, `lesion_rule`, `quantify`, `qc`, `pipeline` |
| `src/leaftrace/unet/` | U-Net ONNX CPU 추론기(`ort_runner.py`). 코어와 분리 |
| `src/leaftrace/record/` | 32열 결과 스키마, SQLite·CSV 입출력 |
| `src/leaftrace/evalkit/` | 평가 지표, 통계(CI), 교란, 기준선 |
| `src/leaftrace/gui/` | PySide6 데스크톱 앱(입력·분석·이력·환경 4화면) |
| `src/leaftrace/cli/` | 명령줄 분석기(`leaftrace analyze`) |
| `profiles/` | 규칙 프로파일 `tomato_v1.json`, Lab 표 `lab_tables.json` |
| `data/` | `DATASET_MANIFEST.json` (원본 이미지는 저장소 밖) |
| `tools/data/` | 무결성 점검, CCMT 정제, `split_v1` 분할 |
| `tools/phase4/` | DS-18 학습 꾸러미, U-Net 학습(`train_unet_kaggle.py`), 게이트 평가(`eval_unet_gates.py`), Colab 노트북 |
| `tools/phase5/` | Rust 대조용 Python 덤프, 대조 실행(`run_port_checks`, `run_photo_parity`), 벤치 |
| `rust/` | Rust 코어 `lt_core`와 대조·벤치 도구 `lt_check` |
| `web/` | 브라우저 데모 ([`web/README.md`](web/README.md)) |
| `tests/` | pytest 시험 |
| `docs/DECISIONS/` | ADR, 전처리 규격 `SPEC-unet-preprocess.md` |
| `docs/evidence/` | 단계별 근거 자료 |
| `docs/plans/` | 웹↔Rust 후처리 연결 계획 |

## 개발 환경

- Python 3.12 (`uv` 기반 잠금 관리)
- 핵심 패키지: `numpy`, `opencv-python-headless`, `pillow`, `PySide6`, `onnxruntime`
- 웹: Node 20 이상 (CI는 22)
- Rust(선택): 1.97.0 고정(`rust/rust-toolchain.toml`), `wasm32-unknown-unknown` 타깃

### 경로 설정

기기마다 경로가 달라도 같은 코드가 돌도록 환경 변수로 기본 경로를 정합니다(`src/leaftrace/paths.py`).

| 변수 | 뜻 | 기본값 |
| --- | --- | --- |
| `LEAFTRACE_REPO` | 저장소 루트 | 현재 체크아웃 |
| `LEAFTRACE_WORK` | 작업 폴더(모델, 중간 산출물) | `<저장소 상위>/LeafTrace_work` |
| `LEAFTRACE_DATA` | 데이터 폴더 | `<저장소>/data` |
| `LEAFTRACE_SEALED` | 봉인 시험 데이터 | `<저장소 상위>/LeafTrace_sealed` |

봉인 데이터는 최종 평가 전까지 열지 않습니다.

### 환경 점검 (E-01)

```powershell
uv sync --locked
uv run python tools/check_env.py
```

## 실행

```powershell
# 사진 한 장 또는 폴더 분석 (JSON은 표준 출력)
uv run leaftrace analyze <사진 또는 폴더> --out-csv results.csv

# 데스크톱 앱
uv run python -m leaftrace.gui.app
```

## 시험과 린트

CI(`.github/workflows/ci.yml`)와 같은 명령입니다.

```powershell
uv run ruff check src tools tests
uv run pytest -v          # GUI 시험은 화면 없는 곳에서 QT_QPA_PLATFORM=offscreen

cd web
npm ci
npm run lint
npm test
```

Rust 코어 대조(`wasm-gate`, 저장소 변수 `ENABLE_WASM=1`일 때 CI에서 실행):

```bash
uv run python -m tools.phase5.run_port_checks --work <저장소 밖 폴더>
```

## 웹 데모

브라우저에서 사진 한 장의 병반 면적 비율을 재는 데모입니다. U-Net 모델을 `onnxruntime-web` wasm 다중 스레드로 돌립니다.

- 배포 주소: <https://leaftrace-web.leaftrace.workers.dev> (Cloudflare Workers 정적 자산, COOP/COEP 헤더로 다중 스레드 사용. ADR-009)
- 로컬 실행:

```powershell
cd web
npm ci
npm run build -- --model <leaftrace_unet.onnx 경로>
npm run serve            # http://127.0.0.1:8788/
```

모델 파일은 저장소에 넣지 않고 빌드 때 `--model`로 넣습니다. 웹은 아직 QC 9종을 계산하지 않아 웹 수치는 데모용이며 기록 정본이 아닙니다. 자세한 내용과 남은 일은 [`web/README.md`](web/README.md)에 있습니다.

## 문서

- [`docs/DECISIONS/`](docs/DECISIONS/): 설계 결정 기록(ADR)과 U-Net 전처리 규격(`SPEC-unet-preprocess.md`)
- [`docs/evidence/`](docs/evidence/): 실험·대조 보고서, 재현 명령, 체크섬
- [`docs/plans/`](docs/plans/): 웹 후처리와 Rust 코어 연결 계획
- [`rust/README.md`](rust/README.md), [`web/README.md`](web/README.md): 각 구성 요소 상세

## 저장소 규칙

- 모델(`*.onnx`, `*.pt`)과 5 MB 넘는 파일은 커밋하지 않습니다.
- 작업은 `fix/주제` 브랜치에서 하고, ruff와 pytest를 통과한 뒤 PR로 `main`에 반영합니다.
- 결과 수치는 근거 폴더(보고서, 재현 명령, SHA-256)와 함께 ADR에 기록합니다.

## 서드파티 라이선스 고지

v2 웹 학생 모델(`9f83663a`)은 오프라인 학습 단계에서 Meta Platforms, Inc.의 DINOv2(`facebook/dinov2-with-registers-base`, Apache License 2.0)를 교사 백본으로 증류해 만들었으며, 교사 가중치는 배포물에 포함되지 않습니다. 상세 고지는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 있습니다.
