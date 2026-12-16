# LeafTrace

토마토 단일 잎 사진에서 잎과 병반 영역을 분리해 병반 면적 비율(%), 병반 수, 내부 등급(G0~G4), 촬영 품질(QC)을 32열 정본 레코드로 계측하는 비진단 영상 분석 도구입니다.

> **비진단 계측(`NON_DIAGNOSTIC_V1`)**: 병명을 판별하거나 방제 방법을 권하지 않습니다. 촬영된 잎의 병반 면적을 정량 기록하는 용도로만 사용합니다.

## 핵심 원칙

- **기기 내 처리**: 이미지와 결과를 외부 서버로 전송하지 않습니다. 웹 애플리케이션은 `CSP connect-src 'self'`로 외부 연결을 차단합니다(전송 0바이트).
- **일관된 계측 규격**: Python, Rust(WASM), Web(JavaScript) 구현이 같은 전처리, 후처리, 정량, 32열 레코드 규격을 따릅니다.
- **재현 가능한 근거**: 규칙 매개변수, 모델 해시, 실사진 대조 결과를 저장소에 기록합니다.

## 동작 방식

1. **전처리**: EXIF 방향 보정, 작업 해상도 축소(긴 변 1024 px 이하), 256×256 레터박스, ImageNet 정규화.
2. **분할**: 3클래스(배경·잎·병반) U-Net(MobileNetV3-Small 인코더) ONNX 추론. 규칙 엔진은 고정 Lab 색 변환과 배경 모델, 이중 임계값으로 잎과 병반을 분할합니다.
3. **후처리**: float32 softmax, 이중 임계 히스테리시스, 영역 정리, QC 9종 판정.
4. **정량**: 잎·병반 픽셀 수, 병반 면적 비율(%), 신뢰 구간, 병반 수, 등급(G0~G4).
5. **기록**: 32열 고정 스키마(`schema_version = 2`)를 UTF-8 CSV, SQLite, 브라우저 이력으로 저장합니다.

### 모델·WASM·후처리 구조

| 계층 | 구현 | 역할 |
|---|---|---|
| 추론 | `onnxruntime-web` / `onnxruntime` / WASM | 256×256 입력 U-Net ONNX 추론 |
| 후처리 | `rust/lt_core` WASM (`lt_core.wasm`) | softmax, 임계값, 모폴로지, 면적·등급·QC·32열 레코드 |
| 대체 경로 | Web JS 폴백, Python 정본 | 같은 규격의 후처리 및 정량 |
| 배포 | Cloudflare Workers 정적 자산 | [leaftrace-web.leaftrace.workers.dev](https://leaftrace-web.leaftrace.workers.dev) |

모델 가중치(`*.onnx`)와 생성 번들은 저장소에 커밋하지 않고, 빌드 시 외부 경로에서 SHA-256 검증을 거쳐 주입합니다.

### 32열 정본 레코드

| 구분 | 내용 |
|---|---|
| 식별·메타 | `schema_version`, `result_id`, `run_id`, `ts_utc`, `file_path`, `file_sha256`, `sample_id`, `leaf_id`, `condition`, `leaf_method`, `lesion_method`, `params_hash` |
| 해상도·상태 | `image_w`, `image_h`, `work_w`, `work_h`, `status`, `error_code` |
| 정량·등급 | `leaf_px`, `lesion_px`, `ratio_pct`, `ratio_lo`, `ratio_hi`, `lesion_count`, `grade`, `qc_flags` |
| 실행·고지 | `analyze_ms`, `px_per_cm`, `disclaimer_code`, `extra_json`, `engine`, `model_sha` |

- **등급**: G0(< 1%), G1(1~5%), G2(5~15%), G3(15~30%), G4(≥ 30%).
- **QC 9종**: `BLUR`, `OVEREXP`, `LOW_CHROMA`, `SPECULAR`, `BG_NONUNIFORM`, `GRADE_AMBIG`, `GATE_ZEROED`, `MULTI_LEAF`, `LEAF_TOUCHES_BORDER`.

## 저장소 구조

| 경로 | 역할 |
|---|---|
| `src/leaftrace/` | Python 정본: 규칙 엔진, U-Net 추론, CLI, PySide6 GUI, 레코드 입출력, 평가 도구 |
| `rust/` | Python과 대조 검증하는 네이티브·WASM 코어 및 벤치 도구 |
| `web/` | 브라우저 추론·배치·리포트 앱 및 단위·E2E 검증 |
| `profiles/` | 규칙 엔진 프로파일과 결정적 Lab 변환 표 |
| `tools/` | 데이터 정제·분할, 학습·게이트 평가, 포트 대조 스크립트 |
| `docs/` | 설계 결정(`DECISIONS/`), 구현 계약(`plans/`), 실측 근거(`evidence/`) |
| `tests/` | Python 회귀 테스트 |
| `data/DATASET_MANIFEST.json` | 데이터 분할·무결성 기록(원본 이미지는 저장소 밖) |

## 실행

요구 환경: Python 3.12 이상(`uv`), Node.js 20 이상. Rust 1.97.0은 WASM 코어 빌드 시 선택 사항입니다.

```powershell
# Python 환경 및 CLI
uv sync --locked
uv run leaftrace analyze <사진 또는 폴더> --out-csv results.csv --out-db results.db --spreadsheet-safe

# 데스크톱 앱
uv run python -m leaftrace.gui.app

# 웹 앱 빌드 및 로컬 실행
cd web
npm ci
node scripts/build.mjs --model <leaftrace_unet.onnx 경로> --wasm <lt_core.wasm 경로>
npm run serve
```

## 검증

```powershell
uv run ruff check src tools tests
$env:QT_QPA_PLATFORM = "offscreen"
uv run pytest

cd web
npm run lint
npm test
```

## 라이선스 및 서드파티 고지

MobileNetV3-Small(`timm`, `segmentation-models-pytorch`)과 ONNX Runtime Web(`onnxruntime-web`)을 사용합니다. 상세 내용은 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)를 참고하세요.
