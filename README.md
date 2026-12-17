# LeafTrace

토마토 잎 사진에서 잎과 병반으로 보이는 영역을 분리하고, 잎 면적 대비 병반의 비율을 수치로 기록하는 영상 계측 도구입니다.

> **가장 간단한 확인(설치 없음):** Edge나 Chrome으로 <https://leaftrace-web.leaftrace.workers.dev> 를 열고, 상단에 "준비됨"이 뜨면 이 저장소의 [`samples/photos`](samples/photos) 사진(예: `07_very_large_G4.jpg` → 약 40.2% · G4, `01_no_lesion.jpg` → 0.0% · G0)이나 직접 찍은 잎 사진을 화면에 끌어다 놓습니다. 사진은 브라우저 안에서만 처리됩니다.
> **내 PC에서 처음부터 실행·검사:** 아래 [다른 PC에서 처음부터 실행·검사하기](#다른-pc에서-처음부터-실행검사하기) 절의 명령 한 줄(`tools\setup_and_check.ps1`)을 따릅니다.

## 바로 사용하기

- [웹에서 실행하기](https://leaftrace-web.leaftrace.workers.dev)
- [웹 애플리케이션 설명](web/README.md)
- [모델 선정 근거](docs/DECISIONS/ADR-014-phase4-track-c2-area-loss.md)
- [배포 모델 결정](docs/DECISIONS/ADR-015-web-model-c3.md)

LeafTrace는 병명을 판별하거나 방제 방법을 추천하지 않습니다. 촬영된 잎에서 병반으로 보이는 영역의 면적을 계측하고 기록합니다.

사진과 계측 결과는 사용자의 기기에서 처리합니다. 웹 앱과 모델은 처음 불러올 때 정적 자산으로 다운로드되지만, 분석을 위해 사용자 사진을 외부 서버에 업로드하지 않는 구조입니다.

## 다른 PC에서 처음부터 실행·검사하기

학습이나 원본 데이터 없이, 저장소에 든 샘플(`samples/`: C3 모델, Rust WASM 코어, 사진 16장)만으로 웹 앱·PC 앱·테스트가 동작하는지 확인하는 순서입니다. Windows PowerShell 기준입니다.

1. 필요한 프로그램을 설치합니다. 설치한 뒤에는 PowerShell 창을 새로 엽니다.
   - uv(Python 3.12가 없으면 자동으로 받습니다): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Node.js 22 LTS(22.13 이상, 또는 20.19 이상): <https://nodejs.org>
   - Git(선택): <https://git-scm.com/download/win>. 없으면 GitHub의 **Code → Download ZIP**으로 받아 압축을 풀어도 됩니다.
   - Python, Rust, Visual Studio는 따로 설치하지 않아도 됩니다. 실행용 모델과 빌드된 WASM은 `samples/`에 들어 있습니다.
2. 저장소를 받습니다.

   ```powershell
   git clone https://github.com/incarnation44/LeafTrace.git
   Set-Location LeafTrace
   ```

   ZIP으로 받았다면 압축을 푼 폴더(`LeafTrace-main`)에서 PowerShell을 엽니다.

3. 설치와 검사를 한 번에 돌립니다(처음에는 패키지 내려받기로 수 분 걸립니다).

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\setup_and_check.ps1
   ```

   `uv sync --locked` → 샘플 계측 → `ruff`·`pytest` → `npm ci` → `eslint`·`npm test` → 웹 빌드를 차례로 실행하고, 단계마다 PASS/FAIL을 표로 보여 줍니다. 테스트를 건너뛰려면 `-Quick`을 붙입니다.

4. 샘플 계측만 따로 확인할 때:

   ```powershell
   uv run python tools/sample_check.py
   ```

   마지막 줄이 `결과: PASS (16/16장 일치)`이면 정상입니다. 예: `07_very_large_G4.jpg` 40.2% · G4, `01_no_lesion.jpg` 0.0% · G0.

5. 웹 앱을 띄워 직접 사진을 넣어 봅니다.

   ```powershell
   Set-Location web
   npm run serve
   ```

   Edge나 Chrome에서 `http://127.0.0.1:8788/`을 열고, 상단에 "준비됨"이 뜨면 `samples\photos`의 사진이나 직접 찍은 잎 사진을 끌어다 놓습니다. 사진은 브라우저 안에서만 처리됩니다.

6. PC 데스크톱 앱으로 확인할 때(저장소 루트):

   ```powershell
   uv run python -m leaftrace.gui.app --unet-model samples\model\leaftrace_unet.onnx
   ```

예상 결과(학원 PC, Windows 11, Node 24, torch·Playwright·Rust 미설치 기준): 샘플 16/16 PASS, `pytest` 291 passed · 2 skipped, `npm test` 78 passed · 5 skipped. 건너뛰는 테스트는 torch, Playwright, 소스에서 빌드한 WASM이 있어야 도는 선택 항목입니다. 샘플의 출처와 이용 조건은 [samples/README.md](samples/README.md)에 있습니다. 발표 슬라이드는 [docs/presentation](docs/presentation/)에 있습니다(clone 후 `docs/presentation/index.html`을 브라우저로 열거나 PDF를 봅니다).

## 무엇을 측정하나요?

- 잎과 병반 영역의 화소 수
- 잎 면적 대비 병반 면적비와 계측 범위
- 연결된 병반 영역의 수
- 면적비에 따른 내부 계측 구간 G0~G4
- 촬영 및 계측 품질 검사 결과

측정 결과는 공통 32열 기록 형식(`schema_version = 2`)으로 관리합니다. Python 데스크톱 앱과 명령줄 도구, 웹 애플리케이션에서 사용할 수 있습니다.

## 주요 검증 결과

| 항목 | 결과 | 평가 조건 |
| --- | --- | --- |
| 잎 Dice | 0.9821 | DS-17 검증 20장 |
| 병반 Dice | 0.6261 | DS-17 검증 20장 |
| 면적비 평균 절대오차 | 3.5013%p | DS-17 검증 20장 |
| 교차검증 병반 Dice | 0.631 | 실사진 95장, 5겹 |
| 교차검증 면적비 평균 절대오차 | 4.00%p | 실사진 95장, 5겹 |
| 웹 추론 및 후처리 P95 | 69.9ms | Edge, WASM 6스레드 |
| Python·Rust 마스크 차이 | 0화소 | 실사진 95장 |

현재 배포 기록 기준 모델은 2026-12-16에 확정한 C3 U-Net입니다. 작은 병반과 잎 가장자리 검출에는 한계가 있으며, 촬영 조건에 따라 결과가 달라질 수 있습니다.

[정확도 평가 기록](docs/evidence/phase4/2026-12-10_track_c2/local/gate_c_c3_full_s28_last.json) · [웹 성능 측정](docs/evidence/phase5/2026-12-10_web_model_c3/e2e_c3.json) · [구현 정합성 비교](docs/evidence/phase5/2026-12-16_c3_parity.json)

### 추가 정확도 지표

- Dice: 예측 영역과 정답 영역이 겹치는 정도다. 1에 가까울수록 높다.
- MAE: 예측 면적비와 정답 면적비 사이의 평균 절대오차다.
- %p: 두 백분율 값의 차이다.
- 재현율: 실제 병반 화소 중 검출한 화소의 비율이다.

| 지표 | 결과 | 평가 조건 |
| --- | --- | --- |
| 건강 잎 과검 | 0/100 | C3 건강 검증군 |
| 건강 잎 과검 최대 | 1/48, 2.1% | 5겹 OOF 개발 검증 건강 잎 |
| 건강 잎 과검 | 0/75 | PlantVillage segmented |
| 소형 병반 화소 재현율 | 0.35 | 64화소 미만 |
| 가장자리 화소 재현율 | 0.60 | 가장자리 3화소 |

평가 집단의 구성과 신뢰구간은 아래 접이식 `평가 데이터 구성과 신뢰구간` 영역에 정리했다.

### 실행 성능과 자동 분류

| 지표 | 결과 | 조건 |
| --- | --- | --- |
| 신경망 추론 P95 | 56.1ms | C3, 6스레드 |
| 추론+후처리 P95 | 69.9ms | C3, 6스레드 |
| 디코드 포함 전체 P95 | 74.0ms | 같은 측정 환경 |
| 12MP Long Task | 76·93·73ms | 4000×3000 JPEG, 3회 |
| 별도 반복 측정 최대 | 116ms | 20회 중 1회 기준 초과 |
| 자동 확정률 | 32/95, 약 33.7% | 임계값 조정 표본 |
| 교차검증 자동 확정률 | 36.84% | 겹별 검증 합산 |
| 자동 확정 목표 | 60% 미달 | `target_met: false` |

P95는 측정값 중 95번째 백분위수를 뜻한다.

자동 확정은 병명 진단 확률이 아니라 계측 결과의 검토 필요성을 분류한 결과다. 임계값 조정 표본에서는 자동 확정 32장, 검토 필요 42장, 재촬영 권고 21장으로 나뉘었고, 자동 확정 표본의 MAE는 2.971%p, 교차검증 자동 확정 표본의 MAE는 3.041%p였다. 근거는 [분류 평가 JSON](docs/evidence/phase5/2026-12-10_c3_triage_fit.json)이다.

### 런타임 정합성과 테스트

| 검증 | 결과 | 근거 |
| --- | --- | --- |
| Python ↔ Rust 마스크 | 95장, 차이 0화소 | [정합성 기록](docs/evidence/phase5/2026-12-16_c3_parity.json) |
| Python ↔ Rust 레코드 | 열 차이 없음 | 같은 정합성 기록 |
| JavaScript 대체 경로 | QC 미계산, 일부 열 차이 | 같은 정합성 기록 |
| 웹 자동 테스트 | 82개 통과·1개 건너뜀 | [2026-12-16 검증 기록](docs/evidence/phase5/2026-12-16_c3_model_return.md) |

JavaScript 대체 경로는 실사진 95장에서 Rust 결과와 마스크·면적비가 일치했지만, `analyze_ms`·`extra_json`은 95행, `qc_flags`는 42행에서 달랐다. JavaScript 대체 후처리는 품질 검사 9종을 계산하지 않는다. 세 환경 전체 출력이 항상 동일하다고 표현하지 않는다.

<details>
<summary>평가 데이터 구성과 신뢰구간</summary>

- DS-17 검증 20장: 잎 Dice 0.9821, 병반 Dice 0.6261, 면적비 MAE 3.5013%p를 측정한 평가 집단이다.
- 건강 잎 검증군 100장: C3 건강 잎 과검 0/100을 기록했다.
- 교차검증 실사진 95장: 5겹 교차검증에서 병반 Dice 0.631±0.011, 면적비 MAE 4.00±0.83%p를 기록했다.
- 개발 검증 건강 잎 48장: 5겹 OOF 기준 최대 과검 1/48(2.1%)이다.
- PlantVillage segmented 건강 잎 75장: C3 건강 잎 과검 0/75(0%)이다.

DS-17 통계 불확실성:

- 병반 Dice 95% 신뢰구간: 0.5298~0.7207
- 면적비 MAE 95% 신뢰구간: 2.1688~5.046%p
- 잎 Dice 95% 신뢰구간: 0.9799~0.9843
- 건강 잎 과검률 상한: 3.7%

근거는 [C3 평가 JSON](docs/evidence/phase4/2026-12-10_track_c2/local/gate_c_c3_full_s28_last.json)과 [ADR-014](docs/DECISIONS/ADR-014-phase4-track-c2-area-loss.md)다.

건강 잎 100장에서 과검이 없었다는 결과를 모든 건강 잎에 오탐이 없다는 의미로 확대하지 않는다. 평가 집단은 데이터 분포와 라벨 출처가 달라 서로 합산하지 않는다. 공개 검증 기록과 별도 관리 절차로 수행하는 최종 평가는 구분한다.

</details>

## 계측 파이프라인

### 1단계. 사진 입력과 전처리

- 사진 방향 정보(EXIF)를 적용한다.
- 작업 해상도는 긴 변 최대 1024px로 축소한다.
- 정수 기반 면적 축소를 사용한다.
- U-Net 경로는 256×256 레터박스와 ImageNet 평균·표준편차 정규화를 적용한다.
- 규칙 엔진 경로는 U-Net의 256×256 입력을 거치지 않고 별도 전처리와 분할을 수행한다.

관련 구현: `src/leaftrace/core/io.py`, `src/leaftrace/core/int_area.py`, `src/leaftrace/core/letterbox.py`, `web/src/image.js`, `web/src/decode_worker.js`, `web/src/pipeline.js`. 규격은 [SPEC-unet-preprocess.md](docs/DECISIONS/SPEC-unet-preprocess.md)를 따른다.

### 2단계. 잎·병반 영역 분할

기본 모델 경로는 C3 U-Net과 MobileNetV3-Small 인코더를 사용해 ONNX 추론으로 배경·잎·병반 3클래스를 분할한다. 규칙 기반 경로는 결정적 Lab 색 변환, 배경 추정, 잎 영역 분할, 규칙 기반 병반 검출을 사용한다.

모델을 사용할 수 없을 때의 규칙 엔진은 사용자가 선택할 수 있는 별도 경로다. 모델 로드 실패 시 자동으로 전환하지 않는다.

관련 구현: `src/leaftrace/unet/ort_runner.py`, `src/leaftrace/core/leaf_seg.py`, `src/leaftrace/core/lesion_rule.py`, `src/leaftrace/core/det_lab.py`, `web/src/engine.js`, `web/src/rule_engine.js`.

### 3단계. 후처리·정량·품질 검사

신경망 출력 확률을 작업 해상도로 복원한 뒤 이중 임계값과 영역 정리를 적용한다. 잎·병반 화소 수를 계산하고 면적비와 계측 범위, 연결 영역 기반 병반 수, 내부 등급 G0~G4, 품질 검사 9종을 계산한다.

면적비 계산식:

```
병반 면적비(%) = 잎 내부 병반 화소 수 ÷ 전체 잎 화소 수 × 100
```

`ratio_lo`와 `ratio_hi`는 임계값에 따른 계측 하한·상한이다. 통계적 95% 신뢰구간과 다른 개념이다. 근거는 `src/leaftrace/core/quantify.py:33~46`이다.

관련 구현: `src/leaftrace/core/quantify.py`, `src/leaftrace/core/qc.py`, `rust/lt_core/src/unet_post.rs`, `rust/lt_core/src/quantify.rs`, `rust/lt_core/src/qc.rs`, `web/src/postprocess.js`, `web/src/triage.js`.

### 4단계. 결과 기록과 내보내기

`schema_version 2`의 32열 공통 스키마로 결과를 기록한다. Python은 CSV와 SQLite로 저장하고, 웹은 CSV·TSV·JSONL 내보내기와 결과 이미지·인쇄 보고서를 제공한다. 브라우저 최근 계측 목록은 최근 결과를 화면에서 다시 보기 위한 목록이며, 원본 사진을 브라우저 저장소에 영구 보관하는 기능이 아니다. 비진단 고지 코드 `NON_DIAGNOSTIC_V1`을 유지한다.

관련 구현: `src/leaftrace/record/schema.py`, `src/leaftrace/record/csv_io.py`, `src/leaftrace/record/sqlite_io.py`, `rust/lt_core/src/record.rs`, `web/src/record.js`, `web/src/report.js`, `web/src/history.js`.

## 아키텍처

### 사용자 관점의 계측 흐름

```mermaid
flowchart TD
    A["토마토 잎 사진"] --> B["1단계 입력·전처리<br/>방향 보정 · 작업 해상도 축소"]
    B --> C["2단계 C3 U-Net 분할<br/>ONNX Runtime · 입력 256×256"]
    B --> D["2단계 규칙 기반 분할<br/>결정적 Lab 색 변환"]
    C --> E["3단계 후처리·정량·품질 검사<br/>면적비 · 병반 수 · G0~G4 · QC 9종"]
    D --> E
    E --> F["4단계 32열 결과 기록<br/>CSV · SQLite · 웹 보고서"]
```

### 개발자 관점의 3종 런타임 구조

```mermaid
flowchart TD
    PY["Python 정본<br/>규칙 기반 분석 · ONNX Runtime 추론<br/>후처리·정량·QC · 32열 레코드"]
    RS["Rust lt_core<br/>네이티브 코어 · WASM 규칙 엔진<br/>U-Net 후처리 · 정량·QC·레코드"]
    WEB["Web JavaScript<br/>화면·사진 입력·디코드 · ONNX Runtime Web 추론<br/>Rust WASM 후처리 호출 · JavaScript 대체 후처리"]

    PY <-->|정합성 검증| RS
    WEB -->|호출| RS
```

- Python은 계측 기준 구현과 평가 도구를 담당한다.
- Rust는 동일한 계측 로직을 네이티브와 WebAssembly로 제공한다.
- Web은 사용자 인터페이스, 브라우저 추론, 기록 및 내보내기를 담당한다.
- ONNX Runtime의 WASM 추론과 프로젝트의 `lt_core.wasm`은 별도 역할이다. 전자는 신경망 추론을 실행하고, 후자는 후처리·정량·품질 검사·레코드 생성을 담당한다.
- JavaScript 대체 후처리는 품질 검사 9종을 계산하지 않는다.
- 세 환경 전체 출력의 무조건적인 완전 일치를 주장하지 않는다.

관련 설계 문서: [ADR-010](docs/DECISIONS/ADR-010-phase5-rust-core-parity.md), [web-rust-contract.md](docs/plans/web-rust-contract.md), [SPEC-unet-preprocess.md](docs/DECISIONS/SPEC-unet-preprocess.md).

## 모델 선정과 검증 방법

C3는 실사진 95장 5겹 교차검증 결과를 바탕으로 선택했다. 면적 오차를 줄이기 위한 손실 설계와 병반 클래스 가중치 조정을 포함하며, 교차검증 면적비 MAE는 4.00%p다. 자세한 후보 비교는 [ADR-014](docs/DECISIONS/ADR-014-phase4-track-c2-area-loss.md)에 기록했다.

기존 배포 모델(`508f74e1`)과 비교하면 DS-17 검증 20장에서 병반 Dice는 0.586에서 0.626으로 증가했지만, 면적비 MAE는 2.85%p에서 3.5013%p로 증가했다. 작은 병반과 가장자리 화소 검출 성능에는 불리한 결과가 있었고, Dice 차이의 95% 신뢰구간이 0을 포함하므로 통계적으로 확실한 우위라고 단정하지 않는다.

| 항목 | 값 |
| --- | --- |
| 배포 기록 기준 | 2026-12-16 |
| 모델 | C3 |
| 구조 | U-Net + MobileNetV3-Small |
| 입력 | 256×256 |
| 출력 | 3클래스(배경·잎·병반) |
| ONNX SHA-256 | `16c7e39e…` |
| Rust WASM SHA-256 | `ada2db75…` |

전체 SHA-256과 바이너리 빌드·검증 방법은 아래 접이식 영역에 정리했다.

<details>
<summary>모델 버전과 SHA-256 확인</summary>

- 배포 기록 기준 날짜: 2026-12-16
- 모델: C3 U-Net + MobileNetV3-Small, 입력 256×256, 출력 3클래스(배경·잎·병반)
- ONNX SHA-256: `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149`
- Rust WASM SHA-256: `ada2db7538f69853ba071bf4f3263a7ce421abadbdfb33446846f2e30ebf2046`
- 모델과 코어 바이너리는 Git에 포함하지 않는다. 웹 빌드는 `--model`과 `--wasm`으로 외부 파일을 전달한다.
- ONNX는 `web/public/config.json`의 `modelSha256`과 빌드·브라우저 로드 시 대조한다. Rust WASM은 빌드 시 입력 파일 해시를 빌드 설정에 기록하고, 2026-12-16 배포 기록의 기준 해시와 실제 빌드 결과 `dist/wasm/lt_core.wasm`·`dist/config.json`을 별도로 대조한다.
- 근거: [ADR-014](docs/DECISIONS/ADR-014-phase4-track-c2-area-loss.md), [ADR-015](docs/DECISIONS/ADR-015-web-model-c3.md), [C3 평가 JSON](docs/evidence/phase4/2026-12-10_track_c2/local/gate_c_c3_full_s28_last.json), [배포 복귀 기록](docs/evidence/phase5/2026-12-16_c3_model_return.md)

</details>

## 32열 공통 레코드

- `schema_version`은 2다.
- 32개 열의 이름과 순서는 Python(`src/leaftrace/constants.py`), Rust(`rust/lt_core/src/record.rs`), Web(`web/src/record.js`)에서 일치한다.
- `image_h`와 `work_h`는 각각 29·30번째 열이다. 보기 편하다는 이유로 직렬화 순서를 바꾸지 않는다.
- `ratio_lo`와 `ratio_hi`는 임계값에 따른 계측 하한·상한이다. 통계적 신뢰구간이 아니다.
- `disclaimer_code`는 `NON_DIAGNOSTIC_V1`이다.

<details>
<summary>32열 레코드 전체 필드와 순서</summary>

| 순번 | 필드명 | 의미 |
| --- | --- | --- |
| 1 | schema_version | 기록 규격 버전 |
| 2 | result_id | 결과 식별자 |
| 3 | run_id | 실행 식별자 |
| 4 | ts_utc | 협정 세계시 기준 기록 시각 |
| 5 | file_path | 입력 파일 경로 또는 식별 정보 |
| 6 | file_sha256 | 입력 파일 해시 |
| 7 | sample_id | 표본 식별자 |
| 8 | leaf_id | 잎 식별자 |
| 9 | condition | 촬영 조건 |
| 10 | leaf_method | 잎 영역 분할 방법 |
| 11 | lesion_method | 병반 영역 분할 방법 |
| 12 | params_hash | 분석 설정 식별 해시 |
| 13 | image_w | 원본 이미지 너비 |
| 14 | work_w | 작업 이미지 너비 |
| 15 | status | 분석 상태 |
| 16 | error_code | 오류 코드 |
| 17 | leaf_px | 잎 화소 수 |
| 18 | lesion_px | 병반 화소 수 |
| 19 | ratio_pct | 병반 면적비 |
| 20 | ratio_lo | 계측 범위 하한 |
| 21 | ratio_hi | 계측 범위 상한 |
| 22 | lesion_count | 병반 연결 영역 수 |
| 23 | grade | 내부 계측 등급 |
| 24 | qc_flags | 품질 검사 플래그 |
| 25 | analyze_ms | 분석 시간 |
| 26 | px_per_cm | 길이 환산용 화소 기준 |
| 27 | disclaimer_code | 비진단 고지 코드 |
| 28 | extra_json | 부가 정보 |
| 29 | image_h | 원본 이미지 높이 |
| 30 | work_h | 작업 이미지 높이 |
| 31 | engine | 계측 엔진 식별자 |
| 32 | model_sha | 사용 모델 해시 식별값 |

필드 자료형, 필수 여부, 빈 값 허용 조건은 `src/leaftrace/record/schema.py`와 각 직렬화 구현을 확인해야 한다.

</details>

내부 등급은 프로젝트 내부 계측 구간이며 질병의 심각도나 방제 필요성 판정이 아니다.

| 내부 등급 | 병반 면적비 |
| --- | --- |
| G0 | 1% 미만 |
| G1 | 1% 이상 5% 미만 |
| G2 | 5% 이상 15% 미만 |
| G3 | 15% 이상 30% 미만 |
| G4 | 30% 이상 |

등급 경계의 근거는 `src/leaftrace/constants.py:15~16`이다.

품질 검사 9종은 다음과 같다.

| 코드 | 설명 |
| --- | --- |
| BLUR | 초점·흐림 |
| OVEREXP | 과다 노출 |
| LOW_CHROMA | 낮은 채도 |
| SPECULAR | 반사광 |
| BG_NONUNIFORM | 불균일한 배경 |
| GRADE_AMBIG | 등급 경계 불확실성 |
| GATE_ZEROED | 게이트에 의한 0 처리 |
| MULTI_LEAF | 여러 잎 감지 |
| LEAF_TOUCHES_BORDER | 잎이 사진 경계에 닿음 |

JavaScript 대체 후처리는 이 품질 검사 9종을 계산하지 않으며, 해당 경로의 `qc_flags`는 비어 있다.

## 실행 방법

### 웹에서 바로 사용하기

웹 애플리케이션 주소는 [https://leaftrace-web.leaftrace.workers.dev](https://leaftrace-web.leaftrace.workers.dev)다. 사진을 서버에 업로드하는 방식이 아니라 브라우저 안에서 사진 디코드, 모델 추론, 후처리와 기록을 수행한다.

처음 접속할 때는 앱과 모델을 정적 자산으로 내려받는다. 서비스 워커 캐시가 설치된 뒤에는 오프라인 환경에서도 동작할 수 있다. 모델을 불러오지 못한 경우에도 Rust WASM 규칙 엔진이 준비된 환경에서는 사용자가 모델 없이 계측하는 방식을 선택할 수 있다.

자세한 화면 기능과 배포 구성은 [web/README.md](web/README.md)를 참고한다.

### 개발 환경

| 도구 | 요구 환경 |
| --- | --- |
| Python | 3.12 이상 |
| Python 패키지 관리 | uv |
| Node.js | 개발 검증은 22.13 이상인 22 계열 권장 |
| Rust | 1.97.0 |
| Rust 대상 | wasm32-unknown-unknown |
| 데스크톱 화면 | PySide6 |
| 추론 | ONNX Runtime, ONNX Runtime Web |

브라우저 실행 요구사항은 최신 데스크톱·모바일 브라우저이고, 개발 검증 도구 요구사항과 분리한다. 설정 근거는 `pyproject.toml`, `web/package.json`, `web/package-lock.json`, `rust/rust-toolchain.toml`, `.github/workflows/ci.yml`이다.

### PC 데스크톱 앱

저장소 루트에서 실행한다.

```powershell
uv sync --locked
uv run python -m leaftrace.gui.app
```

외부 ONNX 모델을 지정하는 선택 실행:

```powershell
uv run python -m leaftrace.gui.app --unet-model "<ONNX 모델 경로>"
```

모델 파일은 저장소에 포함되지 않는다. 진입점 근거는 `src/leaftrace/gui/app.py:235~258`이다.

### 명령줄 일괄 분석

저장소 루트에서 실행한다.

```powershell
uv run leaftrace analyze "<사진 또는 폴더 경로>" --out-csv results.csv --out-db results.db --spreadsheet-safe
```

옵션:

- `input`: 사진 파일 또는 폴더.
- `--profile`: 규칙 프로파일 JSON 경로.
- `--leaf-method`: 잎 영역 분할 방법 선택.
- `--condition`: 촬영 조건 기록.
- `--out-csv`: CSV 출력 경로.
- `--out-db`: SQLite 출력 경로.
- `--spreadsheet-safe`: 스프레드시트에서 수식으로 해석될 수 있는 선행 문자를 안전하게 처리.

CLI는 현재 확인된 규칙 기반 분석 경로를 사용한다. 명령 정의는 `src/leaftrace/cli/main.py`와 `src/leaftrace/__init__.py`에 있다.

### 웹 로컬 빌드

저장소 루트에서 시작한다.

```powershell
Set-Location web
npm ci
node scripts/build.mjs --model "<leaftrace_unet.onnx 경로>" --wasm "<lt_core.wasm 경로>"
npm run serve
```

접속 주소는 `http://127.0.0.1:8788/`이다.

- 저장소만 복제하면 모델 바이너리가 포함되지 않는다.
- 현재 C3 모델을 제공받는 공식 공개 다운로드 경로는 확인되지 않았다. 존재하지 않는 다운로드 링크를 대신 만들지 않는다.
- Rust WASM 코어는 직접 빌드하거나 검증된 산출물을 사용한다.
- 모델 없는 `npm run build`는 빌드 점검용이며 정식 모델 계측 환경과 다르다.
- 기본 빌드 출력 폴더 `web/dist/`는 빌드할 때 다시 생성된다. 보존할 자료를 이 폴더에 두지 않는다.

빌드 스크립트는 `web/scripts/build.mjs`, 로컬 서버는 `web/scripts/serve.mjs`에 있다.

## 저장소 구조

주요 디렉터리 역할:

| 경로 | 역할 |
| --- | --- |
| `src/leaftrace/core/` | 사진 처리, 규칙 기반 분할, 정량, 품질 검사 |
| `src/leaftrace/unet/` | Python ONNX 추론 |
| `src/leaftrace/gui/` | PySide6 데스크톱 화면 |
| `src/leaftrace/cli/` | 단일 사진 및 폴더 분석 명령 |
| `src/leaftrace/record/` | 32열 검증, CSV·SQLite 입출력 |
| `src/leaftrace/evalkit/` | 평가 지표, 통계, 교란 생성, 비교 기준 |
| `rust/lt_core/` | 네이티브 및 WASM 계측 코어 |
| `rust/lt_check/` | 정합성·기준값·성능 대조 도구 |
| `web/public/` | 정적 화면, 배포 설정, 서비스 워커 |
| `web/src/` | 브라우저 분석 및 사용자 인터페이스 |
| `web/scripts/` | 빌드, 미리보기, 정합성, 종단 간 검증 |
| `profiles/` | 규칙 설정 및 색 변환 표 |
| `tools/phase4/` | 모델 학습·내보내기·평가 관련 도구 |
| `tools/phase5/` | Python·Rust·Web 대조 검증 도구 |
| `tests/` | Python 회귀 테스트 |
| `docs/DECISIONS/` | 기술 결정과 규격 |
| `docs/evidence/` | 실측 및 실험 근거 |
| `docs/plans/` | 구현 계약과 설계 |
| `docs/presentation/` | 발표용 근거 정리 |

웹의 세부 모듈 설명은 [web/README.md](web/README.md)로 연결한다. `data/`는 저장소에 존재하며 `data/DATASET_MANIFEST.json`이 추적되지만, 원본 데이터와 처리 데이터(`data/raw/`, `data/processed/`)는 Git에 포함되지 않는다.

<details>
<summary>주요 저장소 구조</summary>

```text
LeafTrace/
├─ README.md
├─ THIRD_PARTY_NOTICES.md
├─ pyproject.toml
├─ uv.lock
├─ .python-version
├─ .gitignore
├─ .github/
│  └─ workflows/
│     └─ ci.yml
├─ src/
│  └─ leaftrace/
│     ├─ __init__.py
│     ├─ constants.py
│     ├─ hashing.py
│     ├─ paths.py
│     ├─ cli/
│     │  └─ main.py
│     ├─ core/
│     │  ├─ io.py
│     │  ├─ int_area.py
│     │  ├─ det_lab.py
│     │  ├─ letterbox.py
│     │  ├─ leaf_seg.py
│     │  ├─ lesion_rule.py
│     │  ├─ pipeline.py
│     │  ├─ quantify.py
│     │  ├─ qc.py
│     │  └─ types.py
│     ├─ unet/
│     │  └─ ort_runner.py
│     ├─ record/
│     │  ├─ schema.py
│     │  ├─ csv_io.py
│     │  └─ sqlite_io.py
│     ├─ gui/
│     │  ├─ app.py
│     │  ├─ widgets.py
│     │  └─ overlays.py
│     └─ evalkit/
│        ├─ metrics.py
│        ├─ stats.py
│        ├─ perturb.py
│        └─ baselines.py
├─ rust/
│  ├─ Cargo.toml
│  ├─ Cargo.lock
│  ├─ rust-toolchain.toml
│  ├─ README.md
│  ├─ lt_core/
│  │  └─ src/
│  │     ├─ lib.rs
│  │     ├─ wasm_api.rs
│  │     ├─ unet_post.rs
│  │     ├─ leaf_seg.rs
│  │     ├─ lesion_rule.rs
│  │     ├─ quantify.rs
│  │     ├─ record.rs
│  │     ├─ qc.rs
│  │     ├─ int_area.rs
│  │     └─ det_lab.rs
│  └─ lt_check/
│     ├─ src/
│     ├─ js/
│     └─ tests/
├─ web/
│  ├─ README.md
│  ├─ package.json
│  ├─ package-lock.json
│  ├─ eslint.config.js
│  ├─ wrangler.jsonc
│  ├─ public/
│  │  ├─ index.html
│  │  ├─ config.json
│  │  ├─ _headers
│  │  ├─ sw.js
│  │  ├─ app.css
│  │  └─ tokens.css
│  ├─ src/
│  ├─ scripts/
│  │  ├─ build.mjs
│  │  ├─ serve.mjs
│  │  ├─ e2e.mjs
│  │  └─ parity_cli.mjs
│  └─ test/
├─ profiles/
│  ├─ tomato_v1.json
│  └─ lab_tables.json
├─ data/
│  └─ DATASET_MANIFEST.json
├─ tools/
│  ├─ data/
│  ├─ synth/
│  ├─ phase4/
│  └─ phase5/
├─ tests/
└─ docs/
   ├─ DECISIONS/
   ├─ evidence/
   ├─ plans/
   └─ presentation/
```

</details>

## 개발 및 테스트

### Python

```powershell
uv sync --locked
uv run ruff check src tools tests
$env:QT_QPA_PLATFORM = "offscreen"
uv run pytest -v
```

### Web

저장소 루트에서 시작한다.

```powershell
Set-Location web
npm ci
npm run lint
npm test
npm run build
```

`npm run build`는 모델과 WASM 없이 빌드 점검용으로 실행한다. 정식 배포 빌드는 `웹 로컬 빌드` 절의 `--model`·`--wasm` 명령을 사용한다.

### Rust

저장소 루트에서 시작한다.

```powershell
Set-Location rust
cargo fmt --all -- --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo clippy --release --locked -p lt_core --lib --target wasm32-unknown-unknown -- -D warnings
cargo test --locked
cargo build --release -p lt_core --lib --target wasm32-unknown-unknown
```

### Python·Web·Rust 정합성

저장소 루트에서 시작한다.

```powershell
$env:LT_CORE_WASM = "<lt_core.wasm 경로>"
uv run pytest tests/test_web_parity.py -v
```

<details>
<summary>Python·Rust·Web 개발 환경 및 전체 검증 절차</summary>

- 개발 환경: Python 3.12 이상, uv, Node.js 22.13 이상(22 계열 권장), Rust 1.97.0과 `wasm32-unknown-unknown` 대상, PySide6, ONNX Runtime, ONNX Runtime Web.
- Python 정적 검사와 테스트: Ruff, pytest.
- Web 검사: ESLint, Node 테스트, 모델 없는 빌드 점검.
- Rust 검사: 포맷 검사, Clippy(네이티브·WASM), 단위 테스트, WASM 빌드.
- 정합성 검증: Python↔Rust 마스크·32열 레코드, JavaScript 대체 경로의 차이 확인.
- CI의 네이티브·WASM 대조 명령은 `uv run python -m tools.phase5.run_port_checks --work "$RUNNER_TEMP/port_checks"`이며 `RUNNER_TEMP`가 정의된 CI 환경에서 실행한다.
- [.github/workflows/ci.yml](.github/workflows/ci.yml)의 일반 Python·Web 작업은 push·pull request에서 실행된다. Rust WASM 작업(`wasm-gate`)은 수동 실행이거나 저장소 변수 `ENABLE_WASM=1`일 때만 실행된다. 모든 Git 변경마다 WASM 검증이 자동 수행된다고 단정하지 않는다.
- 외부 모델과 원본 데이터는 저장소에 없으므로 해당 파일이 필요한 검증은 별도로 준비해야 한다.
- Python 테스트 중 일부는 `torch`가 없으면 건너뛰고, 웹 테스트 중 일부는 Playwright가 없으면 건너뛴다.

</details>

## 알려진 한계

- 토마토 단일 잎을 대상으로 설계했다. 다른 작물이나 여러 잎이 포함된 사진의 성능을 보장하지 않는다.
- 병반처럼 보이는 영역을 계측하며 병명을 진단하지 않는다.
- 64화소 미만 소형 병반의 화소 재현율은 0.35다.
- 가장자리 3화소의 재현율은 0.60이다.
- 일부 평가 집단에서는 기존 모델보다 면적 오차가 증가했다.
- 자동 확정률은 목표 60%에 도달하지 못했다.
- 12MP 사진에서 별도 반복 시험 중 100ms를 초과한 사례가 있다.
- 순수 JavaScript 후처리는 품질 검사 9종을 제공하지 않는다.
- 브라우저 디코더와 실행 환경에 따라 화소 경계 및 처리 시간이 달라질 수 있다.
- 전체 학습 데이터와 모델 가중치는 Git에 포함되지 않는다.
- 공개 검증 기록과 독립적인 최종 평가를 혼동하지 않는다.
- 최신 직접 측정 근거가 없는 변형 안정성 수치는 확정 성능으로 제시하지 않는다.

## 설계 결정과 실측 자료

| 문서 | 담당 역할 |
| --- | --- |
| [web/README.md](web/README.md) | 화면 기능, 모듈, 빌드, 실행, 배포 |
| [rust/README.md](rust/README.md) | 네이티브·WASM 빌드와 호출 방식 |
| [docs/DECISIONS/](docs/DECISIONS/) | 기술 선택 근거와 변경 이력 |
| [SPEC-unet-preprocess.md](docs/DECISIONS/SPEC-unet-preprocess.md) | 입력 크기, 레터박스, 정규화 |
| [ADR-010](docs/DECISIONS/ADR-010-phase5-rust-core-parity.md) | 언어 간 구현 대조 |
| [ADR-014](docs/DECISIONS/ADR-014-phase4-track-c2-area-loss.md) | 모델 선택과 교차검증 |
| [ADR-015](docs/DECISIONS/ADR-015-web-model-c3.md) | 모델 해시와 브라우저 실측 |
| [docs/evidence/](docs/evidence/) | 측정 JSON, 보고서, 체크섬 |
| [증거 체크섬 기준](docs/evidence/README.md) | 공개본 검증 목록과 역사적 체크섬 기준 |
| [web-rust-contract.md](docs/plans/web-rust-contract.md) | 웹과 Rust의 역할 및 인터페이스 |
| [발표 근거](docs/presentation/evidence-model-and-architecture.md) | 모델과 아키텍처 설명 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 외부 라이브러리 및 모델 관련 고지 |

[ADR-013](docs/DECISIONS/ADR-013-phase4-stage2-real-finetune-and-web-model.md) 등 과거 모델 선정 문서는 역사적 결정 기록이며, 현행 배포 모델은 [ADR-015](docs/DECISIONS/ADR-015-web-model-c3.md)를 따른다.

## 서드파티 고지

- **MobileNetV3-Small (`tu-tf_mobilenetv3_small_100`)**: `timm`(Apache License 2.0) / `segmentation-models-pytorch`(MIT License) 기반 U-Net 인코더 백본.
- **ONNX Runtime Web (`onnxruntime-web` 1.31.1)**: Microsoft Corporation, MIT License.
- **ONNX Runtime**: ONNX 모델 추론에 사용한다.

상세 고지는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리했다.
