# 해결 2 — 384/512 ONNX 내보내기와 추론기 입력 크기 자동 인식

- 작성일: 2026-12-04
- 범위: `tools/phase4/train_unet_kaggle.py`, `src/leaftrace/unet/ort_runner.py`, `src/leaftrace/unet/__init__.py`, `tests/test_phase4_unet.py`
- 손대지 않은 것: `src/leaftrace/core/*`, `profiles/tomato_v1.json`, `tools/phase4/build_ds18_package.py`, `tests/test_phase4_ds18.py`
- 같이 볼 파일: `ort_input_shape_check.json` (이 폴더)

## 1. 왜 바꿨나

지금 모델 `leaftrace_unet.onnx`는 입력이 `[1,3,256,256]`으로 고정돼 있다. 384나 512 텐서를 넣으면 onnxruntime이 `INVALID_ARGUMENT : Got invalid dimensions for input`으로 멈춘다(이번에도 다시 확인함, 3절). 웹에서 해상도 후보를 재려면 크기별 모델 파일이 있어야 하고, PC 추론기도 그 파일을 넣었을 때 알아서 맞는 크기로 줄여 넣어야 한다.

## 2. 바꾼 내용

### 2-1. 학습 스크립트 (`train_unet_kaggle.py`)

| 옵션 | 기본값 | 동작 |
| --- | --- | --- |
| `--export-sizes 256,384,512` | 없음 → 체크포인트 `input_size`(256) 하나 | 쉼표로 나눈 크기마다 고정 크기 ONNX를 하나씩 내보낸다. 각 크기는 32의 배수여야 하고 아니면 학습 시작 전에 `parser.error`로 멈춘다 |
| `--export-dynamic-hw` | 꺼짐 | 높이·너비 축을 `height`/`width` 기호 축으로 둔 파일을 하나 더 만든다. Gate D와 속도 측정은 `--export-sizes`의 모든 크기에서 돈다 |

32의 배수를 강제하는 이유: MobileNetV3-Small 인코더가 1/32까지 줄이고, U-Net 디코더가 같은 크기의 skip 연결을 더하기 때문이다.

파일 이름 규칙 (`export_size_artifact_names`):

| 크기 | ONNX | 매니페스트 | Gate D | INT8 |
| --- | --- | --- | --- | --- |
| 256 (학습 크기) | `leaftrace_unet.onnx` | `MODEL_MANIFEST.json` | `gate_d_report.json` | `leaftrace_unet_int8.onnx` |
| 384 | `leaftrace_unet_384.onnx` | `MODEL_MANIFEST_384.json` | `gate_d_report_384.json` | `leaftrace_unet_384_int8.onnx` |
| 512 | `leaftrace_unet_512.onnx` | `MODEL_MANIFEST_512.json` | `gate_d_report_512.json` | `leaftrace_unet_512_int8.onnx` |
| 동적 H/W | `leaftrace_unet_dynhw.onnx` | `MODEL_MANIFEST_dynhw.json` | `gate_d_report_dynhw.json` (`per_size` 안에 크기별 결과) | `leaftrace_unet_dynhw_int8.onnx` |
| `--export-ckpt last` + 512 | `leaftrace_unet_last_512.onnx` | `MODEL_MANIFEST_last_512.json` | … | … |

- 내보내기 설정은 그대로다: `opset_version=17`, `dynamo=False`, `do_constant_folding=True`, 입력 이름 `input`, 출력 이름 `logits`. 고정 크기는 `dynamic_axes=None`, 동적 파일만 `{"input": {2: "height", 3: "width"}, "logits": {2: "height", 3: "width"}}`를 넘긴다.
- 256이 아닌 파일의 매니페스트에만 `trained_input_size`, `dynamic_hw`, `input_shape`, `checked_input_sizes`, `bench_fp32_by_size`가 붙는다. `MODEL_MANIFEST.json`의 키 구성은 바뀌지 않는다.
- 파일이 두 개 이상 나오면 `EXPORT_INDEX.json`에 파일명·크기·SHA-256·Gate D 통과 여부를 모아 둔다. 옵션 없이 돌리면 이 파일은 생기지 않는다.
- `gate_d_parity`, `benchmark_onnx`는 `input_size` 인자를 받는다(기본 256). 결과 딕셔너리에 `input_size` 키가 하나 늘었다.

### 2-2. 추론기 (`ort_runner.py`)

- `resolve_unet_input_hw(session, input_size=None)`를 새로 두었다. 세션 첫 입력의 `shape`를 읽어
  - `[1,3,H,W]` 숫자면 그 `(H, W)`를 쓴다. `input_size`를 같이 줬는데 숫자가 다르면 `ValueError`.
  - `'height'`, `'width'`, `None` 같은 기호 축이면 `input_size`(없으면 256)를 쓴다. 이때 32의 배수가 아니면 `ValueError`.
  - `shape` 정보가 없는 세션(기존 테스트용 가짜 세션 등)은 예전처럼 256.
  - 4차원이 아니거나 채널이 3이 아니면 `ValueError`.
- `UnetOnnxRunner(..., input_size=None)` 인자를 추가했고 `runner.input_hw`에 결정된 크기를 둔다.
- `preprocess_unet_rgb(rgb, size)`는 `size`로 정수(정사각) 또는 `(h, w)`를 받는다. 줄일 때는 기존과 같이 `resize_area_int`, 키울 때는 `cv2.INTER_LINEAR`.
- 32열 레코드는 그대로다. 입력 크기가 256×256이 아닐 때만 `extra_json`에 `"unet_input_hw": [H, W]`가 하나 붙는다. 256 모델의 `extra_json` 키 구성은 예전과 같다.
- `leaftrace.core` 쪽에서 `unet`이나 `onnxruntime`을 가져오는 일은 없다(`test_pipeline_import_isolation` 통과).

## 3. 실제 onnxruntime으로 확인한 결과

torch가 이 PC에 없어서 진짜 U-Net을 384/512로 다시 내보내지는 못했다. 대신 입력 `[1,3,H,W]` → `Identity` → `logits`만 있는 작은 ONNX 그래프를 protobuf로 직접 만들어 onnxruntime 1.32.0 세션에 올리고, 추론기가 그 세션의 입력 모양을 어떻게 읽는지 확인했다. 입력 이미지는 800×600 합성 잎이다.

스크립트: `D:/LeafTrace_work/phase5/check_ort_input_shapes.py` (SHA-256 `3398ca3c17b5910d4c0dcbf0e292aa99b338971d8baaa6718026e1a35d5b3383`)
결과: `ort_input_shape_check.json`

| 경우 | 모델 선언 입력 | `input_size` 인자 | 추론기가 고른 크기 | 실제로 넣은 텐서 | 상태 | `extra.unet_input_hw` |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_256 | `[1,3,256,256]` | 없음 | 256×256 | `[1,3,256,256]` | ok | 없음 |
| fixed_384 | `[1,3,384,384]` | 없음 | 384×384 | `[1,3,384,384]` | ok | `[384,384]` |
| fixed_512 | `[1,3,512,512]` | 없음 | 512×512 | `[1,3,512,512]` | ok | `[512,512]` |
| dynamic_hw_default | `[1,3,'height','width']` | 없음 | 256×256 | `[1,3,256,256]` | ok | 없음 |
| dynamic_hw_384 | `[1,3,'height','width']` | 384 | 384×384 | `[1,3,384,384]` | ok | `[384,384]` |
| dynamic_hw_512 | `[1,3,'height','width']` | 512 | 512×512 | `[1,3,512,512]` | ok | `[512,512]` |

- 모든 경우 마스크는 작업 크기 600×800으로 되돌아왔고 `validate_record`를 통과했다.
- 고정 256 그래프에 384 텐서를 바로 넣으면 `InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input` — 고치기 전 상황을 그대로 재현한 것이다.
- 기존 실제 모델 `D:/LeafTrace_work/phase4/kaggle_out/phase4/leaftrace_unet.onnx` (SHA-256 `781c82263ffcbb72314a3d74bd9728eb529903e6414dfff5da757c2c339110ac`)도 바뀐 추론기로 한 번 돌렸다. 선언 입력 `[1,3,256,256]`, 고른 크기 256×256, 상태 ok, `extra_json`에 `unet_input_hw` 없음.

## 4. 회귀 테스트 (`tests/test_phase4_unet.py`, 19건 추가)

| 테스트 | 확인 내용 |
| --- | --- |
| `test_export_sizes_parse_and_multiple_of_32` | `None`/빈 문자열 → `(256,)`, `"256,384,512"` 파싱, 중복 제거·순서 유지, `300`·`0`·`-32`·`abc`·`256,,384`·`256,383` 거부, `main(["--export-sizes","256,300"])` → `SystemExit` |
| `test_export_size_artifact_names_keep_v1_for_256` | 256은 v1 이름 그대로, 384/512/동적/`last` 역할 이름, 300 거부 |
| `test_export_onnx_fixed_and_dynamic_axes` | 가짜 torch로 `torch.onnx.export` 인자 확인. 더미 모양 256/384/512, `opset_version=17`, `dynamo=False`, 고정은 `dynamic_axes=None`, 동적은 H/W 축 |
| `test_run_export_default_is_v1_single_256` | 옵션 없이 `run_export` → 만들어진 파일이 v1 묶음(`leaftrace_unet.onnx`, `gate_d_report.json`, `MODEL_MANIFEST.json`, `pip_freeze.txt`)뿐이고 새 매니페스트 키 없음 |
| `test_run_export_multi_size_and_dynamic` | `256,384,512 + 동적` → 내보내기 4회, Gate D 6회(256/384/512 + 동적에서 다시 3회), 크기별 매니페스트·`EXPORT_INDEX.json` |
| `test_resolve_unet_input_hw_fixed_and_dynamic` (7개 매개변수) | `[1,3,256,256]`, `[1,3,384,384]`, `[1,3,512,512]`, `[1,3,'height','width']`(기본/384), `['batch',3,None,None]`+512 |
| `test_resolve_unet_input_hw_rejects_bad_requests` | 32 배수 아님, 고정 크기와 충돌, 3차원, 채널 1 거부. shape 없는 세션은 256 |
| `test_unet_runner_feeds_model_input_size` (4개 매개변수) | 가짜 세션 입력 384/512/동적(기본)/동적+384에서 실제로 넘긴 텐서 모양, 32열 레코드 검증, `unet_input_hw` 유무 |
| `test_unet_runner_v1_session_keeps_256_and_extra_layout` | 기존 가짜 세션(모양 정보 없음)은 256 텐서, `extra_json`에 새 키 없음 |
| `test_preprocess_unet_rgb_accepts_height_width_pair` | `(384,512)` 직사각, 정수 512, 작은 원본 확대, 0 크기 거부 |

## 5. 실행 결과

| 명령 | 결과 |
| --- | --- |
| `uv run ruff check src tools tests` | `All checks passed!`, 종료 코드 0 |
| `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest -k "not test_real_manifest" -q` (PowerShell) | `103 passed, 1 deselected`, 종료 코드 0 (기존 84 + 추가 19) |
| `uv run pytest -q -k test_pipeline_import_isolation` | `1 passed` |
| `uv run pytest tests/test_phase4_unet.py -q` | `50 passed` |

## 6. Kaggle에서 쓰는 법

```bash
python train_unet_kaggle.py --mode export --data-root /kaggle/input/leaftrace \
  --out-dir /kaggle/working/phase4 --export-sizes 256,384,512 --export-dynamic-hw
```

옵션을 빼면 예전과 같은 256 파일 한 벌만 나온다.

## 7. 미확인

1. 진짜 U-Net 체크포인트를 384·512·동적 H/W로 `torch.onnx.export`(TorchScript 경로, `dynamo=False`) 했을 때 오류 없이 나오는지, Gate D(`max_abs_diff ≤ 1e-4`, argmax 일치율 1.0)를 통과하는지는 torch가 없어 돌려 보지 못했다. Kaggle에서 위 명령으로 확인해야 한다.
2. 256으로 학습한 가중치를 384·512 입력에 썼을 때의 정확도(Dice, 비율 MAE)는 재지 않았다. 384·512는 지금은 속도 측정 후보일 뿐이다.
3. 동적 H/W 파일이 브라우저 WebGPU에서 고정 크기 파일보다 느린지는 재지 않았다.
4. 매니페스트·Gate D·속도 JSON에 키가 늘어난 것(`input_size` 등)을 읽는 쪽 코드는 저장소 안에서 `eval_unet_gates.py`의 `selection` 읽기뿐이라 영향이 없다고 봤다. 저장소 밖에서 이 파일을 읽는 도구가 있는지는 확인하지 않았다.

## 8. 되돌리기

`git checkout -- tools/phase4/train_unet_kaggle.py src/leaftrace/unet/ort_runner.py src/leaftrace/unet/__init__.py tests/test_phase4_unet.py`
