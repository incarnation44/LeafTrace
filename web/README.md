# LeafTrace 웹 데모

토마토 잎 사진 한 장에서 잎과 병반으로 보이는 영역을 나누고, 잎 면적 대비 병반 면적 비율(%)을 브라우저 안에서 재는 데모입니다. 측정 기록용이며 병명 진단이나 방제 처방을 하지 않습니다(`NON_DIAGNOSTIC_V1`).

- 사진 고르기·카메라 촬영·끌어다 놓기, 겹쳐 보기/분할 비교/영역만 보기, 결과 PNG·기록 JSON 저장, 최근 계측·테마 전환
- U-Net ONNX를 `onnxruntime-web` wasm(다중 스레드)으로 실행. 사진은 기기 밖으로 나가지 않음
- 처음 한 번 불러온 뒤에는 서비스 워커 캐시로 오프라인에서도 동작
- 측정 계산은 Python 기준 구현과 같은 식(`src/pipeline.js`). 대조 시험은 `tests/test_web_parity.py`

## 폴더

| 경로 | 내용 |
|---|---|
| `public/` | `index.html`, 스타일, `_headers`(COOP/COEP, ADR-009), `config.json`, 서비스 워커 틀 |
| `src/pipeline.js` | 작업 크기 축소(정수 면적), 전처리, softmax, 마스크 복원, 면적·병반 수·구간 계산 |
| `src/postprocess.js` | 후처리 교체 지점(JS 기본, Rust WASM 코어 연결용) |
| `src/engine.js` | 모델 받기·해시 확인·ORT 세션 |
| `src/analyze.js` | 사진 한 장 측정 흐름 |
| `scripts/` | `build.mjs`(배포 폴더), `serve.mjs`(로컬 서버), `e2e.mjs`(헤드리스 점검), `parity_cli.mjs`(Python 대조용) |

## 실행

```
cd web
npm ci
npm run build -- --model <leaftrace_unet.onnx 경로>
npm run serve            # http://127.0.0.1:8788/
```

모델 파일은 저장소에 넣지 않습니다(`*.onnx`, 5 MB 초과 금지). `--model`로 주면 `dist/model/leaftrace_unet.onnx`로 복사하고 `config.json`에 SHA-256을 적어, 받은 파일이 다르면 멈춥니다. 모델을 다른 곳에 두려면 `public/config.json`의 `modelUrl`을 바꿉니다. 주소 쿼리 `?model=./다른경로.onnx`도 되지만 같은 출처 경로만 받습니다.

그 밖의 쿼리: `?threads=4`(스레드 수, 기본 `min(코어 수, 6)`), `?post=wasm`(Rust 후처리), `?nosw`(서비스 워커 끄기).

## 점검

```
npm run lint
npm test                                    # Node 단위 시험
cd .. && uv run pytest tests/test_web_parity.py   # Python 대조
cd web && node scripts/e2e.mjs <사진> --offline   # Playwright 필요, 모델 넣은 dist 필요
```

## Rust WASM 후처리 연결

지금 Rust 코어(`rust/lt_core`)는 규칙 엔진용 `lt_analyze`만 내보내서 U-Net 후처리 자리에 바로 꽂히지 않습니다. 정리 계획은 [`docs/plans/web-rust-contract.md`](../docs/plans/web-rust-contract.md)에 있습니다. 규격을 채우는 모듈이 생기면 `config.json`에 `"postprocess": "wasm"`, `"wasmModuleUrl"`을 두고, 그 모듈이 `createPostprocessBackend()`를 내보내면 됩니다. 불러오기에 실패하면 JS 후처리로 돌아가고 화면 아래에 이유를 보여 줍니다.

## 배포

Cloudflare Workers 정적 자산(ADR-009). `npm run build -- --model ...` 뒤 `npx wrangler deploy`(설정 `wrangler.jsonc`). 파일 하나가 25 MiB를 넘으면 빌드가 멈춥니다.

## 아직 안 된 것

- **QC 9종 미포함**: Python·Rust 코어의 품질 점검 9종(BLUR, OVEREXP, LOW_CHROMA, SPECULAR, MULTI_LEAF, BG_NONUNIFORM, LEAF_TOUCHES_BORDER, GRADE_AMBIG, GATE_ZEROED)을 웹은 하나도 계산하지 않습니다. JSON 기록에는 `qc_flags: null`, `extra.qc_flags_available: false`, `extra.qc_flags_missing`으로 남기고 화면에도 안내합니다. 그래서 웹 수치는 데모용이며 기록 정본으로 쓰지 않습니다.
- **Rust 코어와 규격 불일치**: `src/postprocess.js`는 U-Net 후처리 단계별 규격이고, `rust/lt_core/src/wasm_api.rs`는 규칙 엔진 전체를 도는 `lt_analyze`라 그대로 꽂히지 않습니다. 정리 계획은 [`docs/plans/web-rust-contract.md`](../docs/plans/web-rust-contract.md).
- Python은 ICC 색 변환을 하지 않으므로 웹도 하지 않습니다(`colorSpaceConversion: 'none'`). 브라우저마다 JPEG 복원이 조금 다를 수 있습니다.
- 지문 방지 기능이 켜진 브라우저(Firefox `resistFingerprinting`, Brave 등)는 캔버스 화소에 잡음을 섞어 값이 조금 달라질 수 있습니다.
- Edge, Firefox, Safari, 모바일 실기기는 아직 확인하지 않았습니다.
