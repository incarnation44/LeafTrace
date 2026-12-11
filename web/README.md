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
| `src/decode_worker.js`, `src/decode_client.js` | 사진 디코드·작업 크기 축소를 모듈 Worker에서 처리(못 쓰면 메인 스레드) |
| `scripts/` | `build.mjs`(배포 폴더), `serve.mjs`(로컬 서버), `e2e.mjs`(헤드리스 점검), `parity_cli.mjs`(Python 대조용) |

## 실행

```
cd web
npm ci
npm run build -- --model <leaftrace_unet.onnx 경로>
npm run serve            # http://127.0.0.1:8788/
```

현재 배포 모델은 v2 학생 `9f83663a10dc669bb33d825054b97c00b8692f7b32a3cb71f505191b62165262`입니다(ADR-019, 이전 C3 `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149`는 ADR-015). `public/config.json`에 이 해시를 고정해 두었고, `--model`로 다른 파일을 주면 빌드가 멈춥니다. 실험용 모델은 `--allow-other-model`을 붙입니다.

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

U-Net 후처리는 Rust 코어 `lt_unet_post`(softmax·확대·마스크·정량·QC 9종·32열 기록)를 씁니다. `node scripts/build.mjs --wasm <lt_core.wasm>`로 빌드하면 `dist/wasm/lt_core.wasm`과 해시가 `config.json`에 들어가고 `"postprocess": "wasm"`으로 켜집니다(`lt_core.wasm`은 `cd rust && cargo build --release --locked -p lt_core --lib --target wasm32-unknown-unknown`). `--wasm` 없이 빌드하거나 불러오기에 실패하면 JS 후처리로 돌아가고, QC는 "점검 꺼짐"으로 표시하며 기록의 `extra_json`에 `qc_flags_available: false`를 남깁니다. 규격은 [`docs/plans/web-rust-contract.md`](../docs/plans/web-rust-contract.md).

## 배포

Cloudflare Workers 정적 자산(ADR-009). `npm run build -- --model ...` 뒤 `npx wrangler deploy`(설정 `wrangler.jsonc`). 파일 하나가 25 MiB를 넘으면 빌드가 멈춥니다.

## 아직 안 된 것

- **QC 9종은 Rust 코어가 있을 때만**: JS 후처리 경로(Rust 코어 없음)는 품질 점검 9종을 계산하지 않습니다. 이때 32열 기록의 `qc_flags`는 빈칸이고 `extra_json.qc_flags_available`이 `false`이며, 화면에 "점검 꺼짐"으로 보입니다. 이 기록은 정본으로 쓰지 않습니다.
- **내보내기**: 결과마다 32열 CSV(UTF-8, BOM 없음, 수식 시작 문자 앞 작은따옴표)·JSONL·PNG. CSV는 Python `leaftrace.record.csv_io.read_csv` + `validate_record`로 읽히는지 `tests/test_web_parity.py`가 확인합니다.
- **여러 장 계측**: 사진을 여러 장 고르거나 끌어다 놓으면(최대 50장) 한 장씩 차례로 계측해 표로 보여 줍니다. 정렬·필터(확인 필요, 기록 제외 권장, 잎 없음)와 전체 32열 CSV를 지원하고, 행을 누르면 그 사진을 다시 계측해 위 화면에 띄웁니다. 표에는 수치와 파일 핸들만 남기고 사진 픽셀은 저장하지 않습니다(`src/batch.js`).
- **기준 확률별 면적비**: 저장된 병반 확률로 기준 5~95%의 면적비를 그립니다. 보기용입니다. 기록값(큰 숫자·32열 `ratio_pct`)은 픽셀마다 배경·잎·병반 중 확률이 가장 큰 쪽(argmax)으로 나눈 값이라 50% 선 값과 조금 다를 수 있고, 그래프에는 가로 점선으로 따로 표시합니다(`src/sensitivity.js`).
- **안전 게이트 확장점**: `src/gate.js`의 `gateAdapter` 규격으로 비잎 사진 차단·불확실성 구간을 나중에 꽂습니다. 기본은 아무것도 막지 않습니다.
- **화면 규격**: 3단 워크스테이션(입력 → 분석 뷰 → 결과), 토큰은 `public/tokens.css`, 규격은 [`docs/plans/web-ui-spec.md`](../docs/plans/web-ui-spec.md). 합성 샘플(`src/sample.js`)로 사진 없이 흐름을 볼 수 있고, 모델을 못 받으면 Rust 규칙 엔진(`src/rule_engine.js`, engine `wasm_rule`)으로 계측할 수 있습니다. 결과의 `인쇄 리포트`는 결과 1건만 A4 한 쪽으로 인쇄하고, 여러 장 요약은 여러 장 표의 `요약 인쇄`에서 둘째 쪽부터 붙습니다(`src/report.js`).
- **큰 사진 디코드는 Worker에서**: 디코드·RGBA→RGB·작업 크기 축소(`resizeAreaInt` 그대로)를 `src/decode_worker.js`에서 하고, 작업 크기 RGB만 Transferable로 넘겨 받습니다. `analyzeRgb`는 `workW`가 있으면 다시 줄이지 않고, 32열 `image_w`·`image_h`는 원본 크기를 그대로 씁니다. Worker를 만들 수 없거나 Worker가 죽으면 그 뒤로는 메인 스레드에서 같은 함수로 디코드합니다. 추론과 후처리 사이, 계측과 화면 그리기 사이에 한 번씩 이벤트 루프에 양보합니다. `e2e.mjs --freeze <큰 사진>`이 Long Task와 `decode_mode`를 기록합니다.
- **Playwright**: 저장소 의존성에 넣지 않습니다. 저장소 밖에 설치하고 `NODE_PATH=<그 폴더>/node_modules`로 알려 주며, 설치된 브라우저를 쓰려면 `PW_CHANNEL=msedge`(또는 `chrome`)를 줍니다.
- Python은 ICC 색 변환을 하지 않으므로 웹도 하지 않습니다(`colorSpaceConversion: 'none'`). 브라우저마다 JPEG 복원이 조금 다를 수 있습니다.
- 지문 방지 기능이 켜진 브라우저(Firefox `resistFingerprinting`, Brave 등)는 캔버스 화소에 잡음을 섞어 값이 조금 달라질 수 있습니다.
- Edge, Firefox, Safari, 모바일 실기기는 아직 확인하지 않았습니다.
