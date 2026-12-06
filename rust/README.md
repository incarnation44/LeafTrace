# Rust 코어 (Phase 5)

Python 정본 코어(`src/leaftrace/core`) 7단계를 그대로 옮긴 Rust 구현이다. 같은 소스를 네이티브와 `wasm32-unknown-unknown`으로 빌드하고, 두 빌드 모두 Python 결과와 단계별로 똑같아야 한다.

| 폴더 | 내용 |
| --- | --- |
| `lt_core/` | 코어 라이브러리. 외부 크레이트 0개. `profiles/*.json`을 빌드할 때 그대로 넣는다 |
| `lt_check/` | 대조·벤치 도구 (`golden_check`, `prim_check`, `bench_core`, Node용 `js/*.mjs`) |

## 단계와 Python 대응

| 단계 | Rust | Python |
| --- | --- | --- |
| 1 정수 면적 축소 | `int_area.rs` | `core/int_area.py` |
| 2 결정적 Lab | `det_lab.rs` | `core/det_lab.py` |
| 3 잎 분할 | `leaf_seg.rs` | `core/leaf_seg.py` |
| 4 병반 3단 마스크 | `lesion_rule.rs` | `core/lesion_rule.py` |
| 5 면적비·병반 수·등급 | `quantify.rs` | `core/quantify.py` |
| 6 QC 9종 | `qc.rs` | `core/qc.py` |
| 7 32열 레코드 | `record.rs`, `lib.rs::build_record` | `core/types.py::to_record_dict` |

numpy·OpenCV·CPython 동작을 옮긴 부분은 `npy.rs`(쌍별 합, 백분위, 반올림, `repr`), `cvlite.rs`(타원 커널, 침식·팽창, 연결 성분, 구멍 메우기, Otsu, 회색 변환, 라플라시안), `detmath.rs`(플랫폼 무관 `atan2`)에 모았다.

## 빌드와 검증

```bash
cd rust
cargo build --release                                   # 네이티브 + 대조 도구
cargo build --release -p lt_core --lib --target wasm32-unknown-unknown
cd ..
uv run python -m tools.phase5.run_port_checks --work <저장소 밖 폴더>
```

`run_port_checks`는 Python 덤프 3종(DS-11 55건, 추가 221건, 부품 값)을 만들고, 네이티브와 WASM(Node)으로 대조한 뒤 `<폴더>/port_check_summary.json`을 남긴다. 하나라도 다르면 종료 코드가 1이다.

## WASM 호출 방식

`wasm-bindgen` 없이 C ABI로 내보낸다. 호스트는 `env.lt_now_ms`(예: `performance.now`)를 넘겨야 한다.

1. `lt_alloc(n)`으로 메모리를 받아 RGB(행 우선, 픽셀당 3바이트)와 메타 JSON을 복사한다.
2. `lt_analyze(rgb_ptr, rgb_len, w, h, meta_ptr, meta_len)` → 0이면 성공 (0이 아니면 슬롯 10에 오류 텍스트 기록).
3. `lt_slot_ptr(0)` / `lt_slot_len(0)`에서 32열 레코드 JSON을 읽는다 (`engine` 기본값 `wasm_rule`).
4. `lt_free(ptr, n)`로 1번 버퍼를 돌려준다.

메타 JSON 키: `file_path`, `file_sha256`, `sample_id`, `leaf_id`, `condition`, `run_id`, `result_id`, `ts_utc`, `image_w`, `image_h`, `decode_ms`, `leaf_method`, `engine`, `profile_variant`(`tomato_v1` | `maha`). `dump_stages: true`면 슬롯 1~9에 단계별 결과가 같이 남는다 (`wasm_api.rs` 주석 참고).
