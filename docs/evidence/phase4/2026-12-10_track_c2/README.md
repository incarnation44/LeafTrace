# 2026-12-10 트랙 C·C-2 근거

ADR-014의 근거 폴더다. 모델 파일(ONNX, pt)과 학습 꾸러미는 git 밖에 두고, 해시만 `SHA256SUMS_models_not_in_git.txt`에 남긴다.

| 폴더/파일 | 내용 |
| --- | --- |
| `cv/cv_split.csv` | 실사진 95장의 5겹 분할 (SHA-256 `171a71df0f9f9993952790182c4b4e5da58507fb452950a5fb9e71bb11e7c22b`) |
| `cv/cv_summary.json` | 겹별 꾸러미 15개의 manifest·zip 해시, 누수 검사 결과 |
| `cv/oof_*.json` | 후보별 OOF 평가. 겹별 ONNX 해시와 사진별 수치가 들어 있다 |
| `cv/diag_report.json`, `cv/c2_summary.json` | 오차 분해(병반 마스크와 잎 분모), 부트스트랩, 중첩 임계 보정 |
| `cv/modal_records_*.jsonl` | Modal 실행 기록(입력 해시, 인자, wall 시간) |
| `local/gate_c_c3_full_s28_last.*` | DS-17 val 1회 평가 |
| `local/full_summary.json` | 전체 재학습 꾸러미 |
| `scripts/` | 분할·학습·평가 스크립트 사본 (실행 경로는 작업 폴더 기준) |

Modal 실청구(2026-12-10, `modal billing report --for today`)는 아래와 같다. 합계 $4.80이다.

| 단계 | 청구액 |
| --- | --- |
| 트랙 C (1단계 5회 + 2단계 25회) | $1.44 |
| C-2 (20회) | $3.12 |
| C3 전체 재학습 (2회) | $0.25 |

Volume은 매 단계 뒤에 지웠다. 봉인 테스트셋(`LeafTrace_sealed`, E-20)에는 접근하지 않았다.
