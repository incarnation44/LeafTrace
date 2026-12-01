# ADR-001: Phase 1 데이터 무결성 점검 · CCMT 정제 · 누수 차단 분할(`split_v1`)

- 상태: 확정 (Phase 1 자동 점검·분할 실행 및 검증 통과)
- 관련 파일: `tools/data/inventory.py`, `tools/data/leaf_id.py`, `tools/data/clean_ccmt.py`, `tools/data/split_v1.py`, `data/DATASET_MANIFEST.json`, `tests/test_phase1_data.py`

## 1. 결정 요약

1. **원본 무결성 점검**: 헤더만 여는 방식 대신 `PIL.Image.open` + `im.load()` 전체 픽셀 디코딩과 SHA-256 해시를 결합해 손상·완전 중복 파일을 전수 검사한다.
2. **야외 CCMT 정제본 분리**: 원본 폴더를 덮어쓰지 않고 손상·중복 이미지를 제외한 정제본(`data/processed/ds05_ccmt_clean`)을 별도로 생성한다.
3. **Target Spot 파일명 보정 및 원자적 잎 단위 분할**: `Tomato___Target_Spot`의 파일명 접두어(`com.g_tgs_fl` → `com.g_fl`)를 보정하고, Union-Find로 동일 `leaf_id` 및 동일 SHA-256을 하나의 원자적 그룹으로 결속한 뒤 `seed=20261127`로 `train / val / test`를 분할한다.
4. **D4 8변환 DCT pHash 근접 중복 차단**: `leaf_id`가 없는 미확인 이미지는 무조건 `train`으로 보내고, `val`/`test` 이미지의 D4 8방향 변환(0°/90°/180°/270° × 원본/좌우반전) 64-bit DCT pHash와 비교해 해밍 거리 `<= 6`인 근접 중복을 `train`에서 제외한다(오탐 비율 20% 초과 시 자동 폴백 가드 포함).
5. **건강 잎 시험 표본 하한**: `Tomato___healthy`의 `test` 분할을 최소 독립 잎 75개로 고정한다.

## 2. 채택 방식 vs 비교 · 실패(FAIL)/기각 대안

| 검토 항목 | 채택한 방식 | 비교·기각 또는 실패(FAIL)한 대안 | 선택·기각 근거 (실측 및 수학적 이유) |
| --- | --- | --- | --- |
| 이미지 손상 판별 | `Image.open()` + `im.load()` 전체 디코딩 | 파일 확장자 확인 또는 `Image.open()` 헤더만 확인 | JPEG 파일 헤더가 정상이어도 뒷부분 바이트가 잘리거나 손상된 파일은 `im.load()` 단계에서 예외가 발생한다. 실제로 CCMT 원시 5,805장 중 손상 **25장**을 이 방식으로 검출해 제외했다. |
| 데이터 분할 단위 | `leaf_id` + SHA-256 Union-Find 원자적 그룹 분할 | 단순 무작위 `train_test_split` (장수 기준) | PlantVillage는 같은 잎을 각도·방향을 바꿔 여러 장 촬영한 데이터다. 장수 기준으로 랜덤 분할하면 동일 잎이 `train`과 `test`에 동시에 들어가 성능이 과대평가(누수)된다. |
| Target Spot 매칭 | `com.g_tgs_fl` → `com.g_fl` 정규화 후 `leaf-map.json` 조회 | 원본 파일명 그대로 `leaf-map.json` 조회 | 원본 파일명과 매핑 테이블의 접두어 불일치로 1,404장이 전부 미확인(`None`)으로 떨어져 `val`/`test` 배치가 불가능했다. 접두어 보정으로 **1,404장(독립 잎 351개)**을 복원했다. |
| 중복·유사 이미지 차단 | SHA-256 완전 중복 제거 + D4 8변환 DCT pHash (`dist <= 6`) | SHA-256 완전 일치만 제거 | 회전·반전·재인코딩된 유사 이미지는 SHA-256이 달라 걸러지지 않는다. D4 8변환 pHash를 적용해 미확인 `train` 2,353장 중 `val`/`test`와 겹치는 근접 중복 **5장**을 추가 검출·제외했다(`Septoria_leaf_spot`). |
| 미확인 사진 처리 | `leaf_id is None` 그룹은 `train` 전용 고정 | 미확인 사진도 비율대로 `val`/`test` 배정 | 같은 잎인지 확인할 수 없는 사진이 평가 세트에 들어가면 `test` 독립성 증명이 깨진다. 따라서 미확인 그룹은 `train`에만 배치하고 `val`/`test` 미확인 0건을 단언문으로 강제했다. |
| 건강 `test` 표본 수 | 독립 잎 **75개** 보장 | 일반 비율(약 50개 미만) 또는 73개 미만 축소 | 과검 0건이더라도 표본 수가 73개 미만이면 Wilson 95% 신뢰구간 상한이 5%를 넘어 통계적 합격 판정이 불가능하다. 75개로 고정해 기준을 충족했다. |

## 3. 실측 검증 결과

- **원본 점검 (`inventory.py`)**
  - `DS-01` color: 18,160장 (손상 0, 완전 중복 14)
  - `DS-01` segmented: 18,160장 (손상 0, 완전 중복 14)
  - `DS-05` CCMT raw: 5,805장 (손상 25, 완전 중복 454) → 정제 후 `ds05_ccmt_clean` **5,326장** (손상 0, 중복 0)
  - `DS-19` paper bg: 106장 (손상 0, 중복 0)
- **분할 및 누수 차단 (`split_v1.py`, `data/DATASET_MANIFEST.json`)**
  - ODD 6군 `color`↔`segmented` 매칭: 9,802장 중 누락 짝 **0건**, 원자적 **4,202그룹** 생성
  - `train` / `val` / `test` 간 `leaf_id` · `sha256` · `group_id` 교집합 **0건** 확인
  - `val` · `test` 내 미확인(`leaf_id=None`) **0건**, `Tomato___healthy` `test` 독립 잎 **75개** 확인
  - 자동 검증: `ruff check` 0에러, `pytest` 4/4 통과 (`tests/test_phase1_data.py`)
