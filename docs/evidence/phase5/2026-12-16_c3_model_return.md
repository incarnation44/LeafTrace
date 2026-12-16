# 2026-12-16 C3 웹 모델 복귀 기록

- 배포 모델: C3 U-Net ONNX `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149`
- 구조/입력: U-Net + MobileNetV3-Small, 256×256, 3클래스
- 배포 기준 WASM 코어: `ada2db7538f69853ba071bf4f3263a7ce421abadbdfb33446846f2e30ebf2046`
- 배포 기록 서비스 워커 버전: `dd3ebe0830ed8571` (2026-12-16 배포 기록 기준이며, 빌드 출력 내용으로 계산되는 값이라 현재 로컬 `web/dist/sw.js` 버전과 다를 수 있음)
- Cloudflare 배포 버전: `7de2e8d9-e53d-42a8-aacf-ab4655362b74` (2026-12-16 배포 기록 기준)
- 모델 근거: ADR-014, ADR-015
- 5겹 교차검증(95장): 병반 Dice 0.631, MAE 4.00pp, OOF devval 건강 48장 과검 최대 1/48 (2.1%)
- PlantVillage segmented 건강 잎 과검: 0/75 (0%)
- DS-17 val: 병반 Dice 0.626, MAE 3.50pp
- 3종 엔진 정합 근거: `docs/evidence/phase5/2026-12-16_c3_parity.json` (Python↔Rust 마스크·32열 차이 0, JS 폴백 마스크 일치·QC 미계산)
- 검증: web lint 0건, npm test 82 통과·1 건너뜀, e2e 온라인/오프라인/3장 배치 완료
- 이전 모델 기록 백업: `<WORK_DIR>/backups/v2_before_v1_2026-12-16/`
