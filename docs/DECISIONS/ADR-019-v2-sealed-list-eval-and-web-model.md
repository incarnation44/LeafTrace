# ADR-019: 봉인 대기 목록 1회 비교 평가와 웹 모델 전환(9f83663a)

- 날짜: 2026-12-11
- 상태: 확정 (사용자 승인). 프로덕션 배포는 별도 승인
- 앞선 기록: ADR-015(웹 모델 C3), ADR-017, ADR-018(최종 학생 후보)
- 근거 폴더: `docs/evidence/v2/2026-12-11_sealed_list_eval/`

## 1. 평가 범위를 바꾼 이유

- 사용자가 확인한 결과, E-20용으로 손으로 그려 봉인한 병반 정답 마스크는 어디에도 없다. 학원 PC에는 `LeafTrace_sealed` 폴더가 없고, `phase1/test_manifest_pending_seal`의 목록 파일만 있다.
- 그래서 병반 Dice 봉인 평가는 하지 않는다. 병반 Dice와 작은 병반 개선 근거는 5겹 교차검증(ADR-017: 0.670 대 C3 0.631)으로 둔다.
- 대신 목록으로 잴 수 있는 항목만 학생 `9f83663a`과 C3 `16c7e39e`에 단 1회 같은 코드로 돌렸다. 지표와 "심각한 퇴보" 기준은 실행 전에 스크립트 머리말에 고정했다(스크립트 SHA-256 `69d8f3bf…`, 실행 2026-12-11 04:58~05:08 UTC).

## 2. 결과

| 항목 | 기준(KPI) | 학생 `9f83663a` | C3 `16c7e39e` |
|---|---|---|---|
| 건강 잎 75장 과검(비율 > 1 %) | ≤ 5 % | 0/75 (95% CI 0~4.9 %) | 0/75 (같음) |
| 잎 Dice, 건강 75 + ds02 30 (PlantVillage segmented 기준) | ≥ 0.90 | 0.978 (최소 0.850) | 0.978 (최소 0.856) |
| 교란 300장 × 15종, 비율 변화 중앙값 | ≤ 2.0 pp | 0.23 pp | 0.39 pp |
| 교란 비율 변화 P95 | ≤ 5.0 pp | 1.96 pp | 2.96 pp |
| status 실패(ok 아님) 합계 | — | 0 | 0 |
| 밭 사진 CCMT 15장 status | — | 15장 모두 ok | 15장 모두 ok |
| CCMT 건강 5장 중 비율 > 1 % | 참고 | 0 | 2 |

- 교란 종류별로 보면 학생이 15종 모두에서 C3보다 비율 변화가 작다. 가장 큰 차이는 blur_1.5(0.72 대 1.85 pp)와 노출 ±0.7 EV(0.11~0.13 대 0.27~0.32 pp)다.
- 미리 정한 심각한 퇴보 4가지(건강 과검, 잎 Dice, 교란, status 실패)는 모두 해당 없음이다.
- 사진별 결과는 시험 사진 목록이 드러나므로 저장소에 넣지 않았다. 작업 폴더 파일의 SHA-256(`6eef630f…`)만 요약에 적었다.

## 3. 결정

- 웹 배포 모델을 학생 `9f83663a10dc669bb33d825054b97c00b8692f7b32a3cb71f505191b62165262`로 바꾼다. 구조, 입력 256×256, 후처리, 기록 형식은 C3와 같다.
- `web/public/config.json`의 `modelSha256`과 `web/test/model_pin.test.mjs`, `web/README.md`의 현재 모델 해시를 바꾼다. 모델 파일은 지금처럼 저장소에 넣지 않고, 빌드할 때 `--model`로 넣는다.
- Smart Triage 임계값은 그대로 둔다(ADR-018: 자동 확정 33.7 % → 50.5 %).

## 4. 한계

- 병반 정답이 있는 봉인 평가가 아니다. 병반 Dice·MAE의 독립 검증은 아직 없다.
- MAE 목표 3.0 pp는 달성하지 못했다(교차검증 4.13, C3 4.00과 통계적 차이 없음).
- 3종 정합성은 실사진 95장 중 경계 1화소가 다르다(ADR-018).

## 5. 되돌리기

`web/public/config.json`의 `modelSha256`을 C3 `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149`로 되돌리고, `model_pin.test.mjs`와 README 해시도 함께 되돌린 뒤 C3 ONNX로 다시 빌드한다. 배포 후라면 `npx wrangler rollback <이전 버전 ID>`.

## 6. 전환 뒤 로컬 웹 점검 (2026-12-11, 학원 PC Edge)

- 빌드: `node scripts/build.mjs --model <9f83663a ONNX> --wasm <lt_core.wasm ada2db75>`. 해시 고정 덕분에 `--allow-other-model` 없이 통과했다. 정적 파일 해시는 `dist_sha256.txt`.
- `npm test` 73 통과·실패 0, `npm run lint` 오류 0.
- e2e(`web_e2e_student_after_switch.json`): 후처리 rust_wasm, 추론+후처리 P95 온라인 72.6 ms·오프라인 65 ms(기준 150), 12MP Long Task 최대 85/89/96 ms(기준 100), 여러 장 3/3, 콘솔 오류 0, 오프라인 동작, 예시 사진 비율 3.4 %.

## 7. 프로덕션 배포 (2026-12-11 14:1x KST, 사용자 승인)

- `npx wrangler deploy --assets <위 dist>` (wrangler 4.173.1). 새 버전 `bd81c711-1d8a-4eac-b89e-23369b47156b`, 이전 버전 `3e31672c-56bf-44c6-8d05-34e9f871d0e6`.
- 라이브 확인(`live_check_bd81c711.json`): 정적 파일 39개 중 37개가 로컬 dist와 SHA-256 같음. 나머지 2개 중 `_headers`는 설정 파일이라 원래 내려주지 않는다(404). 모델 파일은 첫 확인 때 한 번 500이 나왔지만, 다시 받은 GET 3회와 curl 2회는 모두 200이었고 SHA-256 `9f83663a…`이 일치했다.
- `config.json`의 `modelSha256` `9f83663a…`, `coreWasmSha256` `ada2db75…`. COOP `same-origin`, COEP `require-corp`, `crossOriginIsolated = true`.
- Edge에서 첫 화면: "준비됨 · wasm 6스레드", `NON_DIAGNOSTIC_V1` 문구, 콘솔 오류 0건, 다른 출처 요청 0건.
- 되돌리기: `npx wrangler rollback 3e31672c-56bf-44c6-8d05-34e9f871d0e6`.
- 미확인: 배포본에서 실제 사진 계측은 돌려 보지 않았다. 첫 500의 원인은 모른다.
