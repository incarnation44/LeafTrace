# v1.0-stable 재배포 기록 (2026-12-10)

| 항목 | 값 |
|---|---|
| 소스 | 태그 `v1.0-stable` = `21f3073449c7a7b5fcc7f77597a533e0d6081663` (`git archive`로 별도 폴더에 꺼내 빌드) |
| 빌드 | `node scripts/build.mjs --model <C3> --wasm <lt_core.wasm>` |
| 모델 SHA-256 | `16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149` (C3, ADR-015) |
| Rust 코어 SHA-256 | `ada2db7538f69853ba071bf4f3263a7ce421abadbdfb33446846f2e30ebf2046` |
| 시험 | `npm test` 통과 68, 실패 0, 건너뜀 5 |
| 도구 | wrangler 4.172.1 |
| 배포 시각 | 2026-12-10 17:3x KST |
| 이전 버전 | `f8751773-0ce3-4c41-9a6a-b6a482825441` (2026-12-10 16:19 KST) |
| 새 버전 | `3e31672c-56bf-44c6-8d05-34e9f871d0e6` |
| 주소 | https://leaftrace-web.leaftrace.workers.dev |

## 배포 후 확인

- 정적 파일 37개: 배포본과 로컬 dist의 SHA-256이 모두 같음(`index.html`은 `/`로 307 이동, `/` 내용 해시 일치).
- 응답 헤더 COOP `same-origin`, COEP `require-corp` 확인, 페이지 `crossOriginIsolated = true`.
- 화면에 `NON_DIAGNOSTIC_V1` 문구, 상태 "준비됨 · wasm 6스레드". 콘솔 오류 0건.
- 첫 화면 로드 동안 다른 출처로 나간 요청 0건.

## 되돌리기

`npx wrangler rollback f8751773-0ce3-4c41-9a6a-b6a482825441`

## 미확인

- 실제 사진 계측은 배포본에서 돌려 보지 않음.
