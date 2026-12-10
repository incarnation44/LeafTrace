# ADR-016: v2 교사 백본을 DINOv2 ViT-B/14 (registers)로 정한다

- 날짜: 2026-12-10
- 상태: 확정 (사용자 결정, 2026-12-10)
- 앞선 기록: `docs/plans/v2-pro-architecture.md` §2①·§5, `docs/evidence/v2/2026-12-10_dinov3_license.md`
- 법률 자문이 아니다. 라이선스 원문을 읽고 정리한 기록이다.

## 1. 결정

LeafTrace는 앞으로 공개·상용 배포까지 할 수 있는 기준을 지킨다. 그래서 가짜 라벨을 만드는 교사 모델은 맞춤 라이선스가 아닌 것으로 고른다.

| 역할 | 채택 | 라이선스 |
|---|---|---|
| 교사 백본 | **DINOv2 ViT-B/14 with registers** (`facebook/dinov2-with-registers-base`) | Apache-2.0 |
| 경계 다듬기(후보) | SAM 2.1 (Hiera-B+ 등) | Apache-2.0 |

- 분할 헤드(DPT 또는 UPerNet)는 직접 짠 코드로 붙인다. 헤드 때문에 다른 라이선스가 생기지 않게 한다.
- SAM 2.1은 후보로만 둔다. 스모크 테스트와 육안 검수에서 경계가 실제로 나아질 때만 본 파이프라인에 넣는다.
- 교사 가중치는 웹 배포물에 넣지 않는다. 웹에는 증류한 학생 모델만 들어간다.

## 2. 제외한 것

| 후보 | 제외 이유 |
|---|---|
| DINOv3 | Meta 맞춤 라이선스(DINOv3 License). 상업 이용 금지 조항은 없지만, 재배포 시 계약서 사본 동봉, 증류 학생이 파생물인지 정의 없음, Meta가 계약을 바꿀 수 있음(8조). 공개·상용 기준에 불확실성이 남는다 |
| SegFormer (NVIDIA mit-b*) | NVIDIA Source Code License, 비상업 연구용. v2 설계 때부터 제외 |
| ConvNeXt V2 | 저장소 LICENSE에 MIT와 함께 CC BY-NC 4.0 조항이 있다. Hugging Face 카드는 apache-2.0이라 표기가 서로 다르다. 불확실해서 뺀다 |
| Cell-DINO, X-Ray DINO | 사용자 결정으로 제외. 도메인(세포·X선)도 잎 사진과 다르다 |

v2 설계 §5에서 기본 후보로 적었던 ConvNeXt-B(ImageNet-22k, V1)는 이 결정으로 교사 후보에서 내린다.

## 3. 확인한 원문 (2026-12-10)

| 대상 | 확인 내용 |
|---|---|
| DINOv2 저장소 LICENSE | `facebookresearch/dinov2` main. Apache License 2.0, 11,359 bytes, SHA-256 `600cc67cc4cb2f5ea317dcfc687ad1c74dc4bec8782bbe9db0afd83513b935b7` |
| DINOv2 registers 모델 카드 | `facebook/dinov2-with-registers-base`, license `apache-2.0`, 게이트 없음, 커밋 `a1d738ccfa7ae170945f210395d99dde8adb1805` |
| 가중치 파일 | `model.safetensors` 346,358,296 bytes, SHA-256 `7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362` (Hub 메타데이터 값. 내려받아 다시 계산하는 것은 스모크 테스트 때 한다) |
| 구조 | hidden 768, 12층, 12헤드, 패치 14, register 토큰 4개, 기본 입력 518 |
| SAM 2 저장소 LICENSE | `facebookresearch/sam2` main. Apache License 2.0, SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| SAM 2.1 모델 카드 | `facebook/sam2.1-hiera-base-plus`, license `apache-2.0`, 게이트 없음, 커밋 `b7320756a13354e7530a63935656d35b2f91a290` |
| DINOv3 | `docs/evidence/v2/2026-12-10_dinov3_license.md` (원문 SHA-256 `25d122eb…`) |

## 4. 지킬 것

- Apache-2.0 고지: 학생 모델을 배포할 때 웹 정보 창이나 문서에 DINOv2(교사), SAM 2.1(쓴 경우)의 저작권 고지와 라이선스 사본 위치를 적는다.
- 본 학습 직전에 위 커밋과 가중치 해시를 다시 확인한다. 다르면 멈추고 다시 기록한다.
- 패치 14라서 518 입력에서도 토큰 격자가 37×37이다. 작은 점(64 px 미만)이 묻힐 수 있다. 헤드에서 고해상도 특징(얕은 층 또는 입력 이미지)을 함께 써야 하는지 스모크 테스트로 본다. 결과가 나쁘면 이 ADR 뒤에 수치와 함께 적는다.

## 5. 되돌리기

교사는 서버(Modal)에서만 쓴다. 웹 배포물과 32열 기록 계약에는 영향이 없다. 결정을 바꾸면 이 ADR의 상태를 "대체됨"으로 바꾸고 새 ADR을 쓴다.
