# LeafTrace Pro (v2) 설계 · 자원 진단 · Phase 1 계획

- 상태: 제안. GPU 학습은 승인 후에 돌린다.
- 기준선: `v1.0-stable` (`21f3073`, 웹 모델 C3 `16c7e39e`).
- 지켜야 할 것:
  - 봉인 데이터(`LeafTrace_sealed`, E-20)는 쓰지 않는다.
  - DS-17 val은 승인을 받은 뒤 한 번만 쓴다.
  - 32열 기록 계약, 비진단 고지, CSP `'self'`, 외부 CDN 금지, 오프라인 서비스 워커는 v1 그대로 둔다.

## 1. 가용 자원 진단 (2026-12-10 실측)

| 자원 | 확인 결과 | 확인 방법 |
|---|---|---|
| PlantVillage 토마토 | `D:\LeafTrace\data\raw\ds01_plantvillage\color` 10개 클래스, **18,160장**, 321 MB. `segmented` 폴더도 있음 | 폴더별 파일 수 |
| 그중 split이 있는 6개 클래스 | train 6,074 / val 1,488 / **test 2,235** (`data/DATASET_MANIFEST.json` `splits_by_class`) | manifest 집계값만 읽음 |
| split이 없는 4개 클래스 | Leaf Mold 952, 점박이응애 1,676, 황화잎말림 5,357, 모자이크 373 = 8,358 | 폴더별 파일 수 |
| 손으로 칠한 실사진 라벨 | 학습용 95장(C3 학습 패키지 `trackC/packages_full/s1_full.zip`, train 1,456 = 실사진 95 + 합성 건강 1,361, devval 244). 원본 작업 폴더는 `phase1/gimp_labeling`(01, 02, 05, 06)과 `labels20_target` | 패키지 요약 JSON |
| 쓰지 않는 라벨 | `phase1/gimp_labeling/03_ds17_val_20`, `04_ds17_relabel_10_48h`는 폴더 이름만 확인하고 열지 않음 | - |
| 기타 원천 | `data/raw/ccmt_raw`(5개 클래스), `data/raw/ds19_paper_bg`, `data/processed/ds05_ccmt_clean` | 폴더 이름 |
| Modal | 이번 달(12월) 사용 **$5.60**, 전액 크레딧 처리, 청구 $0.00. Starter 월 $30 크레딧이므로 12월 남은 크레딧은 약 **$24.40**. Volume 0개 | `modal billing summary`, `modal volume list` |
| Modal 단가 | L40S $1.99/h, A100 40GB $2.19/h, A100 80GB $2.69/h, H100 $4.29/h, A10G $0.99/h, L4 $0.74/h (+CPU $0.0473/core·h, 메모리 $0.008/GiB·h) | `modal billing rates` |
| 브라우저 WebGPU | 이 PC의 Edge 158: `navigator.gpu` 있음. 어댑터는 Intel `gen-12lp`이고 폴백 어댑터가 아님. `shader-f16`, `subgroups`, `timestamp-query` 지원. maxBufferSize 2 GiB. localhost(보안 컨텍스트)에서 확인 | Playwright 헤드리스 Edge |
| ORT WebGPU 번들 | `web/node_modules/onnxruntime-web/dist`에 `ort.webgpu.min.mjs`와 `ort-wasm-simd-threaded.jsep.wasm`이 있음. 지금 앱은 `executionProviders: ['wasm']`만 씀 | 파일 목록, `web/src/engine.js:66` |

미확인으로 남은 것:
- 휴대폰과 다른 PC의 WebGPU 지원.
- 이 PC에서 WebGPU로 실제 추론했을 때의 속도. 어댑터만 확인했다.
- 12월 이후 Modal 크레딧 갱신일.
- PlantVillage 원본 데이터 라이선스 원문.

### 누수 위험 (가장 중요)

PlantVillage 6개 클래스의 **test 2,235장**은 v1 평가셋(ds02_test_30, healthy_test_75, perturb_test_300 등)의 출처다. 18,000장 전체에 가짜 라벨을 만들어 학습하면 테스트 사진을 학습에 넣게 된다. 그래서 다음을 지킨다.

- 가짜 라벨 후보는 **6개 클래스 train 6,074장 + split 없는 4개 클래스 8,358장 = 14,432장**으로 한정한다.
- val 1,488장은 교사 모델 품질 확인에만 쓰고 학습에는 넣지 않는다.
- 제외 목록은 `DATASET_MANIFEST.json`의 그룹 단위(같은 잎이면 같은 그룹)로 만든다. 학습 패키지에 `train ∩ (val ∪ test) = ∅` 검사를 assert로 넣고, 결과 해시를 근거 폴더에 남긴다.

## 2. v2 4대 업그레이드 설계

### ① 비전 코어: 작은 점·경계 뭉개짐 해결

v1의 한계는 세 가지다.
- 256 px 입력이라 작은 점이 1~2 px로 줄어든다.
- 사전학습이 약한 MobileNetV3-Small U-Net을 쓴다.
- 실사진 라벨이 95장뿐이다.

v2는 **큰 교사 모델(서버) → 작은 학생 모델(브라우저)** 두 단계로 간다.

| 역할 | 후보 | 라이선스(웹 확인) | 쓰는 곳 |
|---|---|---|---|
| 교사 백본 | DINOv3 ViT-S/B + 분할 헤드(UPerNet 또는 DPT) | Meta 자체 DINOv3 License. 상업 이용은 허용으로 보이지만 맞춤 라이선스라 원문 검토가 필요하다 | Modal에서만 |
| 교사 백본(대안) | ConvNeXt-B/L (ImageNet-22k) + UPerNet | MIT 계열(원문 확인 필요) | Modal에서만 |
| 경계 다듬기 | SAM 2.1 (Hiera-B+/L). 교사의 병반 후보를 상자·점 프롬프트로 넣어 경계를 다시 자른다 | Apache 2.0(Meta 공식) | Modal에서만 |
| 제외 | SegFormer(NVIDIA mit-b*) 공개 가중치 | NVIDIA Source Code License. 비상업 연구용으로 보고됨 | **상용 제품에는 쓰지 않음** |
| 학생(배포) | 384~512 px 경량 분할(MobileNetV4 / EfficientViT / ConvNeXt-Atto 계열 + U-Net/FPN 디코더), fp16 ONNX 15~25 MB 목표 | 각 백본 원문 확인 | 브라우저 |

브라우저 추론은 다음 구조로 한다.
- `navigator.gpu`가 있고 어댑터가 잡히면 `ort.webgpu` 번들로 `['webgpu', 'wasm']` 세션을 만든다.
- 세션 생성이나 첫 추론에 실패하면 자동으로 `['wasm']`으로 다시 만든다. 화면 배지에 실제 백엔드를 표시한다.
- 같은 사진에서 WebGPU와 WASM 결과가 맞는지 확인하는 패리티 검사를 넣는다. 병반 비율 차이 ≤ 0.1 pp, 마스크 IoU ≥ 0.99.
- 후처리와 QC 9종은 v1과 같은 Rust/WASM(`lt_unet_post`)을 쓴다. 32열 정본도 같다.
- 모델 해시 고정(`config.json` `modelSha256`), 다른 모델로 빌드할 때 멈추는 장치, 서비스 워커 캐시 버전도 v1 방식을 그대로 쓴다.

가짜 라벨(pseudo-label)과 지식 증류 파이프라인은 Modal L40S에서 다섯 단계로 돈다.
1. **교사 학습**: 실사진 95장을 5겹 교차검증으로 학습한다(v1과 같은 그룹 분할, 사전 지정 시드). 512 px, 백본은 앞단을 얼리거나 LoRA를 쓴다.
2. **교사 평가**: 95장 OOF와 PlantVillage val 일부를 쓴다. 통과 기준은 OOF Dice와 MAE가 C3보다 좋을 것.
3. **가짜 라벨 생성**: 14,432장에 교사 5겹 앙상블과 TTA(뒤집기 4종)를 돌린다. 이어서 SAM 2.1로 경계를 다듬는다. 장마다 불확실도(앙상블 분산, SAM과 교사의 IoU)를 함께 저장한다.
4. **선별**: 불확실도 상위 20~30%는 버리거나 사람 검토 대기로 보낸다.
5. **학생 증류**: 실사진 95장(가중치 큼)과 가짜 라벨 약 1만 장, 소프트 라벨(KL)과 하드 라벨을 섞어 384/512 px로 2시드를 학습한다.

예상 비용과 시간은 추정치이고 아직 실측하지 않았다. 단가는 위 표의 L40S $1.99/h를 쓴다.

| 단계 | GPU 시간(추정) | 비용(추정) |
|---|---|---|
| 0. 스파이크: 교사 1겹 짧게 + 처리량 실측 | 0.5 h | $1.0~1.5 |
| 1. 교사 5겹 학습 (512 px, 95장) | 2~3 h | $4~6 |
| 2. 가짜 라벨 14,432장 × TTA4 + SAM 2.1 | 1~1.5 h | $2~3 |
| 3. 학생 증류 384 px 2시드 | 2~3 h | $4~6 |
| 4. ONNX 내보내기·fp16·검증 | 0.3 h | $0.5 |
| **합계** | **약 6~8 h** | **약 $12~17** |

- 12월 남은 크레딧(약 $24.40) 안에 들어간다.
- 단계마다 실측 처리량으로 남은 비용을 다시 계산한다. 남은 크레딧의 80%를 넘을 것 같으면 멈추고 보고한다.
- 결과를 받은 뒤 Volume은 삭제한다.

### ② 실무 워크플로

**Smart Triage(배치 3단 자동 분류).** 기존 신호만 써서 규칙으로 나눈다. 새 모델은 필요 없다.
- **재촬영 권고**: QC `exclude`(MULTI_LEAF, LEAF_TOUCHES_BORDER), 잎 없음, 규칙 엔진 폴백, 또는 BLUR/OVEREXP가 겹친 경우.
- **검토 필요**: QC `warn`, GRADE_AMBIG, 병반 비율 범위(ratio_hi − ratio_lo)가 넓음, 평균 확신도가 낮음, WebGPU/WASM 차이 경고, v2에서는 학생 모델의 불확실도가 높음.
- **자동 확정**: 위 두 조건에 걸리지 않음.
- 임계값은 실사진 95장 OOF로 정한다. 목표는 "자동 확정의 MAE ≤ 3 pp, 자동 확정 비율 ≥ 60%"이고, 근거와 함께 ADR로 고정한다.
- 화면에서는 배치 표에 3단 필터와 개수 배지를 단다. CSV에는 `extra_json.triage`로 넣어 32열 계약을 유지한다.

**1클릭 스마트 마스크 보정.**
- 1차(추가 모델 없음): 병반 확률 맵 위에서 클릭한 점부터 영역을 키운다. 확률 임계를 슬라이더로 조절하고, 브러시(더하기/빼기)와 되돌리기를 둔다.
- 2차(선택): 경량 클릭 분할(EdgeTAM 또는 MobileSAM 계열, Apache 2.0 확인 후) ONNX를 넣는다. 크기와 속도를 실측해서 정한다.
- 보정하면 비율과 QC를 다시 계산하고, 기록에 `human_verified=true`, 보정 전·후 마스크 SHA-256, 편집 횟수, 시각을 `extra_json.audit`로 남긴다. 원본 값은 덮어쓰지 않고 새 기록을 추가한다.

### ③ 현장 상품성과 자동화

- **로컬 DB**: IndexedDB에는 메타데이터와 기록을 둔다. OPFS에는 원본 사진, 마스크 PNG, 썸네일을 둔다. 스키마는 `site(구역) → plant(개체) → leaf → measurement`.
  - 서버로 보내지 않는다. 내보내기/가져오기 JSON으로 백업한다.
- **시계열 추적**: 같은 잎의 측정을 날짜순으로 이어 병반 확산 속도(%/day)를 구한다. 계산은 최소제곱 기울기와 신뢰구간이다.
  - 측정이 2회 미만이거나 QC 제외 기록은 계산하지 않는다.
  - 화면 문구는 비진단 원칙을 지켜 "기록된 면적 변화"로만 쓴다.
- **원클릭 리포트**:
  - PDF는 지금의 인쇄 리포트를 확장해서 브라우저 인쇄로 만든다.
  - XLSX는 외부 CDN 없이 저장소에 넣은 작은 라이브러리나 직접 만든 SpreadsheetML로 생성한다. 라이브러리 선택 시 라이선스를 확인한다.
- **카메라 가이드와 자동 셔터**:
  - `getUserMedia` 미리보기에서 Rust QC 일부(BLUR, OVEREXP, LEAF_TOUCHES_BORDER)를 저해상도로 프레임마다 돌린다.
  - 모두 통과한 상태가 N 프레임 이어지면 자동으로 촬영한다.
  - 권한 거부와 HTTPS 요구는 처리한다. 실기기 검수가 필요하다.
- **Active Learning 번들**:
  - 보정된 기록(`human_verified`)과 원본, 마스크를 zip으로 묶는다. 번들에는 manifest(해시, 기기, 모델 해시)를 넣는다.
  - 학습 스크립트가 이 번들을 그대로 받아 다음 교사/학생 학습에 넣는다.
  - 봉인·평가셋과 겹치는지 SHA-256으로 검사하는 단계를 넣는다.

## 3. Phase 1 실행 계획 (제안)

Phase 1은 "모델이 실제로 나아지는지"와 "WebGPU가 쓸 만한지"를 먼저 확인한다. ②의 Triage는 GPU 없이 할 수 있어 같이 진행한다. ③은 Phase 2 이후로 둔다.

| 순서 | 할 일 | GPU | 완료 조건 |
|---|---|---|---|
| P1-0 | ORT WebGPU 스파이크: 지금 C3 모델을 `['webgpu','wasm']`로 돌리고 패리티·속도 실측(이 PC Intel Gen12LP) | 없음 | 비율 차이 ≤ 0.1 pp, 폴백 동작 확인, P95 기록 |
| P1-1 | 가짜 라벨 후보 14,432장 목록과 누수 검사(그룹 단위 assert, 해시 기록) | 없음 | `train ∩ (val ∪ test) = ∅`, 근거 커밋 |
| P1-2 | Smart Triage 규칙과 임계값(95장 OOF 기반), 배치 표 필터 | 없음 | 자동 확정 MAE ≤ 3 pp, 단위 테스트 |
| P1-3 | **[승인 필요]** Modal 스파이크: 교사 1겹 + 처리량 실측 → 비용 재추정 | L40S 약 0.5 h | 실측 처리량으로 남은 단계 비용 재계산 |
| P1-4 | **[승인 필요]** 교사 5겹 → 가짜 라벨 → 학생 증류 | L40S 약 6~7 h | 학생 OOF Dice·MAE가 C3보다 좋음, ONNX ≤ 25 MB |
| P1-5 | 학생 모델 웹 적용 검토(ADR-016), DS-17 val 1회 평가는 별도 승인 | 없음 | 같은 세션에서 v1 대비 실측표 |

리스크와 되돌리기:
- PlantVillage는 실험실 배경 사진이다. 그래서 가짜 라벨이 현장 사진 성능으로 이어지지 않을 수 있다. 판단은 실사진 95장 OOF로만 한다.
- 교사가 PlantVillage 병반 정의(예: 황화잎말림의 노란 부분)를 v1 라벨 기준과 다르게 볼 수 있다. split 없는 4개 클래스는 1차에서 빼고 효과를 따로 본다.
- 384~512 px 학생은 WASM 폴백에서 느릴 수 있다. P1-0과 P1-4에서 12MP Long Task·P95를 다시 재고, 기준을 못 넘으면 256/384 이중 모델을 검토한다.
- 라이선스: DINOv3(맞춤 라이선스)와 학생 백본 가중치 원문은 배포 전에 사용자가 검토해야 한다.
- 되돌리기: 웹은 `v1.0-stable` 태그로 재배포하면 된다. 모델은 해시 고정이라 C3로 바로 돌아간다.

## 출처

- [DINOv3 License (Meta)](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
- [DINOv3 라이선스 문의 이슈](https://github.com/facebookresearch/dinov3/issues/31)
- [SAM 2 저장소(Apache 2.0)](https://github.com/facebookresearch/sam2)
- [SegFormer mit-b0 모델 카드(license: other)](https://huggingface.co/nvidia/mit-b0)
- [ONNX Runtime Web WebGPU EP 사용법](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
