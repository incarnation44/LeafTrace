# Phase 4 단계 3-B — 학습 스크립트 개선(A1·P1·P2)과 Kaggle B1 재학습 절차

- 작성일: 2026-12-04
- 대상 파일: `tools/phase4/train_unet_kaggle.py`, `tools/phase4/eval_unet_gates.py`, `tests/test_phase4_unet.py`
- 근거 문서: `docs/DECISIONS/ADR-006-phase4-initial-unet-results-and-diagnosis.md` §4(P1·P2), `docs/evidence/phase4/2026-12-04_exp_a1_a3/a1_a2_report.md` §1.8(A1 설계안)
- 이 문서는 코드 변경 기록이다. GPU 학습은 아직 돌리지 않았다. 재학습 결과는 아래 절차대로 돌린 뒤 따로 기록한다.

## 1. 요약

| 항목 | 이전 | 이후 |
| --- | --- | --- |
| P2 `epochs_run` | `args.epochs`(60)를 그대로 기록 | 실제로 끝난 마지막 에폭을 기록. `epochs_max`, `early_stopped`도 함께 기록 |
| P1 게이트 B 재현성 | `torch.manual_seed`만 호출. cuDNN 결정성 미설정. 120스텝 고정 | 모델을 만들기 직전에 Python·NumPy·torch(CPU/CUDA) 시드를 모두 다시 고정하고, 게이트 B 동안만 결정적 커널을 켠 뒤 원래대로 되돌린다. `--gate-b-steps`(기본 200) 추가 |
| A1 체크포인트 선택 | devval 전체(합성 위주 258장) 병반 Dice 최고값 하나 | 실사진(`source_type == "ds16"`) devval 병반 Dice 기준. MCID 0.02 동률 규칙, 건강 잎 과검률 5% 게이트 |
| 저장 체크포인트 | `best.pt`, `last.pt` | `best.pt`(선택 기준), `best_val_dice.pt`(v1 규칙), `last.pt` |
| 기록 | `train_history.csv` 7열 | 14열(앞 7열은 그대로, 뒤에 7열 추가). `train_report.json`·`MODEL_MANIFEST.json`에 `selection` 블록 |
| 게이트 C 보고서 | 모델 메타 없음 | 모델 옆 `MODEL_MANIFEST*.json`에 `selection`이 있으면 JSON·Markdown에 함께 표시. 없으면 예전과 같음 |

## 2. 변경 내역

### 2-1. P2 — `epochs_run` 실제 에폭 기록

- 원인: v1 코드의 보고서 조립부가 `"epochs_run": args.epochs`였다. 조기 종료로 54에폭에서 멈춰도 60이 기록됐다.
- 수정: 에폭 기록을 `TrainProgress` 클래스로 옮겼다. 에폭이 끝날 때마다 `update()`가 `epochs_run`을 그 에폭 번호로 바꾼다. 보고서는 `build_train_report()`가 `progress.epochs_run`으로 만든다.
- 추가 필드: `epochs_max`(설정값), `early_stopped`(인내 한도로 멈췄고 `epochs_run < epochs_max`일 때 true).
- 이어서 학습(`--resume`)할 때 시작 에폭은 `last.pt`의 `progress.epochs_run`(v1 체크포인트면 `ep`)에서 읽는다. `last.pt`가 이미 마지막 에폭이면 루프를 돌지 않고 그 값을 그대로 기록한다.

### 2-2. P1 — 게이트 B 시드 고정과 스텝 수

코드를 다시 읽어 v1에서 시드가 비어 있던 곳을 정리했다.

| 지점 | v1 상태 | 조치 |
| --- | --- | --- |
| 모델 초기값 | `torch.manual_seed(seed)` 호출(CPU·CUDA 모두 시드됨) | `set_seed()`로 같은 시점에 다시 고정 |
| Python `random`, NumPy 전역 RNG | 게이트 B에서는 고정하지 않음(학습 단계만 고정) | `set_seed()`에서 함께 고정 |
| 데이터 순서 | DataLoader에 시드 고정 `torch.Generator` 사용(워커 시드도 여기서 파생) | 그대로 유지 |
| 증강 | 게이트 B는 `augment=False` | 해당 없음 |
| GPU 커널 | `cudnn.deterministic` 미설정, 결정적 알고리즘 미사용 | 게이트 B 동안 `cudnn.deterministic=True`, `cudnn.benchmark=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`. 끝나면 이전 값으로 복구 |

- 판단: 초기값과 데이터 순서는 v1에서도 이미 고정돼 있었다. 따라서 실행마다 값이 달라진 가장 유력한 원인은 GPU 역전파 커널의 비결정성(예: 디코더 업샘플링 역전파의 원자적 덧셈, cuDNN 알고리즘 선택)으로 본다. 이것은 추정이며 T4에서 실제로 같은 값이 나오는지는 미확인이다.
- 복구를 넣은 이유: `--mode all`에서는 게이트 B 다음에 본 학습이 이어진다. 결정적 모드를 켠 채로 두면 본 학습의 속도와 수치가 v1과 달라진다. 그래서 `try/finally`로 원래 값을 되돌린다.
- `CUBLAS_WORKSPACE_CONFIG` 환경 변수는 넣지 않았다. 프로세스 전체에 남아 본 학습의 cuBLAS 경로까지 바꿀 수 있기 때문이다. `warn_only=True`라서 결정적 커널이 없는 연산은 실패하지 않고 경고만 남긴다.
- 스텝 수: v1은 120스텝(32장, 배치 8 → 30회 반복)에서 Dice `0.7548`/`0.7483`, loss `0.1480`/`0.1520`으로 기준(Dice ≥ 0.85, loss ≤ 0.1)에 못 미쳤다. 기본값을 200스텝(50회 반복)으로 올렸다. 기준값은 바꾸지 않았다. 200스텝이면 통과하는지는 미확인이다. 그래도 미통과면 `--gate-b-steps 300`처럼 늘려 다시 볼 수 있다.
- `gate_b_report.json` 추가 필드: `steps_requested`, `steps_v1`(120), `seed`, `torch_seeded`, `deterministic_kernels`. 기존 필드 이름과 의미는 그대로다.
- 호환성: 예전 호출(`--mode all --quantize-int8` 등)은 그대로 파싱된다. `gate_b_steps`가 없는 `Namespace`로 `run_gate_b`를 불러도 기본값 200을 쓴다.

### 2-3. A1 — 실사진 기준 체크포인트 선택

**에폭별 지표 (`evaluate`)**

- devval `full=1` 로더를 에폭마다 한 번만 돈다. 그 한 번의 결과에서 v1 지표와 새 지표를 함께 만든다(추가 추론 없음).
- `evaluate(..., tags=...)`: 로더 순서대로 샘플 태그를 받는다. 태그는 `sample_tag()`가 정한다. `manifest.csv`의 `source_type`이 있으면 그 값(소문자)을, 없으면(`mapping.csv` 대체 경로) 키에 `ds16`이 들어 있을 때 `ds16`을 쓴다.
- `real_lesion_dice`: `ds16` 태그이고 GT 병반이 있는 샘플의 병반 Dice 평균(argmax 디코드).
- `real_ratio_mae_pp`: `ds16` 태그 샘플 전체의 |예측 병반 비율 − GT 병반 비율| 평균(퍼센트포인트). 비율은 병반 픽셀 ÷ 잎(건강+병반) 픽셀.
- `real_n`: 위 부분집합의 샘플 수.
- `devval_healthy_fp_rate`: devval `full=1` 중 GT 병반이 0픽셀인 샘플에서, 예측 병반 비율이 1.0%를 넘거나 잎을 못 찾은 비율. v1의 `healthy_fp_rate`와 같은 정의다. 현재 꾸러미에서 이 샘플은 DS-18 건강 잎이다.
- 모든 지표는 256×256 학습 해상도에서 계산한다. 원본 해상도에서 재는 게이트 C 값과는 차이가 날 수 있다.

**선택 규칙 (`should_replace_best`)**

`--select-metric real_dice`(기본):

1. 건강 잎 과검률 > `--select-max-healthy-fp`(기본 0.05)인 에폭은, 이미 기준을 통과한 best가 있으면 탈락한다. 반대로 지금 best가 기준 미달이고 후보가 통과하면 후보가 무조건 이긴다. 통과한 에폭이 하나도 없을 때만 미달 후보끼리 아래 순서로 비교해 임시 best를 둔다(내보내기용 안전장치).
2. `real_lesion_dice` 차이가 `--select-mcid`(기본 0.02) 이상이면 높은 쪽.
3. 차이가 0.02 미만이면 동률로 보고 다음 순서로 고른다: `real_ratio_mae_pp` 낮은 쪽 → `devval_healthy_fp_rate` 낮은 쪽 → `val_loss` 낮은 쪽 → 늦은 에폭.

`--select-metric val_dice`: v1과 같다(`val_lesion_dice`가 엄격히 더 클 때만 교체).

자동 폴백: devval에 `ds16` 샘플이 없으면(`real_n == 0`, 미니·테스트 꾸러미) `real_dice`를 요청해도 `val_dice`로 바꾸고, 로그와 `selection.fallback_to_val_dice`에 남긴다.

**조기 종료는 v1 규칙 그대로**

- 인내(patience) 카운터는 여전히 `val_lesion_dice` 개선 여부로 센다.
- 이렇게 둔 이유: 같은 데이터·같은 시드라면 학습 궤적(에폭별 가중치, 멈추는 에폭)이 v1과 같아진다. 그러면 바뀌는 것은 "어느 에폭을 `best.pt`로 고르는가" 하나뿐이라 효과를 따로 볼 수 있다. 새 평가는 `no_grad` 추론만 하고 난수를 쓰지 않아 궤적에 영향이 없다.
- 단, B1에서 데이터 꾸러미가 바뀌면 궤적은 당연히 v1과 달라진다.

**체크포인트와 기록**

- `best.pt`: 선택 규칙의 최선. `selection` 블록, `select_metric`, `real_dice`, `real_dice_n`, `epoch_metrics`를 함께 저장.
- `best_val_dice.pt`: v1 규칙의 최선(`val_lesion_dice` 최고).
- `last.pt`: 매 에폭 덮어씀. 이어서 학습용 `progress` 상태 포함.
- 세 파일 모두 `checkpoint_role`, `val_lesion_dice`, `ep`를 가진다. 기존 키(`model`, `optimizer`, `best`, `bad`, `ep`, `encoder`, `input_size`, `classes`, `seed`)는 그대로다.
- `train_history.csv` 열: 앞 7열(`epoch`~`elapsed_s`)은 v1과 같고, 뒤에 `real_lesion_dice`, `real_ratio_mae_pp`, `real_n`, `devval_healthy_fp_rate`, `devval_healthy_n`, `best_val_dice_saved`, `best_saved`가 붙는다. 이어서 학습할 때 기존 파일 머리글이 다르면 `train_history.prev.csv`로 옮기고 새로 쓴다.
- `train_report.json`: 기존 키 유지(`best_devval_lesion_dice`는 v1처럼 val Dice 최고값). 추가: `epochs_max`, `early_stopped`, `best_val_dice_pt`, `last_pt`, `selection`.
- `selection` 블록: `metric`, `requested_metric`, `fallback_to_val_dice`, `real_n`, `mcid`, `max_healthy_fp`, `best_epoch`, `best_real_lesion_dice`, `best_real_ratio_mae_pp`, `best_devval_lesion_dice`(선택된 에폭의 val Dice), `devval_healthy_fp_rate`, `devval_healthy_n`, `healthy_gate_passed`, `best_val_loss`, `n_replacements`, `best_val_dice_epoch`, `best_val_dice`.

**내보내기 (`--mode export`)**

- `--export-ckpt {best,best_val_dice,last}` 추가. 기본 `best`는 v1과 같은 파일 이름(`leaftrace_unet.onnx`, `MODEL_MANIFEST.json`, `gate_d_report.json`)을 쓴다. 다른 값은 `_best_val_dice`, `_last` 접미사를 붙여 선택 모델을 덮어쓰지 않는다.
- `MODEL_MANIFEST.json` 추가 필드: `checkpoint`(파일, 역할, 에폭, 선택 지표, 그 에폭 지표), `selection`(최종 `train_report.json`의 블록, 없으면 체크포인트 안의 블록). `best_devval_lesion_dice`는 내보낸 체크포인트 에폭의 val Dice다(v1 체크포인트는 `best` 값으로 대체되어 같은 값).

### 2-4. `eval_unet_gates.py`

- `_load_manifest_selection(model_path)`: 모델과 같은 폴더의 `MODEL_MANIFEST*.json` 중 `model` 값이 이 ONNX 파일 이름과 같은 것을 고르고, 없으면 `MODEL_MANIFEST.json`을 쓴다. `selection`이 없거나 읽을 수 없으면 `None`이다.
- `gate-c` 보고서: `selection`이 있을 때만 JSON에 `selection` 키(매니페스트 SHA-256과 모델 SHA-256 일치 여부 `manifest_sha_match` 포함)를 더하고, Markdown 끝에 두 줄을 붙인다. CLI 인자와 기존 출력 키는 바뀌지 않았다.

## 3. 테스트

### 3-1. 실행 결과

| 명령 | 결과 |
| --- | --- |
| `uv run ruff check tools/phase4/train_unet_kaggle.py tools/phase4/eval_unet_gates.py tests/test_phase4_unet.py` | `All checks passed!`, 종료 코드 0 |
| `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_phase4_unet.py -q` (PowerShell) | `31 passed`, 종료 코드 0 (기존 20 + 신규 11) |
| `uv run pytest -q -k "not test_real_manifest"` (전체, 참고) | `73 passed, 1 deselected` |

- 환경: Python 3.12.14, pytest 9.2.0, ruff 0.17.6. 로컬에 torch가 없다. 새 테스트는 모두 torch 없이 돈다.
- 파일 SHA-256(테스트 시점):
  - `tools/phase4/train_unet_kaggle.py`: `93d17ebe161b5d649a492075a6bd1ae2ce26ac7270dd9230208dd6e1d5ac85d4`
  - `tools/phase4/eval_unet_gates.py`: `07f8476a165d292614641c9d3cb55bb227a0182d8ac9d0e91597315a8c1e1b34`
  - `tests/test_phase4_unet.py`: `353a24bfdbc5303ab2ccb26f635e6452a5788a6df58708fc7c8c8f42cde0cbf5`

### 3-2. 신규 테스트

| 테스트 | 확인 내용 |
| --- | --- |
| `test_should_replace_best_mcid_and_tiebreak_order` | 0.02 이상 차이는 Dice로 결정, 0.02 미만은 MAE → 건강 과검 → val_loss → 늦은 에폭 순 |
| `test_should_replace_best_healthy_fp_gate` | 과검률 > 5% 후보 탈락, 기준 통과 후보의 우선, 유효 후보가 없을 때의 임시 best, 임계값 인자 |
| `test_should_replace_best_val_dice_mode_and_metric_fallback` | `val_dice` 모드는 v1 엄격 비교, `real_n == 0`이면 `val_dice`로 자동 폴백 |
| `test_train_progress_records_actual_epochs_on_early_stop` | patience 3, 최대 60에폭에서 5에폭에 멈추면 `epochs_run == 5 < 60`, `early_stopped`, `selection` 값. 소스에 `"epochs_run": args.epochs`가 없음 |
| `test_train_progress_resume_state_roundtrip` | `last.pt` 상태 저장·복원, v1 체크포인트(`ep`/`best`/`bad`) 읽기 |
| `test_real_subset_metrics_and_sample_tag` | `ds16` 부분집합 Dice·MAE 계산, 건강 GT는 MAE에만 반영, 태그 판정 |
| `test_evaluate_aligns_real_tags_across_batches_and_full_mask` | 배치 경계와 `full=0` 제외가 섞여도 태그가 어긋나지 않음(넘파이 기반 가짜 텐서) |
| `test_set_seed_is_reproducible_without_torch` | `random`·NumPy 재시드, 주입한 torch의 `manual_seed`·`cuda.manual_seed_all` 호출 |
| `test_run_gate_b_is_seeded_deterministic_and_restores_flags` | 시드 고정이 모델 생성보다 먼저, 같은 시드 두 번은 같은 값·다른 시드는 다른 값, 결정적 플래그 복구, `--gate-b-steps` 반영, 인자 없을 때 200스텝 |
| `test_train_cli_new_options_and_history_layout` | 기존 CLI 호출 호환, 새 옵션 기본값, 내보내기 파일 이름, 이력 열 순서, 머리글 불일치 시 `.prev.csv` 이동 |
| `test_gate_c_reads_optional_manifest_selection` | `selection` 없는 매니페스트 무시, 파일 이름 일치 매니페스트 우선, Markdown 표시 유무 |

## 4. 알아둘 점과 한계

- **동률 연쇄**: 비교는 "현재 best ↔ 이번 에폭"으로 순차 진행한다. 0.02 미만 차이가 여러 에폭 이어지면 tie-break(특히 마지막 "늦은 에폭")로 best가 조금씩 뒤로 옮겨 갈 수 있다. 설계안 그대로 구현했고, 재학습 뒤 `train_history.csv`의 `best_saved` 열로 실제로 몇 번 바뀌었는지 확인할 수 있다(`selection.n_replacements`).
- **n=5 분산**: 실사진 devval은 5장이라 Dice 표준오차가 0.01~0.03 수준이다(설계안 §1.8). MCID 규칙은 순위 과신을 줄일 뿐 분산 자체를 줄이지는 않는다.
- **건강 잎 수가 0이면** `devval_healthy_fp_rate`는 0.0으로 기록되어 게이트를 통과한다. `devval_healthy_n`으로 확인한다.
- **이어서 학습할 때 스케줄러 상태는 복원하지 않는다.** v1부터 있던 동작이며 이번 범위에서 바꾸지 않았다.
- **설계안의 선택 항목**(top-k SWA, 다중 디코드 평균, 3에폭 이동평균, `pick-ckpt` 서브커맨드)은 이번에 넣지 않았다. 대신 `best_val_dice.pt`·`last.pt`를 같이 남기고 `--export-ckpt`로 각각 ONNX를 만들 수 있게 해 비교 근거를 확보했다.

## 5. Kaggle B1 재학습 절차

v1과 같은 노트북(`berber44/leaftrace`)과 데이터셋(`berber44/leaftrace-train`)을 쓴다고 가정한다.

### 5-0. 시작 전 확인 (로컬)

1. 이 변경과 B1 데이터 꾸러미 변경이 `main`에 커밋·푸시되어 있어야 한다. 노트북이 `git clone --depth 1`로 `main`을 받기 때문이다.
2. 푸시한 커밋 해시를 적어 둔다.
   ```powershell
   git log -1 --format=%H
   ```
3. B1용 `leaftrace-train.zip`(단계 3-A 결과물)을 준비하고 SHA-256을 적어 둔다.
   ```powershell
   Get-FileHash -Algorithm SHA256 <경로>\leaftrace-train.zip
   ```

### 5-1. 데이터셋 새 버전 올리기

**웹에서 (권장, v1과 같은 방식)**

1. Kaggle → Your Work → Datasets → `leaftrace-train` 열기.
2. 오른쪽 위 `New Version` 클릭.
3. 기존 파일을 지우고 새 `leaftrace-train.zip`을 올린다(v1처럼 zip 그대로).
4. Version notes에 `B1: <변경 요약>, zip sha256 <앞 16자리>`를 적는다.
5. `Create` → 처리 완료(초록 체크)까지 기다린다.

**CLI로 (선택)**

1. 빈 폴더에 `leaftrace-train.zip`과 `dataset-metadata.json`을 둔다.
   ```json
   {"id": "berber44/leaftrace-train", "title": "leaftrace-train", "licenses": [{"name": "other"}]}
   ```
2. 실행:
   ```powershell
   kaggle datasets version -p <폴더> -m "B1: <변경 요약>"
   ```

### 5-2. 노트북 설정 체크리스트

노트북 `leaftrace` → `Edit`:

- [ ] 오른쪽 `Input`에서 `leaftrace-train`을 방금 만든 최신 버전으로 바꾼다(버전 표시 확인).
- [ ] Settings → Accelerator: `GPU T4 x2`
- [ ] Settings → Internet: `On` (git clone, 사전학습 가중치 내려받기)
- [ ] Settings → Persistence: `Files only`
- [ ] Settings → Environment: v1과 같은 고정 환경(2026-11-19)
- [ ] 실행 셀에 아래 명령이 들어 있는지 확인

### 5-3. 실행 셀

```bash
%%bash
set -euo pipefail
nvidia-smi -L
cd /kaggle/working
rm -rf LeafTrace
git clone --depth 1 https://github.com/incarnation44/LeafTrace.git
git -C LeafTrace rev-parse HEAD
DATA_ROOT=$(dirname "$(find /kaggle/input -name manifest.csv | head -1)")
echo "DATA_ROOT=$DATA_ROOT"
sha256sum "$DATA_ROOT/manifest.csv"

# 1) smoke -> gate_b(200스텝, 시드 고정) -> train(real_dice 선택) -> export(best.pt)
python LeafTrace/tools/phase4/train_unet_kaggle.py \
  --data-root "$DATA_ROOT" --out-dir /kaggle/working/phase4 \
  --mode all --select-metric real_dice --gate-b-steps 200

# 2) 비교용: v1 규칙 최선(best_val_dice.pt)도 ONNX로 내보낸다
python LeafTrace/tools/phase4/train_unet_kaggle.py \
  --data-root "$DATA_ROOT" --out-dir /kaggle/working/phase4 \
  --mode export --export-ckpt best_val_dice

ls -la /kaggle/working/phase4
```

- `--quantize-int8`는 뺐다. ADR-006 P4에서 INT8은 FP32보다 느려 미채택 권고였다. 필요하면 1)번 명령 끝에 붙인다.
- 커밋 해시가 5-0에서 적은 값과 같은지 로그에서 확인한다.

### 5-4. 버전 실행

1. 오른쪽 위 `Save Version` 클릭.
2. `Save & Run All (Commit)` 선택. 대화형 세션은 유휴 시 꺼져 산출물이 사라질 수 있다(ADR-006 P5). 반드시 버전 실행으로 돌린다.
3. Version name에 `B1 real_dice`처럼 적고 `Save`.
4. 노트북 화면 → `Versions`에서 상태가 `Successful`이 될 때까지 기다린다.

### 5-5. 로그에서 바로 볼 것

- `=== stage: gate_b ===` 아래 JSON: `steps: 200`, `seed: 20261127`, `deterministic_kernels: true`, `passed` 값.
- 학습 줄마다 `real_lesion_dice`, `real_ratio_mae_pp`, `devval_healthy_fp_rate`, `best_epoch`가 찍힌다.
- `falling back to val_dice` 문구가 **없어야** 한다. 있으면 데이터 꾸러미의 devval에 `source_type == ds16` 행이 없다는 뜻이다.
- 마지막 `train_report.json` 출력: `epochs_run`이 실제 멈춘 에폭과 같은지, `selection.real_n`이 5인지.

### 5-6. 결과 내려받기 (로컬)

```powershell
kaggle kernels output berber44/leaftrace -p D:/LeafTrace_work/phase4/kaggle_out_b1
Get-ChildItem D:/LeafTrace_work/phase4/kaggle_out_b1/phase4
```

있어야 할 파일:

- `best.pt`, `best_val_dice.pt`, `last.pt`
- `leaftrace_unet.onnx`, `MODEL_MANIFEST.json`, `gate_d_report.json`
- `leaftrace_unet_best_val_dice.onnx`, `MODEL_MANIFEST_best_val_dice.json`, `gate_d_report_best_val_dice.json`
- `train_report.json`, `train_history.csv`, `gate_b_report.json`, `smoke_report.json`, `pip_freeze.txt`

빠른 확인:

```powershell
$r = Get-Content D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/train_report.json | ConvertFrom-Json
$r.epochs_run; $r.epochs_max; $r.early_stopped
$r.selection | Format-List
(Get-Content D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/gate_d_report.json | ConvertFrom-Json).passed
```

### 5-7. 로컬 게이트 C 검증

게이트 C는 DS-17 val 20장을 쓴다. 후보를 고르는 데 쓰지 말고 최종 확인에만 쓴다(ADR-006 §6 D). 두 모델을 각각 한 번씩만 돌린다.

```powershell
cd D:/LeafTrace
uv run python tools/phase4/eval_unet_gates.py gate-c `
  --model D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/leaftrace_unet.onnx `
  --out-json D:/LeafTrace_work/phase4/b1/gate_c_report.json

uv run python tools/phase4/eval_unet_gates.py gate-c `
  --model D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/leaftrace_unet_best_val_dice.onnx `
  --out-json D:/LeafTrace_work/phase4/b1/gate_c_report_best_val_dice.json
```

- 보고서 Markdown 끝의 `checkpoint selection` 줄과 `manifest sha256 matches model: True`를 확인한다.
- 비교 기준: v1 `docs/evidence/phase4/2026-12-04_unet_v1/local/gate_c_report.json`.

### 5-8. 근거 남기기

1. `docs/evidence/phase4/<날짜>_b1/kaggle/`에 `train_report.json`, `train_history.csv`, `gate_b_report.json`, `gate_d_report*.json`, `MODEL_MANIFEST*.json`, `smoke_report.json`, `pip_freeze.txt`, 실행 로그를 복사한다.
2. `local/`에 게이트 C JSON·Markdown을 복사한다.
3. `*.onnx`·`*.pt`는 git에 넣지 않고 SHA-256만 목록으로 남긴다.
   ```powershell
   Get-FileHash -Algorithm SHA256 D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/*.onnx, D:/LeafTrace_work/phase4/kaggle_out_b1/phase4/*.pt
   ```

## 6. 미확인

- T4 GPU에서 게이트 B를 두 번 돌렸을 때 값이 실제로 같은지(코드와 단위 테스트로만 확인).
- 게이트 B 200스텝으로 기준(Dice ≥ 0.85, loss ≤ 0.1)을 통과하는지.
- 결정적 모드에서 `warn_only` 경고가 어떤 연산에서 나오는지.
- 실제 torch·segmentation_models_pytorch 환경에서 `run_train`·`run_export` 전체 흐름(로컬에 torch가 없어 실행하지 못함). 순수 함수와 `evaluate`의 태그 정렬은 가짜 텐서로 확인했다.
- 실제 B1 꾸러미의 devval에 `ds16` 5장과 건강 잎 51장이 들어 있는지(단계 3-A 결과에 달림).
