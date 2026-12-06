# 백본 노트북을 Colab CLI로 돌리기

브라우저 탭을 지키지 않고 터미널에서 `backbone_experiments.ipynb`를 Colab GPU로 돌리는 방법.
도구: `tools/phase4/colab_cli_runner.py`, 공식 Colab CLI(<https://github.com/googlecolab/google-colab-cli>).

## 0. 준비

- Colab CLI는 **Linux·macOS 전용**이다. 윈도우에서는 WSL 안에서 돌린다.
- 저장소를 WSL에 클론하고 `uv sync`.
- CLI 설치: `uv tool install google-colab-cli` → `colab version`.
- 첫 `colab` 명령 때 로그인 주소가 터미널에 뜬다. 그 주소를 브라우저로 열고 **Google AI Pro를 결제하는 계정**으로 로그인한다. 실행기는 `colab` 출력을 바로바로 보여 주므로 `check`로 처음 로그인해도 된다.

## 1. 200유닛이 실제로 붙었는지 확인 (유닛 안 씀)

```bash
uv run python -m tools.phase4.colab_cli_runner check --evidence-dir docs/evidence/phase4/<날짜>_backbone/colab
```

- 출력된 잔량이 결제월 초에 200 안팎이어야 한다. 0이거나 잔량이 없으면 이 계정에는 유닛이 없다.
- Colab 웹 오른쪽 위 계정이 AI Pro 결제 계정인지 본다. 다르면 웹은 계정 전환, CLI는 `colab logout` 뒤 다시 로그인.
- Colab 웹 **설정 > Subscription**에 Google AI 플랜이 보여야 한다.
- **업그레이드 배너가 뜨거나 런타임 메뉴에서 L4·A100이 잠겨 있으면** 대개 다른 계정 로그인, 무료 체험 기간, 패밀리 플랜 구성원 중 하나다(이 경우 유닛이 안 들어온다).
- <https://colab.research.google.com/signup>에서도 현재 플랜이 보인다.

## 2. 실행 계획 보기 (아무것도 안 돎)

```bash
uv run python -m tools.phase4.colab_cli_runner plan
```

## 3. 실행

```bash
uv run python -m tools.phase4.colab_cli_runner run \
  --evidence-dir docs/evidence/phase4/<날짜>_backbone/colab
```

순서: `colab usage` → `colab new --gpu T4` → GPU 이름 기록 → `colab drivemount` → 노트북 실행 → `colab log` → `colab usage` → **항상 `colab stop`**(중간 실패해도).

증거 폴더에 남는 것: `run_meta.json`(노트북 sha256, GPU, 시작·끝 시각, 단계별 종료 코드), `usage_before.txt`·`usage_after.txt`, `gpu.txt`, `status.txt`, `notebook_stdout.txt`, `colab_log.md`.

- 기본은 **T4만** 허용한다. L4·A100·G4·H100은 `--gpu L4 --allow-premium-gpu`처럼 명시해야 한다.
- 참고(2단계 증거): T4에서 epoch당 약 27~31초 × 60 epoch ≈ 실행 1개 30분. 백본 4개 × 시드 2개면 약 4~5시간, 유닛으로 약 5~6개(T4 시간당 약 1.19유닛 기준, 추정).
- 끊겨도 같은 명령을 다시 돌리면 노트북이 끝난 실행은 건너뛰고 `last.pt`에서 `--resume`한다.

## 주의

- AI Pro에서 탭 없이 세션이 끝까지 유지되는지는 아직 확인 안 됐다. **처음에는 `SEEDS`를 시드 1개로 줄인 사본으로 짧게 시험**하고 `usage_after.txt`를 본다.
- 실행이 비정상 종료되면 `colab sessions`로 남은 런타임이 없는지 보고 `colab stop -s leaftrace-bb`.
- 노트북의 `drive.mount`는 `colab drivemount` 뒤라 "이미 마운트됨"으로 넘어가야 한다. 멈추면 그 출력이 `notebook_stdout.txt`에 남는다.
