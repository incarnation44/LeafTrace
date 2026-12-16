# LeafTrace 증거 자료 안내

이 디렉터리는 실험 보고서, 측정 JSON, 스크립트 사본과 체크섬 기록을 보관한다.
모델 바이너리(`*.onnx`, `*.pt`, `*.wasm`)와 원본 데이터는 Git에 포함하지 않는다.

## 체크섬 기준

- 각 실험 폴더의 `SHA256SUMS_evidence.txt`·`SHA256SUMS.txt`는 실험 당시 검증 기록을 보존한 역사적 목록이다.
  - 감사 시점의 원래 189개 항목(감사 보고서에는 188개로 집계)은 서로 다른 줄바꿈 기준이 섞여 있었다.
  - 85개는 Git 저장 바이트와 Windows 작업본 바이트가 같았고, 80개는 Windows CRLF 작업본 바이트에서만 일치했으며, 23개는 Git LF 저장 바이트에서만 일치했다.
  - 1개(`2026-12-10_track_c2/local/gate_c_c3_full_s28_last.json`)는 어느 쪽과도 일치하지 않았다.
- 공개 체크아웃의 일관된 검증에는 `SHA256SUMS_public_git.txt`를 사용한다. 이 목록은 `docs/evidence/` 아래 공개 파일 전체를 Git 저장 바이트 기준 SHA-256으로 기록한다.
  - Git 저장 바이트는 각 파일의 `.gitattributes`와 줄바꿈 정책을 따른다. `-text`가 지정된 폴더(`2026-12-05_unet_b4`, `2026-12-06_stage2`, `2026-12-05_ds19_parity`)의 파일은 작업본 원본 바이트 그대로 저장되므로 원본 바이트를 해시한다.
  - 그 외 텍스트 파일은 Git이 저장하는 LF 바이트를 해시한다. 체크아웃 작업본의 CRLF 바이트를 기준으로 삼지 않는다.
  - 바이너리 파일이 포함되면 줄바꿈 정규화 없이 원본 바이트 그대로 계산한다.
- 2026-12-16 공개 정리에서 다음 9개 항목의 목록 해시를 공개 Git 저장 바이트 해시로 갱신했다. 이전에 기록된 실험 당시 해시는 아래 표에 보존한다.

| 파일 | 이전 기록 해시 | 공개본 해시 | 변경 이유 |
| --- | --- | --- | --- |
| `phase4/2026-12-10_track_c2/local/gate_c_c3_full_s28_last.json` | `66e9444baf35223bfba82ba384e2ec4871d866978c909cf02846bae9f3630b34` | `1250ffaa67029c1eb410a0a596155d7907d403407975821e1a1d6ed0a6e6dd4b` | 이전 마스킹 커밋에서 `machine.hostname`을 `<HOSTNAME>`으로 바꾼 뒤 체크섬을 갱신하지 않은 것 반영 |
| `phase4/2026-12-10_track_c2/README.md` | `0c33767e0cf16ca667128ee7e001fa219c0069bd382af90b112bcb78685ec599` | `1e96fcf2351d4606053660e6ec729b35de7da3fc2f111d25edc8f2d217d34bad` | 체크섬 기준 설명 추가 |
| `phase4/2026-12-04_b1_prep/b1_ds18_report.json` | `25c6b27ac543816823f10b85cdd9af23503db721513509d7e8cec0fd70040b67` | `24f526e51e71ca74bebe772bcdfaccca4dd25c74ed663d4e3ac983ac8f4cefef` | Kaggle 소유자 식별자를 `<KAGGLE_OWNER>`로 마스킹 |
| `phase4/2026-12-04_b1_prep/b1_ds18_report.md` | `febe5f3631cad1f8a0d8d14bc22b9cdb88317031a863fa05cf6be0a93a865c24` | `b90ce8ab4c4eaf460bcde8ed1249fde45ba850633ad02a24b369cef4a7e5c4dc` | 위와 같음 |
| `phase4/2026-12-04_b1_prep/b1_train_code_report.md` | `1fc037b70656aae62385ec95c5daf7713d6f60858a38e5f99482f46c29f60b8c` | `ce96832e3d50666d2be1a8efc979b8c466918acd4269cb198c08c7b2ea0d8487` | 위와 같음 |
| `phase4/2026-12-04_unet_b1/kaggle/notebook787582fd07.log` | `b144117b4480e2e95b97fd1489f6836ca2c6eb6f3896307605b9eb7b00625885` | `2af93f839a419bc699c40f495317909f1e2f1c32594eb439a22f755e07bcca0a` | 실험 로그의 Kaggle 소유자 식별자 마스킹 |
| `phase4/2026-12-04_unet_v1/kaggle/kaggle_run.log` | `96f0cf40e69a45aeca9140dd7329d5c7ac334fc0cd88b2fe89bb0c859a02c2b6` | `9913a26bf742363adb2a068bed548146580fec654cab13b9db51c21392d8b631` | 위와 같음 |
| `phase4/2026-12-05_unet_b4/kaggle_384/leaftrace-b4-384.log` | `b5cd831a6fdae2069e675d851d171e57fce9642ee04f06c196930133b5effd61` | `ad9e702f05321a6ae9d21e0c5cb5204d02fcf71ffd793e895047680c9c095740` | 위와 같음 |
| `phase4/2026-12-05_unet_b4/kaggle_512/leaftrace-b4-512.log` | `e4e79f2372a8da512087fd82fe5c596c090f45a6410f9ccfcd69bdf44eca7b4e` | `8ba6375214f8a13999831a1a7bd67528314f32195079d7b91d3ce2f14f0f611d` | 위와 같음 |

- 위 마스킹은 계정명 문자열만 바꿨고 실험 출력·측정값·해시 계산에 쓰인 다른 값은 삭제하거나 바꾸지 않았다.
- `2026-12-10_web_model_c3/e2e_*.json`의 해시 차이는 ADR-015에 원인과 원본/공개본 해시를 함께 기록했다.
- 노트북·보고서의 GitHub 다운로드 URL(`raw.githubusercontent.com`, `git clone`)은 실제 실행 경로이자 공개 프로젝트 저장소 식별자이므로 임의로 치환하지 않았다.
- `SHA256SUMS_models_not_in_git.txt`는 Git에 없는 모델 바이너리의 실험 당시 해시 기록이며, 위 공개 파일 목록과 별개다.

## 검증 방법

`SHA256SUMS_public_git.txt`는 저장소 루트 기준 상대 경로를 사용한다. 커밋된 저장소에서는 각 줄의 `<path>`에 대해 `git show HEAD:<path>` 바이트의 SHA-256을 계산해 대조한다.

```powershell
python - <<'PY'
import hashlib, subprocess
for line in open("docs/evidence/SHA256SUMS_public_git.txt", encoding="utf-8"):
    digest, path = line.rstrip("\n").split("  ", 1)
    data = subprocess.check_output(["git", "show", f"HEAD:{path}"])
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"mismatch: {path}")
print("OK")
PY
```

PowerShell에서는 Bash here-doc 대신 다음처럼 실행할 수 있다.

```powershell
@'
import hashlib, subprocess
for line in open("docs/evidence/SHA256SUMS_public_git.txt", encoding="utf-8"):
    digest, path = line.rstrip("\n").split("  ", 1)
    data = subprocess.check_output(["git", "show", f"HEAD:{path}"])
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"mismatch: {path}")
print("OK")
'@ | python -
```

역사적 목록의 Windows 작업본 기준 항목은 줄바꿈 정책 차이로 Git LF 체크아웃에서 일치하지 않을 수 있다. 이 경우 실험 당시 기록을 유지한 것으로 보고 공개본 검증에는 위 공개 목록을 사용한다.
