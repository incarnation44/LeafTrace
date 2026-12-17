# LeafTrace: 다른 PC에서 clone한 뒤 설치부터 샘플 계측·테스트·웹 빌드까지 한 번에 점검한다.
# 사용법(저장소 루트, PowerShell):
#   powershell -ExecutionPolicy Bypass -File tools\setup_and_check.ps1           # 전체 점검
#   powershell -ExecutionPolicy Bypass -File tools\setup_and_check.ps1 -Quick    # 테스트 생략(설치·샘플·웹 빌드만)
#   powershell -ExecutionPolicy Bypass -File tools\setup_and_check.ps1 -Serve    # 끝나면 웹을 http://127.0.0.1:8788/ 로 띄움
# 학습·원본 데이터·유료 GPU·배포는 하지 않는다. 사진은 이 PC 밖으로 나가지 않는다.
param([switch]$Quick, [switch]$Serve)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
# 이 창에서만: 다른 작업 폴더를 가리키는 LEAFTRACE_* 변수가 있어도 지금 받은 저장소를 점검하게 한다
Get-ChildItem Env: | Where-Object { $_.Name -like 'LEAFTRACE_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$results = [System.Collections.Generic.List[object]]::new()

function Step($name, [scriptblock]$body) {
  Write-Host ""
  Write-Host "==== $name ====" -ForegroundColor Cyan
  $t = [Diagnostics.Stopwatch]::StartNew()
  $global:LASTEXITCODE = 0
  try {
    & $body
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "종료 코드 $LASTEXITCODE" }
    $results.Add([pscustomobject]@{ 단계 = $name; 결과 = 'PASS'; 초 = [int]$t.Elapsed.TotalSeconds })
  } catch {
    $results.Add([pscustomobject]@{ 단계 = $name; 결과 = 'FAIL'; 초 = [int]$t.Elapsed.TotalSeconds })
    Write-Host "실패: $_" -ForegroundColor Red
    $results | Format-Table -AutoSize
    exit 1
  }
}

function Need($cmd, $hint) {
  if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
    throw "$cmd 가 없습니다. 설치: $hint  (설치 후 PowerShell 창을 새로 열고 다시 실행하세요)"
  }
}

Step '1. 필요한 프로그램 확인' {
  if (Get-Command git -ErrorAction SilentlyContinue) { Write-Host (git --version) } else { Write-Host 'git 없음: GitHub에서 ZIP으로 받은 경우라면 그대로 진행합니다.' -ForegroundColor Yellow }
  Need uv 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
  Need node 'https://nodejs.org (22 LTS 권장, 20.19 이상)'
  Need npm 'Node.js와 함께 설치됨'
  $v = (node --version).TrimStart('v').Split('.') | ForEach-Object { [int]$_ }
  if (-not (($v[0] -eq 20 -and $v[1] -ge 19) -or ($v[0] -eq 22 -and $v[1] -ge 13) -or $v[0] -ge 24 -or $v[0] -eq 23)) {
    throw "Node $(node --version) 는 너무 낮습니다. 22.13 이상을 설치하세요."
  }
  Write-Host "$(uv --version) / node $(node --version) / npm $(npm --version)"
  Write-Host 'Python 3.12가 없으면 다음 단계에서 uv가 자동으로 내려받습니다.'
  $global:LASTEXITCODE = 0
}

Step '2. Python 패키지 설치 (uv sync --locked)' { uv sync --locked }

Step '3. 샘플 계측 (C3 모델, 사진 16장 기대값 대조)' { uv run python tools/sample_check.py }

$env:QT_QPA_PLATFORM = 'offscreen'
$env:LT_CORE_WASM = (Join-Path $Root 'samples\wasm\lt_core.wasm')

if (-not $Quick) {
  Step '4. Python 정적 검사 (ruff)' { uv run ruff check src tools tests }
  Step '5. Python 테스트 (pytest)' { uv run pytest -q }
}

Step '6. 웹 패키지 설치 (npm ci)' { Push-Location web; try { npm ci } finally { Pop-Location } }

if (-not $Quick) {
  Step '7. 웹 정적 검사 (eslint)' { Push-Location web; try { npm run lint } finally { Pop-Location } }
  Step '8. 웹 테스트 (node --test)' { Push-Location web; try { npm test } finally { Pop-Location } }
}

Step '9. 웹 빌드 (샘플 모델·WASM 포함, web/dist)' {
  Push-Location web
  try {
    node scripts/build.mjs --model ..\samples\model\leaftrace_unet.onnx --wasm ..\samples\wasm\lt_core.wasm
    $cfg = Get-Content dist\config.json -Raw | ConvertFrom-Json
    Write-Host "modelSha256 $($cfg.modelSha256)"
    Write-Host "coreWasmSha256 $($cfg.coreWasmSha256)"
  } finally { Pop-Location }
}

Write-Host ""
Write-Host "==== 요약 ====" -ForegroundColor Cyan
$results | Format-Table -AutoSize
Write-Host "모두 통과했습니다."
Write-Host "웹: Set-Location web; npm run serve  -> 브라우저에서 http://127.0.0.1:8788/ (samples\photos 사진을 끌어다 놓기)"
Write-Host "PC 앱: uv run python -m leaftrace.gui.app --unet-model samples\model\leaftrace_unet.onnx"

if ($Serve) { Set-Location web; npm run serve }
