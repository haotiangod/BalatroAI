param(
    [Parameter(Mandatory)][string]$Checkpoint,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Name = 'bg-pair-5m',
    [ValidateRange(1, 2147483647)][int]$TotalSteps = 5000000,
    [ValidateRange(1, 5000)][int]$EvalN = 500,
    [ValidateSet('fp16', 'bf16', 'off')][string]$Amp = 'fp16'
)
$ErrorActionPreference = 'Stop'
$engine = (Resolve-Path (Join-Path $PSScriptRoot '..\work\Forkei-BalatroAI\engine-py')).Path
$python = Join-Path $engine '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Checkpoint)) { $Checkpoint = Join-Path $engine $Checkpoint }
$Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
$hash = (Get-FileHash -LiteralPath $Checkpoint).Hash
$modes = 'ante','blind'
$dirs = foreach ($mode in $modes) {
    $dir = Join-Path $engine "runs/$Name-$mode"
    if (Test-Path -LiteralPath $dir) { throw "Choose a fresh experiment name. $dir already exists." }
    $dir
}
foreach ($i in 0,1) {
    if ((Get-FileHash -LiteralPath $Checkpoint).Hash -ne $hash) { throw 'Starting checkpoint changed.' }
    & "$PSScriptRoot/run_blue_gold_v1.ps1" -RewardMode $modes[$i] -RunDir $dirs[$i] -Resume $Checkpoint -Amp $Amp -TotalSteps $TotalSteps -LrHorizon $TotalSteps -EvalEvery $TotalSteps -EvalN $EvalN
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Set-Content -LiteralPath (Join-Path $dirs[$i] 'parent.sha256') -Value $hash
}
$panels = foreach ($i in 1,0) {
    (Get-ChildItem -LiteralPath (Join-Path $dirs[$i] 'eval_rows') -Filter 'DEV_s8_raw_*.csv' | Select-Object -First 1).FullName
}
& $python "$PSScriptRoot/compare_training.py" $dirs[1] $dirs[0] --panel @panels
if ($LASTEXITCODE) { exit $LASTEXITCODE }
