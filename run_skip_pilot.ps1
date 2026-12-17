param(
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Name = 'bg-skip-pilot',
    [ValidateRange(1,256)][int]$Updates = 16,
    [ValidateSet(64,128)][int]$Envs = 64,
    [ValidateRange(1,128)][double]$MinRamGB = 1.25,
    [ValidateRange(1,1000)][int]$EvalN = 256
)
$ErrorActionPreference = 'Stop'
$engine = (Resolve-Path (Join-Path $PSScriptRoot '..\work\Forkei-BalatroAI\engine-py')).Path
$py = Join-Path $engine '.venv\Scripts\python.exe'
$parent = Join-Path $engine 'runs\bg-pair-5m-blind\checkpoints\final.pt'
$hash = (Get-FileHash -LiteralPath $parent).Hash
$step = & $py -c 'import sys,torch; print(torch.load(sys.argv[1],map_location="cpu",weights_only=False)["global_step"])' $parent
if ($LASTEXITCODE -ne 0 -or [long]$step -ne 5013504) { throw 'Unexpected pilot parent' }
$target = [long]$step + $Updates * $Envs * 128
$arms = @('blind', 'position', 'explore')
$dirs = foreach ($arm in $arms) {
    $dir = Join-Path $engine "runs/$Name-$arm"
    if (Test-Path -LiteralPath $dir) { throw "Run exists. Use a different name. $dir" }
    $dir
}
foreach ($i in 0,1,2) {
    if ((Get-FileHash -LiteralPath $parent).Hash -ne $hash) { throw 'Parent changed' }
    $reward = if ($i -eq 0) { 'blind' } else { 'position' }
    $temperature = if ($i -eq 2) { 4.0 } else { 1.0 }
    & "$PSScriptRoot/run_blue_gold_v1.ps1" -RewardMode $reward -BlindTemperature $temperature -RunDir $dirs[$i] -Resume $parent -Amp fp16 -TotalSteps $target -LrHorizon 6000000 -EvalEvery $target -EvalN $EvalN -NEnvs $Envs -MinRamGB $MinRamGB -MicroBatch 512 -CheckpointMinutes 0.5
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Set-Content -LiteralPath (Join-Path $dirs[$i] 'parent.sha256') -Value $hash
    $steps = @(Import-Csv -LiteralPath (Join-Path $dirs[$i] 'progress.csv'))
    if ($steps.Count -ne $Updates -or [long]$steps[-1].global_step -ne $target -or [int]$steps[-1].fallback) {
        throw "Incomplete or invalid run in $($dirs[$i])"
    }
}
$panels = foreach ($dir in $dirs) { Join-Path $dir "eval_rows/DEV_s8_raw_$target.csv" }
& $py "$PSScriptRoot/compare_training.py" --panel @panels
if ($LASTEXITCODE) { exit $LASTEXITCODE }
