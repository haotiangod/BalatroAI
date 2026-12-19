param(
    [Parameter(Mandatory)]
    [string]$Checkpoint,
    [int]$N = 1000,
    [int]$First = 0,
    [ValidateSet('cuda', 'cpu')]
    [string]$Device = 'cuda',
    [ValidateSet('auto', 'bf16', 'fp16', 'off')]
    [string]$Amp = 'auto',
    [ValidateSet('SOLVE', 'DEV', 'TST', 'FIN')]
    [string]$Panel = 'SOLVE',
    [string]$OutCsv = '',
    [string]$CompareCsv = '',
    [switch]$NoPreview,
    [int]$Threads = 8
)

$ErrorActionPreference = 'Stop'
if ($Amp -eq 'auto') { $Amp = if ($Device -eq 'cuda') { 'fp16' } else { 'off' } }
if ($Device -eq 'cpu' -and $Amp -eq 'fp16') { throw 'FP16 requires CUDA.' }
$project = (Resolve-Path (Join-Path $PSScriptRoot '..\work\Forkei-BalatroAI')).Path
$enginePy = Join-Path $project 'engine-py'
$python = Join-Path $enginePy '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing $python. Build engine-py first."
}
$preview = if ($NoPreview) { 'false' } else { 'true' }
$envJson = '{"obs_version":5,"auto_order":false,"auto_card_order":false,"ordered_targets":true,"move_budget":8,"preview":' + $preview + '}'
if (Test-Path -LiteralPath $Checkpoint) { $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path }
$extra = @()
if ($OutCsv) { $extra += @('--out', $OutCsv) }
if ($CompareCsv) { $extra += @('--compare', $CompareCsv) }
Push-Location $enginePy
try {
    & $python 'python\evalkit.py' '--ckpt' $Checkpoint '--panel' $Panel '--n' $N '--first' $First '--stake' '8' '--deck' 'blue' '--unlock' 'full' '--device' $Device '--amp' $Amp '--threads' $Threads '--obs-version' '5' '--env-json' $envJson @extra
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
