param(
    [long]$TotalSteps = 5000000,
    [int]$NEnvs = 128,
    [int]$RolloutLen = 128,
    [int]$Threads = 8,
    [ValidateSet('cuda', 'cpu')]
    [string]$Device = 'cuda',
    [ValidateSet('auto', 'bf16', 'fp16', 'off')]
    [string]$Amp = 'auto',
    [ValidateSet('ante', 'blind', 'position')]
    [string]$RewardMode = 'ante',
    [ValidateRange(1, 10)]
    [double]$BlindTemperature = 1.0,
    [int]$MicroBatch = 1024,
    [ValidateRange(1, 128)]
    [double]$MinRamGB = 2.0,
    [int]$EvalN = 500,
    [int]$EvalEvery = 1000000,
    [ValidateRange(0.1, 1440)]
    [double]$CheckpointMinutes = 2,
    [long]$EnvSeedStart = 0,
    [long]$LrHorizon = 0,
    [switch]$NoPreview,
    [double]$PvPrior = 0.0,
    [double]$PvPriorDiscard = 0.0,
    [int]$PvPriorAnneal = 0,
    [string]$RunDir = '',
    [string]$Resume = '',
    [string]$InitModel = ''
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..\work\Forkei-BalatroAI')).Path
$enginePy = Join-Path $project 'engine-py'
$python = Join-Path $enginePy '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing $python. Build engine-py first. See work/Forkei-BalatroAI/engine-py/README.md."
}
if (-not (Test-Path -LiteralPath (Join-Path $enginePy 'python\train_v3.py'))) {
    throw "Forkei/BalatroAI checkout is incomplete: train_v3.py was not found."
}
if ($Resume -and $InitModel) { throw 'Choose Resume or InitModel.' }
if ($Amp -eq 'auto') { $Amp = if ($Device -eq 'cuda') { 'fp16' } else { 'off' } }
if ($Device -eq 'cpu' -and $Amp -eq 'fp16') { throw 'FP16 requires CUDA.' }
if ($NoPreview) {
    $PvPrior = 0
    $PvPriorDiscard = 0
    $PvPriorAnneal = 0
}
if ($PvPrior -ne 0 -or $PvPriorDiscard -ne 0 -or $PvPriorAnneal -ne 0) {
    throw 'Score priors must be zero. Preview remains available to the policy.'
}
if (-not $RunDir) { $RunDir = "runs/blue-gold-v1-$RewardMode" }
if (-not [IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $enginePy $RunDir }
$RunDir = [IO.Path]::GetFullPath($RunDir)
if ((Test-Path -LiteralPath (Join-Path $RunDir 'config.json')) -and -not $Resume) {
    throw "Run already exists. Choose a fresh -RunDir or use -Resume. $RunDir"
}
foreach ($key in @('Resume', 'InitModel')) {
    $path = Get-Variable -Name $key -ValueOnly
    if ($path) {
        if (-not (Test-Path -LiteralPath $path)) { $path = Join-Path $enginePy $path }
        Set-Variable -Name $key -Value (Resolve-Path -LiteralPath $path).Path
    }
}

# This profile is deliberately explicit. `unlock_mode=full` opens all 150
# Jokers, all tier-2 vouchers and all discoverable tags in revision 5. The
# profile used for seed generation is already fully Gold-stickered. In that
# state Balatro's Gold-Stake first-Legendary filter has no missing-Joker set,
# so the deterministic self-play seed stream is unrestricted.
$reward = @{
    reward_blind_base = $(if ($RewardMode -eq 'blind') { 0.1 } else { 0.0 })
    reward_ante_clear = $(if ($RewardMode -eq 'ante') { 0.1 } else { 0.0 })
    reward_position_clear = $(if ($RewardMode -eq 'position') { 0.1 } else { 0.0 })
    reward_blind_scale_with_ante = $false
    reward_boss_extra = 0.0
    reward_win_bonus = 1.0
    reward_loss_frac_scale = 0.0
    reward_loss_fixed = -1.0
    score_coef = 0.0
    money_coef = 0.0
    deck_quality_coef = 0.0
    step_penalty = 0.0
    reward_margin_coef = 0.0
    reward_margin_decades = 1.0
}
$preview = -not $NoPreview
$envJson = (($reward + @{
    obs_version = 5
    auto_order = $false
    auto_card_order = $false
    move_budget = 8
    ordered_targets = $true
    preview = $preview
}) | ConvertTo-Json -Compress)

# Keep the profile claim beside the run. It is metadata for the exact seeded
# simulator because the all-Gold state leaves the seed filter unconstrained.
$manifestPath = Join-Path $RunDir 'profile.json'
if (Test-Path -LiteralPath $manifestPath) {
    $old = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
    $oldTemperature = if ($null -eq $old.blind_temperature) { 1.0 } else { $old.blind_temperature }
    if ($old.engine_env_json.auto_order -ne $false -or $old.engine_env_json.auto_card_order -ne $false) {
        throw 'Legacy automatic ordering profile. Use a fresh run directory.'
    }
    if ($old.reward_mode -ne $RewardMode -or $old.engine_env_json.preview -ne $preview -or $oldTemperature -ne $BlindTemperature) {
        throw 'Use a new -RunDir when changing the reward mode, exploration temperature or preview.'
    }
}
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
(@{
    schema = 'balatro-ai.blue-gold.v1'
    deck = 'b_blue'
    stake = 8
    unlock_mode = 'full'
    gold_stickers = 'all'
    gold_sticker_count = 150
    seed_policy = 'unrestricted-all-gold-profile'
    env_seed_start = $EnvSeedStart
    reward_mode = $RewardMode
    blind_temperature = $BlindTemperature
    amp = $Amp
    resume = $Resume
    init_model = $InitModel
    pv_prior = $PvPrior
    pv_prior_discard = $PvPriorDiscard
    pv_prior_anneal = $PvPriorAnneal
    reward = $reward
    engine_env_json = ($envJson | ConvertFrom-Json)
} | ConvertTo-Json -Depth 8) | Set-Content -LiteralPath $manifestPath -Encoding utf8

$arguments = @(
    'python\train_v3.py',
    '--run-dir', $RunDir,
    '--total-steps', $TotalSteps,
    '--device', $Device,
    '--amp', $Amp,
    '--blind-temperature', $BlindTemperature,
    '--env-seed-start', $EnvSeedStart,
    '--micro-batch', $MicroBatch,
    '--min-ram-gb', $MinRamGB,
    '--eval-n', $EvalN,
    '--eval-every', $EvalEvery,
    '--lr-horizon', $LrHorizon,
    '--ckpt-minutes', $CheckpointMinutes,
    '--n-envs', $NEnvs,
    '--rollout-len', $RolloutLen,
    '--threads', $Threads,
    '--stake', '8',
    '--deck', 'blue',
    '--unlock-mode', 'full',
    '--obs-version', '5',
    '--env-json', $envJson,
    '--curr-prob', '0.0',
    '--pv-prior', $PvPrior,
    '--pv-prior-discard', $PvPriorDiscard,
    '--pv-prior-anneal', $PvPriorAnneal
)
if ($NoPreview) { $arguments += @('--no-preview') }
if ($Resume) { $arguments += @('--resume', $Resume) }
if ($InitModel) { $arguments += @('--init-model', $InitModel) }

Push-Location $enginePy
try {
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
