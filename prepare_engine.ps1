# Only check out and apply the patch. The Python environment is a separate step.
param([string]$Destination = (Join-Path $PSScriptRoot '..\work\Forkei-BalatroAI'))
$ErrorActionPreference = 'Stop'
$source = 'https://github.com/Forkei/BalatroAI.git'
$revision = '227a83b75a53a277c4aeac2636b6c3f3a01fe823'
$patch = Join-Path $PSScriptRoot 'patches\blue-gold.patch'
if (-not (Test-Path -LiteralPath $Destination)) {
    git init --quiet $Destination
    if ($LASTEXITCODE) { throw 'Cannot create checkout.' }
    git -C $Destination remote add origin $source
    if ($LASTEXITCODE) { throw 'Cannot set upstream.' }
    git -C $Destination fetch --depth 1 origin $revision
    if ($LASTEXITCODE) { throw 'Cannot fetch the pinned revision.' }
    git -C $Destination checkout --detach $revision
    if ($LASTEXITCODE) { throw 'Cannot check out the pinned revision.' }
}
$head = git -C $Destination rev-parse HEAD
if ($LASTEXITCODE -or $head -ne $revision) { throw "Expected upstream $revision in $Destination. Existing files were preserved." }
git -C $Destination apply --reverse --check --quiet $patch
if ($LASTEXITCODE) {
    git -C $Destination diff --quiet HEAD -- engine-py
    if ($LASTEXITCODE) { throw 'Local engine changes found. Use a clean checkout.' }
    git -C $Destination apply --check $patch
    if ($LASTEXITCODE) { throw 'Patch does not apply to this checkout.' }
    git -C $Destination apply $patch
    if ($LASTEXITCODE) { throw 'Failed to apply the training patch.' }
}
Write-Output "Patched engine sources ready in $Destination\engine-py"
