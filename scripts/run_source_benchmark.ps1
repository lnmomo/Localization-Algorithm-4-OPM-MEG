param([string]$RunName = ("benchmark-train-" + (Get-Date -Format "yyyyMMdd-HHmmss-fff")))
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
$train = Join-Path (Get-Location) "runs\$RunName.npz"
New-Item -ItemType Directory -Path runs -Force | Out-Null
$weights = Join-Path (Get-Location) "runs\$RunName"
& $python -m opm_meg.evaluation.benchmark_sources --n 600 --make-train $train
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Path $weights | Out-Null
foreach ($seed in 0..2) {
    foreach ($emd in 0..1) {
        $mode = if ($emd) { 'on' } else { 'off' }
        $name = "$RunName-$mode-s$seed"
        & $python -m opm_meg.models.step24_train --name $name --data $train --seed $seed --epochs 5 --bs 32 --n_train 500 --n_val 75 --n_test 25 --emd $emd --lam_emd 0.1 --multitask 1 --selection shared-loss
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $dest = New-Item -ItemType Directory -Path (Join-Path $weights "$mode-s$seed")
        Copy-Item -LiteralPath "runs\$name\best.pt" -Destination $dest.FullName
    }
}
& $python -m opm_meg.evaluation.benchmark_sources --weights-dir $weights
exit $LASTEXITCODE
