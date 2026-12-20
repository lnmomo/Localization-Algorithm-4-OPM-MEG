param(
    [string]$InputRun = 'runs/squid-data-20261216',
    [string]$RunName = ('patient-benchmark-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')),
    [switch]$UseArchivedWeights,
    [string]$ArchiveWeightsDir = 'runs'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($RunName -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$') {
    throw 'RunName must contain only letters, digits, underscores and hyphens.'
}
$python = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').Path
$inputRoot = (Resolve-Path -LiteralPath $InputRun).Path
$weightsDir = if ($UseArchivedWeights) {
    (Resolve-Path -LiteralPath $ArchiveWeightsDir).Path
} else { 'runs' }
$runRoot = Join-Path (Get-Location) "runs/$RunName"
$cases = @('EPNC-009', 'EPNC-012', 'EPNC-025')
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

function Invoke-Stage {
    param([string]$Label, [string[]]$Arguments)
    $log = Join-Path $runRoot "logs/$Label.log"
    Write-Host "Running $Label"
    & $python @Arguments *> $log
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $log -Tail 35
        throw "$Label failed with exit code $LASTEXITCODE. Log at $log"
    }
}

New-Item -ItemType Directory -Path $runRoot | Out-Null
New-Item -ItemType Directory -Path "$runRoot/logs" | Out-Null
# Use the prepared local inputs without copying or changing them.
foreach ($folder in @('opm-input', 'coreg-python-batch')) {
    New-Item -ItemType Junction -Path "$runRoot/$folder" -Target "$inputRoot/$folder" | Out-Null
}
New-Item -ItemType Directory -Path "$runRoot/reproduced" | Out-Null
Copy-Item -LiteralPath "$inputRoot/reproduced/squid_dipoles.csv" -Destination "$runRoot/reproduced"

$forward = "$runRoot/origin-fwd-0"
$assets = "$runRoot/origin-simnet-assets-0"
$baselines = "$runRoot/origin-baselines-0"
$simnet = "$runRoot/origin-simnet-results-0"
$common = "$runRoot/origin-common-0"
$weightsPrefix = if ($UseArchivedWeights) { 'origin-simnet-0' } else { $RunName }

Invoke-Stage 'forward' @('-m', 'opm_meg.data.build_candidate_opm_forward', "$runRoot/opm-input",
    "$runRoot/coreg-python-batch", $forward, '--mindist-mm', '5')
Invoke-Stage 'assets' @('-m', 'opm_meg.data.prepare_candidate_simnet', $forward, "$runRoot/coreg-python-batch", $assets)
if ($UseArchivedWeights) {
    Invoke-Stage 'checkpoint-verification' @('-m', 'opm_meg.evaluation.verify_patient_checkpoint_inputs', $inputRoot, $runRoot, "--weights-dir", $weightsDir)
}
foreach ($case in $cases) {
    $caseInput = "$runRoot/opm-input/$case"
    Invoke-Stage "$case-classical" @('-m', 'opm_meg.localization.localize_opm_baselines', "$caseInput/opm-spike-epo.fif",
        "$forward/$case/opm-point-sphere-fwd.fif", "$caseInput/noise-qc/opm-baseline-cov.fif",
        "$baselines/$case", '--case', $case, '--include-project')
    if ($UseArchivedWeights) { continue }
    foreach ($emd in @(0, 1)) {
        $name = "$RunName-$case-emd$emd"
        Invoke-Stage "$case-emd$emd" @('-m', 'opm_meg.models.step24_train', '--name', $name,
            '--assets-dir', "$assets/$case", '--data', 'train.npz', '--seed', '0',
            '--epochs', '5', '--bs', '32', '--n_train', '500', '--n_val', '75', '--n_test', '25',
            '--emd', "$emd", '--lam_emd', '0.1', '--selection', 'shared-loss')
    }
}
Invoke-Stage 'simnet' @('-m', 'opm_meg.models.evaluate_candidate_simnet', $assets, "$runRoot/opm-input", $weightsDir,
    $simnet, '--prefix', $weightsPrefix)
Invoke-Stage 'common-simulation' @('-m', 'opm_meg.evaluation.benchmark_candidate_simnet', $assets, $forward, $weightsDir,
    $common, '--prefix', $weightsPrefix)
Invoke-Stage 'squid-agreement' @('-m', 'opm_meg.evaluation.score_opm_origin_sensitivity', $runRoot,
    "$runRoot/origin-agreement-all", '--include-simnet', '--zero-only')
Invoke-Stage 'delivery' @('-m', 'opm_meg.evaluation.export_benchmark_delivery', $runRoot, "$runRoot/delivery")
Write-Host "Delivery written to $runRoot/delivery"
