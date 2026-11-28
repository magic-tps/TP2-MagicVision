$ErrorActionPreference = 'Stop'
$SegProject = Split-Path -Parent $PSScriptRoot
$SegWorkspace = Split-Path -Parent $SegProject
$SegPython = Join-Path $SegWorkspace '.venv_campus22\Scripts\python.exe'
$SegReports = Join-Path $SegProject 'reports\segmentation_full'
$SegManifest = Join-Path $SegProject 'datasets\magicvision_segmentation_full_v1\manifests\full_manifest.jsonl'
New-Item -ItemType Directory -Path $SegReports -Force | Out-Null
$SegAuditPath = Join-Path $SegReports 'COMPLETION_AUDIT.json'
if ((Test-Path -LiteralPath $SegAuditPath) -and (Test-Path -LiteralPath $SegManifest)) {
    $SegAudit = Get-Content -LiteralPath $SegAuditPath -Raw | ConvertFrom-Json
    $SegManifestHash = (Get-FileHash -LiteralPath $SegManifest -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($SegAudit.generation_complete -and $SegAudit.selection_manifest_sha256 -eq $SegManifestHash) {
        Write-Output "Segmentacion completa y verificada: $($SegAudit.images) imagenes, $($SegAudit.instance_masks) mascaras de objetos, $($SegAudit.cvat_batches) lotes."
        Write-Output "Informe: $SegAuditPath"
        exit 0
    }
}
$SegLock = Join-Path $SegReports 'run.lock'
if (Test-Path -LiteralPath $SegLock) {
    $SegPrevious = Get-Content -LiteralPath $SegLock -Raw | ConvertFrom-Json
    $SegExisting = Get-Process -Id $SegPrevious.pid -ErrorAction SilentlyContinue
    if ($SegExisting) {
        Write-Output "La segmentacion ya esta en ejecucion. PID: $($SegPrevious.pid)"
        if (Test-Path -LiteralPath (Join-Path $SegReports 'progress.json')) {
            Get-Content -LiteralPath (Join-Path $SegReports 'progress.json')
        }
        exit 0
    }
    Remove-Item -LiteralPath $SegLock
}
if (-not (Test-Path -LiteralPath $SegManifest)) {
    Push-Location -LiteralPath $SegProject
    try {
        & $SegPython -m tools.semantic_preparation.full_dataset prepare
        if ($LASTEXITCODE -ne 0) { throw 'No se pudo preparar el manifiesto completo.' }
    } finally { Pop-Location }
}
$SegStop = Join-Path $SegReports 'STOP'
if (Test-Path -LiteralPath $SegStop) { Remove-Item -LiteralPath $SegStop }
$SegStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$SegOut = Join-Path $SegReports "run_$SegStamp.stdout.log"
$SegErr = Join-Path $SegReports "run_$SegStamp.stderr.log"
$SegProcess = Start-Process -FilePath $SegPython -ArgumentList @('-u', '-m', 'tools.semantic_preparation.full_dataset', 'run') -WorkingDirectory $SegProject -WindowStyle Hidden -RedirectStandardOutput $SegOut -RedirectStandardError $SegErr -PassThru
@{pid=$SegProcess.Id; stdout=$SegOut; stderr=$SegErr; started_at=(Get-Date).ToUniversalTime().ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $SegReports 'launcher.json') -Encoding utf8
Write-Output "Segmentacion completa iniciada. PID: $($SegProcess.Id)"
Write-Output "Progreso: $(Join-Path $SegReports 'progress.json')"
Write-Output "Registro: $SegOut"
