$ErrorActionPreference = 'Stop'
$ReviewProject = Split-Path -Parent $PSScriptRoot
$ReviewWorkspace = Split-Path -Parent $ReviewProject
$ReviewUrl = 'http://localhost:8767'
try {
    $ReviewResponse = Invoke-RestMethod "$ReviewUrl/api/state" -TimeoutSec 3
} catch {
    $ReviewResponse = $null
}
if (-not $ReviewResponse) {
    Push-Location -LiteralPath $ReviewWorkspace
    try {
        docker desktop start --detach --timeout 30
        docker compose -p magicvision_cvat -f '91_herramientas\cvat_local\docker-compose.yml' -f '91_herramientas\cvat_magicvision.compose.yaml' up -d
        if ($LASTEXITCODE -ne 0) { throw 'No se pudo iniciar CVAT.' }
        $ReviewReady = $false
        for ($ReviewAttempt=0; $ReviewAttempt -lt 60; $ReviewAttempt++) {
            try {
                Invoke-RestMethod 'http://localhost:8080/api/server/about' -TimeoutSec 3 | Out-Null
                $ReviewReady = $true
                break
            } catch { Start-Sleep -Seconds 2 }
        }
        if (-not $ReviewReady) { throw 'CVAT no respondió. Ejecuta de nuevo el acceso directo en unos segundos.' }
        $ReviewLogs = Join-Path $ReviewProject 'reports\segmentation_full\live_review'
        New-Item -ItemType Directory -Path $ReviewLogs -Force | Out-Null
        $ReviewProcess = Start-Process -FilePath (Join-Path $ReviewWorkspace '.venv_campus22\Scripts\python.exe') -ArgumentList '-u','-m','tools.cvat_review.live_server','--port','8767','--no-autostart' -WorkingDirectory $ReviewProject -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $ReviewLogs 'server_v2.stdout.log') -RedirectStandardError (Join-Path $ReviewLogs 'server_v2.stderr.log')
        $ReviewProcess.Id | Set-Content -LiteralPath (Join-Path $ReviewLogs 'server_v2.pid')
        $ReviewPanelReady = $false
        for ($ReviewAttempt=0; $ReviewAttempt -lt 45; $ReviewAttempt++) {
            try {
                Invoke-RestMethod "$ReviewUrl/api/state" -TimeoutSec 3 | Out-Null
                $ReviewPanelReady = $true
                break
            } catch { Start-Sleep -Seconds 1 }
        }
        if (-not $ReviewPanelReady) { throw "El panel no respondió. Revisa los registros en $ReviewLogs" }
    } finally { Pop-Location }
}
Write-Output "Revisión en vivo: $ReviewUrl"
Start-Process $ReviewUrl
