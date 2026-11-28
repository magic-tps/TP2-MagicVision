$ErrorActionPreference = 'Stop'
$ReviewProject = Split-Path -Parent $PSScriptRoot
$ReviewWorkspace = Split-Path -Parent $ReviewProject
Push-Location -LiteralPath $ReviewWorkspace
try {
    docker desktop start --detach --timeout 30
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo iniciar Docker Desktop.' }
    docker compose -p magicvision_cvat -f '91_herramientas\cvat_local\docker-compose.yml' -f '91_herramientas\cvat_magicvision.compose.yaml' up -d
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo iniciar CVAT.' }
    Write-Output 'Editor: http://localhost:8080/projects'
    Write-Output 'Usuario: magicvision'
    Write-Output "Acceso local: $(Join-Path $ReviewWorkspace '91_herramientas\cvat_config\admin_credentials.local.json')"
    Start-Process 'http://localhost:8080/projects'
} finally { Pop-Location }
