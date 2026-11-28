param([string]$DeviceId)
$ErrorActionPreference = 'Stop'
$workspaceRoot = Split-Path -Parent $PSScriptRoot
$adbMagicVision = Join-Path $workspaceRoot '.android_tools/sdk/platform-tools/adb.exe'
$apkMagicVision = Join-Path $PSScriptRoot 'MagicVision_1.4.1_CLASES_POR_MODELO.apk'
$checksumFile = "$apkMagicVision.sha256"
foreach ($requiredFile in @($adbMagicVision, $apkMagicVision, $checksumFile)) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "No se encontro el archivo requerido: $requiredFile"
    }
}
$expectedHash = ((Get-Content -LiteralPath $checksumFile -Raw).Trim() -split '\s+')[0]
if ($expectedHash -notmatch '^[a-fA-F0-9]{64}$' -or
    (Get-FileHash -LiteralPath $apkMagicVision -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'El APK no coincide con su verificacion SHA256. No se instalo.'
}
$deviceOutput = @(& $adbMagicVision devices)
if ($LASTEXITCODE -ne 0) { throw 'ADB no pudo listar los dispositivos.' }
$connectedDevices = @($deviceOutput | ForEach-Object {
    if ($_ -match '^(\S+)\s+device(?:\s|$)') { $Matches[1] }
})
if (-not $DeviceId) {
    if ($connectedDevices.Count -eq 0) {
        throw 'Conecta el celular por USB, habilita la depuracion y autoriza este equipo.'
    }
    if ($connectedDevices.Count -gt 1) {
        throw 'Hay varios celulares. Repite el comando con -DeviceId SERIAL.'
    }
    $DeviceId = $connectedDevices[0]
}
if ($DeviceId -notin $connectedDevices) {
    throw "El dispositivo $DeviceId no esta conectado y autorizado en ADB."
}
& $adbMagicVision -s $DeviceId install -r $apkMagicVision
if ($LASTEXITCODE -ne 0) { throw 'No se pudo actualizar la aplicacion.' }
$installedPackage = & $adbMagicVision -s $DeviceId shell dumpsys package com.example.mi_app.dualmode
if ($LASTEXITCODE -ne 0 -or
    -not ($installedPackage -match 'versionName=1\.4\.1(?:\s|$)') -or
    -not ($installedPackage -match 'versionCode=11(?:\s|$)')) {
    throw 'No se pudo confirmar la version 1.4.1+11 instalada. No se abrio la app.'
}
& $adbMagicVision -s $DeviceId shell am start -n 'com.example.mi_app.dualmode/com.example.mi_app.MainActivity'
if ($LASTEXITCODE -ne 0) { throw 'La app se actualizo pero no se pudo abrir.' }
Write-Output 'MagicVision 1.4.1 instalada y abierta. Abre Clases por modelo para elegir los objetos de cada modelo.'
