param([switch]$RunChecks)
$ErrorActionPreference = 'Stop'
$mlRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $mlRoot
$appRoot = Join-Path $mlRoot 'staging/android_detector4_candidate/app_flutter_magicvision'
. (Join-Path $workspaceRoot '.android_tools/use_build_tools.ps1')
# Windows PowerShell treats Java's informational stderr as an error record.
$ErrorActionPreference = 'Continue'
Push-Location -LiteralPath $appRoot
try {
    if ($RunChecks) {
        & flutter.bat test
        if ($LASTEXITCODE -ne 0) { throw 'Flutter tests failed' }
        & flutter.bat analyze
        if ($LASTEXITCODE -ne 0) { throw 'Flutter analysis failed' }
    }
    # Pub regenerates the release plugin registry after Flutter tests.
    & flutter.bat build apk --release --target-platform android-arm64
    if ($LASTEXITCODE -ne 0) { throw 'Android release build failed' }
    Write-Output (Join-Path $appRoot 'build/app/outputs/flutter-apk/app-release.apk')
} finally {
    Pop-Location
}
