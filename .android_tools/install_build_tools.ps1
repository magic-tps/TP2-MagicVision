$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

function Get-VerifiedArchive([string] $url, [string] $name, [string] $hash) {
    $path = Join-Path $root $name
    if ((Test-Path -LiteralPath $path) -and
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -eq $hash) {
        return $path
    }
    Write-Host "Downloading $name"
    & curl.exe --fail --location --retry 3 --connect-timeout 30 --silent --show-error --continue-at - --output $path $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $name" }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hash) {
        throw "Checksum mismatch: $name"
    }
    Write-Host "Verified SHA256: $name"
    return $path
}

$flutter = Get-VerifiedArchive `
    'https://storage.googleapis.com/flutter_infra_release/releases/stable/windows/flutter_windows_3.35.3-stable.zip' `
    'flutter_windows_3.35.3-stable.zip' `
    'c455e9403187e365b6a1ffde88e56f3acd124d636aa67219027132aae1e4e3fc'
if (-not (Test-Path -LiteralPath (Join-Path $root 'flutter/bin/flutter.bat'))) {
    Write-Host 'Extracting Flutter 3.35.3'
    & tar.exe -xf $flutter -C $root
    if ($LASTEXITCODE -ne 0) { throw 'Flutter extraction failed' }
}

$jdk = Get-VerifiedArchive `
    'https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.12.1%2B1/OpenJDK21U-jdk_x64_windows_hotspot_21.0.12.1_1.zip' `
    'OpenJDK21U-jdk_x64_windows_hotspot_21.0.12.1_1.zip' `
    'f9d6e191ab098c0d416e7d588a24420a8621cd2f4720dab2459b8b7b2d2d8b4e'
if (-not (Test-Path -LiteralPath (Join-Path $root 'jdk-21.0.12.1+1/bin/java.exe'))) {
    Write-Host 'Extracting Temurin JDK 21'
    & tar.exe -xf $jdk -C $root
    if ($LASTEXITCODE -ne 0) { throw 'JDK extraction failed' }
}

$sdk = Get-VerifiedArchive `
    'https://dl.google.com/android/repository/commandlinetools-win-15859902_latest.zip' `
    'commandlinetools-win-15859902_latest.zip' `
    '90ae805d20434428bffcb699c290860f19bb5f66a67e6b330067e3de801fb04a'
$sdkRoot = Join-Path $root 'sdk'
$toolsRoot = Join-Path $sdkRoot 'cmdline-tools'
$latest = Join-Path $toolsRoot 'latest'
if (-not (Test-Path -LiteralPath (Join-Path $latest 'bin/sdkmanager.bat'))) {
    New-Item -ItemType Directory -Path $sdkRoot -Force | Out-Null
    Write-Host 'Extracting Android command-line tools'
    & tar.exe -xf $sdk -C $sdkRoot
    if ($LASTEXITCODE -ne 0) { throw 'SDK tools extraction failed' }
    $source = (Resolve-Path -LiteralPath $toolsRoot).Path
    $destination = [IO.Path]::GetFullPath($latest)
    $workspace = [IO.Path]::GetFullPath($root) + [IO.Path]::DirectorySeparatorChar
    if (-not $source.StartsWith($workspace, [StringComparison]::OrdinalIgnoreCase) -or
        -not $destination.StartsWith($workspace, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'SDK paths must stay within the tool workspace'
    }
    # Retain the archive layout in the SDK's required cmdline-tools/latest folder.
    New-Item -ItemType Directory -Path $latest -Force | Out-Null
    foreach ($name in @('bin', 'lib', 'NOTICE.txt', 'source.properties')) {
        Move-Item -LiteralPath (Join-Path $source $name) -Destination (Join-Path $destination $name)
    }
}
Write-Host 'Portable build tools are ready; SDK packages and licenses are a separate step.'
