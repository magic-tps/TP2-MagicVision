$ErrorActionPreference = 'Stop'
$env:JAVA_HOME = Join-Path $PSScriptRoot 'jdk-21.0.12.1+1'
$env:ANDROID_HOME = Join-Path $PSScriptRoot 'sdk'
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
$env:FLUTTER_SUPPRESS_ANALYTICS = 'true'
$env:DART_SUPPRESS_ANALYTICS = 'true'
# Use Windows' existing trusted roots for Java downloads; TLS validation stays enabled.
if ($env:JAVA_TOOL_OPTIONS -notmatch 'javax.net.ssl.trustStore') {
    $env:JAVA_TOOL_OPTIONS = "-Djavax.net.ssl.trustStoreType=Windows-ROOT -Djavax.net.ssl.trustStore=NUL $env:JAVA_TOOL_OPTIONS".Trim()
}
$flutterBin = Join-Path $PSScriptRoot 'flutter/bin'
$javaBin = Join-Path $env:JAVA_HOME 'bin'
$platformTools = Join-Path $env:ANDROID_HOME 'platform-tools'
$bootstrapAdb = Join-Path $PSScriptRoot 'platform-tools'
$env:PATH = "$flutterBin;$javaBin;$platformTools;$bootstrapAdb;$env:PATH"
