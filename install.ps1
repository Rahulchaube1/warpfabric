# Universal WarpFabric CLI installer for Windows x64.
# Verifies SHA-256 against the official GitHub Release before installing.
# Usage:
#   irm https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/install.ps1 | iex
$ErrorActionPreference = "Stop"

$Repo = "Rahulchaube1/warpfabric"
$Version = if ($env:WARPFABRIC_VERSION) { $env:WARPFABRIC_VERSION } else { "0.1.0" }
$InstallDir = if ($env:WARPFABRIC_INSTALL_DIR) { $env:WARPFABRIC_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "warpfabric\bin" }

$Asset = "warpfabric-cli-windows-x86_64.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/v$Version"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("warpfabric-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Asset
    $SumsPath = Join-Path $TmpDir "SHA256SUMS-desktop.txt"

    Write-Host "Downloading WarpFabric v$Version ($Asset)..."
    Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ZipPath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS-desktop.txt" -OutFile $SumsPath -UseBasicParsing

    $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match "\s+$([regex]::Escape($Asset))$" } | Select-Object -First 1
    if (-not $ExpectedLine) {
        throw "Checksum entry for $Asset not found."
    }
    $ExpectedSha = ($ExpectedLine -split "\s+")[0].ToLowerInvariant()
    $ActualSha = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()

    if ($ActualSha -ne $ExpectedSha) {
        throw "SHA-256 mismatch! Expected $ExpectedSha, got $ActualSha."
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($UserPath -notlike "*$InstallDir*") {
        $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "Added $InstallDir to your user PATH."
    }

    $ExePath = Join-Path $InstallDir "warpfabric.exe"
    Write-Host "Verified and installed warpfabric v$Version to $ExePath"
    & $ExePath --version
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
