# SPDX-License-Identifier: Apache-2.0
# One-command environment setup and verification for ModelForge (Windows PowerShell).
param(
    [switch]$CheckOnly,
    [string[]]$Extras = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if ($CheckOnly) {
        Write-Error "uv is not installed. Run: irm https://astral.sh/uv/install.ps1 | iex"
        exit 1
    }
    Write-Host "[bootstrap] Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
}

if (-not $CheckOnly) {
    $syncArgs = @("sync", "--all-groups")
    if (Test-Path "uv.lock") { $syncArgs += "--frozen" }
    foreach ($ex in $Extras) {
        $syncArgs += @("--extra", $ex)
    }
    & uv @syncArgs
}

Write-Host "[bootstrap] Running CLI smoke test and unit test suite..."
uv run mf --help | Out-Null
uv run pytest -q
Write-Host "[bootstrap] Ready. Next: uv run mf inspect --model C:\path\to\model --hardware rtx5090_sm120"
