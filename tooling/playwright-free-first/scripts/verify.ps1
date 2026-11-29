$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command node -ErrorAction SilentlyContinue)) { throw 'Node.js is missing.' }
if (-not (Test-Path 'node_modules/@playwright/test/package.json')) { throw 'Dependencies are missing. Run .\scripts\setup.ps1 first.' }

& npm run preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
& npm run doctor
if ($LASTEXITCODE -ne 0) { throw 'Browser doctor failed.' }
& npm test
if ($LASTEXITCODE -ne 0) { throw 'Smoke tests failed.' }
Write-Host 'VERIFY_PASS' -ForegroundColor Green
