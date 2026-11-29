$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

Write-Host '=== Playwright Free-First Setup ===' -ForegroundColor Cyan
$node = Get-Command node -ErrorAction SilentlyContinue
$npm = Get-Command npm -ErrorAction SilentlyContinue
if (-not $node -or -not $npm) {
  Write-Host 'Node.js/npm belum ditemukan.' -ForegroundColor Yellow
  Write-Host 'Install Node.js LTS (24.x direkomendasikan) dari https://nodejs.org/en/download atau jalankan:'
  Write-Host 'winget install --id OpenJS.NodeJS.LTS -e'
  exit 2
}
$nodeVersionText = (& node --version).Trim().TrimStart('v')
$nodeMajor = [int]($nodeVersionText.Split('.')[0])
if ($nodeMajor -lt 22 -or $nodeMajor -ge 27) {
  throw "Node.js $nodeVersionText tidak didukung. Gunakan Node.js 22.x-26.x; 24.x direkomendasikan."
}
Write-Host "Node.js $nodeVersionText ditemukan." -ForegroundColor Green
Write-Host "npm $((& npm --version).Trim()) ditemukan." -ForegroundColor Green

Set-Location (Split-Path -Parent $PSScriptRoot)
if (Test-Path 'package-lock.json') {
  & npm ci
} else {
  & npm install
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }

& npx playwright install chromium
if ($LASTEXITCODE -ne 0) { throw 'Chromium installation failed.' }
& npm run doctor
if ($LASTEXITCODE -ne 0) { throw 'Browser doctor failed.' }
& npm test
if ($LASTEXITCODE -ne 0) { throw 'Playwright smoke tests failed.' }
Write-Host 'SETUP_PASS: Playwright + Chromium installed and smoke tests passed.' -ForegroundColor Green
