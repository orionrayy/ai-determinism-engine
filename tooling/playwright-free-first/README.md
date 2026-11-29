# Playwright Free-First Toolkit

Local-first browser automation for Windows 11. The default runtime is Chromium on the user's own computer; normal browser interactions and tests do not use a metered browser-cloud service.

## Included
- Playwright Test pinned to 1.65.1.
- Chromium-only install to limit disk/RAM use.
- Indonesian locale and Asia/Jakarta timezone.
- One worker by default; local retries disabled so failures remain visible.
- CI uses one worker and one retry.
- Screenshot, video and trace on test failure.
- Four synthetic tests which need no external website or account.
- Windows PowerShell setup/verify scripts, doctor check, screenshot capture helper and operations/security docs.
- Optional official Playwright MCP pinned to @playwright/mcp 0.0.86.

## Requirements
- Windows 11, PowerShell 5.1+ or PowerShell 7+.
- Node.js 22.x-26.x; Node.js 24 LTS is recommended.
- npm bundled with Node.js.
- Internet only for the initial npm/browser download. Local tests thereafter run locally.

## Setup
Open PowerShell in this folder. Install Node.js 24 LTS from https://nodejs.org/en/download if needed. Then run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup.ps1
```

The script installs project-local dependencies, Chromium, runs the browser doctor and executes all synthetic tests. It does not install global npm packages.

## Verify and operate
```powershell
.\scripts\verify.ps1
npm test
npm run test:headed
npm run test:ui
npm run test:debug
npm run report
npm run capture -- https://example.com
npm run codegen -- https://example.com
```

Screenshots are placed under artifacts/. Test output and evidence are under test-results/ and playwright-report/.

## Real website rules
1. Start with read-only inspection. Verify host, page title, and expected account/environment.
2. Prefer accessible locators: getByRole, getByLabel, getByPlaceholder, or explicit test IDs.
3. Assert the visible postcondition after each material action.
4. Use isolated browser contexts for independent sessions.
5. Keep credentials and storage state outside Git.
6. Require human approval for payments, destructive changes, message sending, account changes, or publishing.
7. Review screenshots/traces before sharing because they may contain personal information.

## Optional Playwright MCP
The .vscode/mcp.json file configures the official server for compatible local MCP clients. Node.js 20+ is required by that release; this toolkit's Node 22+ baseline satisfies it. Restart the MCP host after opening the folder.

MCP is separate from Playwright Test. Test runs repeatable scripts/assertions; MCP exposes browser tools to a compatible agent. This config does not automatically connect your local browser to every ChatGPT chat or remote agent.

## Wokwi
Use Playwright for Wokwi web UI navigation/inspection when helpful. Prefer Wokwi CLI/MCP for simulation start/stop, virtual hardware, and Serial Monitor. A browser interaction is not proof of firmware correctness.

## Limits
A passing local smoke suite verifies only that this Chromium installation can launch and execute the included synthetic tests. It does not certify arbitrary websites, external accounts, Wokwi projects, or physical hardware.

## Remote Wokwi browser runner (Android control path)

A GitHub Actions workflow runs Chromium on a hosted Linux runner, so the Android device is only the control surface:

1. Open the repository on GitHub mobile.
2. Open Actions → Remote Wokwi Browser → Run workflow.
3. Enter a public Wokwi HTTPS URL (or keep the default homepage).
4. Open the resulting workflow run and download the `remote-wokwi-inspection` artifact.
5. Inspect `wokwi-page.png` and `inspection.json`.

The workflow is deliberately read-only. It does not sign in, save a project, edit code/wiring, or start a simulation. It only accepts HTTPS destinations on `wokwi.com` or its subdomains and blocks cross-domain top-level navigation. It creates short-lived, unauthenticated browser contexts; no browser cookies or login state are persisted.

The manual Run workflow control becomes available after this workflow is merged into the repository's default branch. Pull-request CI automatically tests the default Wokwi homepage before merge. The GitHub-hosted runner is ephemeral; each run installs its own local dependencies and Chromium, and retains the evidence artifact for 3 days.
