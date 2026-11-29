# Operations runbook

Lifecycle: preflight -> dependency install -> browser install -> doctor -> test -> inspect evidence -> approve any external side effect.

## Status vocabulary
- PREFLIGHT_PASS: Node runtime is within the supported range.
- DOCTOR_PASS: Chromium launched and an accessible UI interaction succeeded.
- SETUP_PASS: dependencies, browser, doctor and smoke tests all succeeded.
- VERIFY_PASS: subsequent doctor and smoke tests passed.
- BLOCKED: prerequisite or safety condition is missing.
- FAIL: a check ran but failed its assertion.

## Failure handling
1. Preserve the first failing log and trace.
2. Re-run only the failing test once in debug mode.
3. Inspect locators and screenshots; do not increase timeouts as the first response.
4. Correct the root cause, then run the failing test and full suite.
5. Record Node/browser versions, OS build, command and result.

## Acceptance checklist
- [ ] Correct hostname/environment verified.
- [ ] Isolated browser context confirmed.
- [ ] Page identity and expected state verified before actions.
- [ ] Locators use accessible roles/labels or stable test IDs.
- [ ] Each state-changing action has a postcondition assertion.
- [ ] Unexpected navigation, dialogs, console errors and failed requests inspected.
- [ ] Destructive/external side effects gated by human approval.
- [ ] Screenshots/traces/logs reviewed for sensitive data.
- [ ] Regression suite passes after changes.

## Wokwi extension point
Use Playwright to navigate and inspect the Wokwi UI when needed. Prefer Wokwi's own CLI/MCP for simulator control, serial output and virtual hardware. Browser UI success alone does not prove embedded firmware behaves correctly.
