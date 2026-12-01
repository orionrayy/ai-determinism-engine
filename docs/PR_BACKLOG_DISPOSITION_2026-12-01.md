# Open PR Disposition Register — 2026-12-01

Repository: `orionrayy/ai-determinism-engine`
Snapshot main: `da4c976267e6bd20764e22f6848f70435f90b913`
Initial open PR count: 30. As of this update, 22 superseded/deferred PRs are closed with disposition comments and their source branches remain intact. PR #219 was separately merged as reference-only queue/worker hardening; production dispatch remains blocked under Issue #149. Seven PRs remain open. No superseded PR was merged by the cleanup.

## Active candidates / keep open with explicit gates

| PR | Disposition | Why |
|---:|---|---|
| #217 | KEEP DRAFT — P0 | Encrypted state CI-green; owner-managed Actions secret and hosted ciphertext-only canary are mandatory before merge/activation. |
| #219 | KEEP DRAFT — P1 | Lease-renewal reference implementation CI-green; production scheduler integration and live PostgreSQL/remote broker proof remain open. |
| #200 | KEEP DRAFT — security review | Robin OSINT is high-risk, external-requesting and non-retryable. Review adapter boundaries, Docker isolation, upstream pin, and exact conflict resolution before merge. |
| #197 | KEEP DRAFT — evidence gate | Read-only MAGICUSDT research only; current exchange metadata/live-data behavior and exact-main rebase are not verified. No trade capability. |
| #195 | KEEP — historical doc review | Economic viability audit is useful as a dated research artifact; rebase/document-only isolation and current-main consistency must be checked. |
| #179 | KEEP — incomplete corpus gate | Hallmark corpus has 11 eligible items against a 500-item target; no blind human benchmark or output visual QA. CI success is not quality evidence. |
| #169 | KEEP DRAFT — test gate | Free-first opportunity radar tests have not been hosted-validated; issue relevance and result ranking still require review. |
| #151 | KEEP DRAFT — architecture review | Portable runtime contracts/capacity model are not in main; compare with current enterprise_runtime before any transplant. |
| #163 | DEFER / CLOSE after documentation | Cloudflare watchdog has no verified repository/resource mapping. The observed canary defect is a GitHub Actions metadata HTTP 404, not proof of a missing Cloudflare worker. |

## Closed with disposition comments — branch history preserved

The following 22 PRs were closed unmerged. No source branch was deleted:
- Android/local-only Playwright foundation: #199.
- Initial SOL Sentinel scaffold: #176.
- Stacked Aurum/Serevex research experiments: #174, #173, #172, #171, #170, #168, #167, #166, #165, #164.
- Duplicate enterprise architecture RFCs: #150, #148.
- Superseded core orchestration stacks: #141, #138, #136, #135, #134, #127, #126.
- Cloudflare schedule watchdog: #163 (resource mapping is not verified; the current observed canary failure is in GitHub Actions metadata lookup).

## Remaining open candidates — nine total

| PR | Status | Next gate |
|---:|---|---|
| #220 | Draft; exact-head Memory Context Validation + Orchestrator Tests passed at head 57ecd3d | Re-run after latest hardening commits, verify all read-backs, then merge |
| #219 | MERGED reference-only lease hardening | Production scheduler/queue integration and remote PostgreSQL/broker acceptance remain under Issue #149 |
| #217 | Draft; CI-green encrypted-state candidate | Owner-managed Actions secret + hosted ciphertext-only canary |
| #200 | Draft; high-risk optional OSINT | Security review, rebase/conflict resolution and exact-head checks |
| #197 | Draft; read-only financial research | Rebase and validate current exchange metadata; keep NO_TRADE |
| #195 | Draft historical economic audit | Rebase/doc-only review; do not treat old snapshot as current state |
| #179 | Open; Hallmark corpus | Increase eligible corpus and add blind human/output benchmark evidence |
| #169 | Draft opportunity radar | Hosted tests and ranking review |
| #151 | Draft architecture/runtime contracts | Compare with current enterprise runtime and load/failure acceptance |

## Merged work — post-merge gates

| PR | Merge commit | Scope | Remaining gate |
|---:|---|---|---|
| #219 | `4fbb0c2b28a721154d162efac55fbf8d261264e9` | Lease renewal, stale-claim fencing and late-result discard in the reusable reference queue/worker | Issue #149: production scheduler, live PostgreSQL and remote broker acceptance |
| #220 | `a8debe537969e4f3424a116a233911b4aa237d3d` | Memory v2 compaction, deterministic JSON/Markdown pairing, legacy compatibility, symlink protection and size-budget CI | Keep current L0 budgets and compatibility tests green on future changes |

## Close as superseded / preserve branch

| PRs | Disposition reason |
|---|---|
| #199 | Local Playwright MCP bootstrap is not a remote browser service and is not aligned with the current Android-only operation model; main already has a limited remote Wokwi inspection workflow. Preserve branch for future adapter extraction. |
| #176 | Initial SOL Sentinel scaffold is superseded by newer current-main implementation. Preserve branch as provenance. |
| #174, #173, #172, #171, #170, #168, #167, #166, #165, #164 | Stacked Aurum/Serevex experiments from October. Their evidence retains NO_TRADE / inconclusive / source-provenance blockers; do not merge the research chain into production orchestration. Preserve branches and benchmark artifacts. |
| #150, #148 | Duplicate/earlier enterprise architecture RFCs superseded by later #151 candidate and current runtime-contract direction. Preserve branches. |
| #141, #138, #136, #135, #134, #127, #126 | Older v68–v78 orchestration branches superseded by current v79+ main baseline and later remediation. Preserve branches. |

## Review rules
1. Leave P0/P1 and high-risk candidates draft until their explicit acceptance gates pass.
2. For each close, post a concise reason and retain branch/artifacts.
3. Never force-push or delete source branches as part of backlog cleanup.
4. Never close a research candidate merely because its result is negative; retain the evidence.
5. Recheck all PRs against the current main SHA after each merge or close operation.
6. Separate mergeable documentation/history from runtime code; do not silently transplant old memory appends into canonical memory.
