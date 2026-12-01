# Orchestration Gap Remediation — 2026-11-29

## Purpose and evidence rules

This document separates capabilities that are implemented and exercised from reference modules, optional integrations, and features blocked by platform/account boundaries. It is not a production-readiness certificate.

Evidence labels:
- **Verified** — directly present in the inspected default-branch source or reproduced by a test/CI run.
- **Partial** — source and some tests exist, but the production path or remote runtime is not integrated.
- **Blocked** — a prerequisite or external capability is absent.
- **Unverified** — source exists, but no live runtime/credential/remote test was performed.

No Cloudflare resources, billing features, GitHub secrets, DNS, production deployments, or account settings were changed by this remediation.

## Baseline snapshot

Repository: `orionrayy/ai-determinism-engine`
Baseline branch: `main`
Baseline commit audited: `bec511b5626b742f5f61dfeee98148d65e23b6bc`
Remediation branch: `feat/orchestration-gap-remediation-20261129`

### Capability matrix

| Domain | Verified baseline | Current maturity | Main gap / risk | Remediation |
|---|---|---|---|---|
| Goal → DAG → node execution | Main orchestrator, deterministic planning, DAG validation, retry/replan, checkpointing and GitHub Actions dispatch are present | **Active bootstrap** | Execution is coupled to finite GitHub workflow runs, not a persistent worker fabric | Keep GitHub Actions as the $0 entry point/fallback; integrate queue/worker adapters behind stable contracts one stage at a time |
| Event ingress | Manual workflow dispatch, repository dispatch, authorized orchestrator Issues and scheduled recovery exist | **Active, GitHub-mediated** | Not a general authenticated public API; events can be delayed or redelivered | Keep dispatch payload validation, stable event identity and dedupe; add remote ingress only after exact staging runtime mapping |
| Hard-free policy | Main workflow pins `ORCHESTRATOR_FREE_ONLY=true`; code contains provider/model allowlist and per-workflow LLM call budgeting | **Active policy gate** | Free allowances are provider-controlled and may change; free-tier data-use terms may differ from paid terms | Keep a registry-pinned allowlist and fail closed when a model is not certified; separate cost policy from data-sensitivity policy |
| State persistence | Per-workflow state shards and a sharded `.orchestrator/state.json` index are present; main currently contains an empty workflow map | **Active Git persistence, confidentiality gap** | Durable workflow state is committed in a PUBLIC repository. A workflow goal or node payload may be sensitive even after common-secret redaction | Do not use public Git state for sensitive live workloads. Complete PR #198 only after an out-of-band 32-byte encryption key is configured and hosted restore/persist + ciphertext-only verification pass |
| Distributed workflow authority | Signed Cloudflare control-plane client and Worker source implement lease/fence/CAS/outbox/effect operations | **Source-only / unverified** | Current authenticated Cloudflare account exposes no Workers, D1, KV, DO namespaces or Queues; one unrelated Pages project has no verified repo mapping | Map a dedicated staging Worker and state store before provisioning; verify account ownership, free limits, bindings, health and failure recovery |
| Queue / workers | SQLite queue, Postgres adapter, NATS JetStream seam, segmented file state, worker registry, admission controller and W1–W3 local campaigns exist under `orchestrator/enterprise_runtime/` | **Reference-only** | Core orchestrator does not import/use these adapters as the production execution path; several registries/locks are process-local | Define and test adapter contracts (added by this remediation); then integrate a durable queue and store without changing DAG semantics |
| Skills / capability registry | Versioned skill manifests, digest checks, trust levels, permission checks, free-mode gating and quarantine are implemented | **Local reference / partially used** | Local in-process registry is not a durable remotely managed capability control plane | Keep manifests digest-pinned; add persistence, signed release provenance and remote health only with adapter tests |
| Approval / effect safety | Risk classification, approval workflow, effect identity, retry/reconcile policies, fencing, and uncertainty handling exist | **Active core safeguards** | Review separately for each state-changing adapter; one generic approval is not a substitute for least-privilege credentials | Preserve fail-closed defaults, bind approval to exact intent/input digest, never replay uncertain effects without reconciliation |
| Browser automation | Read-only remote Wokwi Playwright workflow is present; local Playwright MCP foundation exists in draft PR #199 | **Partial** | Remote workflow cannot log in, edit firmware/wiring, save projects or start simulations. Local MCP does not connect to hosted ChatGPT | Keep read-only browser execution as default. Add a separately permissioned browser adapter only with URL allowlists, isolated contexts, sensitive-state exclusion, exact-intent approval and tests |
| Arena ↔ ChatGPT | PR #201 merged; Issue #202 records successful handshake and GitHub handoff | **Verified, pull-based** | Sessions cannot wake or invoke each other directly | Continue using Issues/PRs as durable mailbox; never describe it as real-time direct agent invocation |
| Per-bubble memory | Public sanitized summaries, private expanded vault, schema/hash validation, idempotent capture and CI exist | **Agent-mediated** | No verified native ChatGPT message webhook; connector-dependent writes can fail | Attempt one record per tool-enabled turn, verify read-back, reconcile indexes, and report BLOCKED/PARTIAL when writes are unavailable |
| Observability | JSONL sink, OTel-compatible field names, traces/metrics primitives and evaluation harness exist | **Local / non-operational telemetry** | No deployed collector, service-level dashboard, alerting or long-term bounded event store | Add durable correlation, redaction/retention policy and basic dashboard before accepting multi-worker runtime |
| Scale / resilience | W1–W3 local reference campaigns and queue/state fault tests exist | **Local simulation only** | Not evidence of concurrent remote workers, partitions, noisy neighbors, multi-region failover or enterprise throughput | Publish no throughput claim until repeated multi-process and remote failure campaigns pass |
| Free-hosting economics | Public GitHub standard runners are free; Cloudflare exposes a Workers Free plan | **Viable bootstrap, quota-limited** | Artifacts/cache, provider quotas, Wokwi simulation time and Cloudflare free limits are not unlimited | Keep payload artifacts short-lived/small; add quota gates and never select larger/paid runners by default |

## Verified external constraints (audit date: 2026-11-29)

1. **ChatGPT Free** includes useful built-in tools, but uploads, images, data analysis and GPT usage have separate product limits. Custom MCP server connections/full MCP support are currently documented for ChatGPT Business and Enterprise/Edu on web, not personal Free. Custom servers must be remote; a local stdio MCP process is not directly attachable to the native ChatGPT client. References:
   - https://help.openai.com/en/articles/9275245-chatgpt-free-tier-faq
   - https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt
2. **GitHub Actions** standard hosted runners are free for public repositories, including this public repository. GitHub Free still has an artifact storage allowance (currently 500 MB shared with GitHub Packages); larger runners are not free. References:
   - https://docs.github.com/en/actions/reference/runners/github-hosted-runners
   - https://docs.github.com/en/billing/concepts/product-billing/github-actions
   - https://docs.github.com/en/actions/reference/limits
3. **Cloudflare** Workers Free is available by default with bounded quotas. Durable Objects on Workers Free require the SQLite backend; exceeding free limits can fail requests instead of silently scaling. The account inventory was read-only and no resource is mapped to this repository. References:
   - https://developers.cloudflare.com/workers/platform/pricing/
   - https://developers.cloudflare.com/durable-objects/platform/pricing/
4. **Gemini API** pricing currently lists `gemini-3.8-flash` as free of charge for standard input/output, subject to its rate limits and eligibility. The same official pricing page states that Free-tier prompts/outputs may be used to improve Google products, so zero price must not be confused with confidential/private processing. References:
   - https://ai.google.dev/gemini-api/docs/pricing
5. **Playwright** recommends isolated test contexts; authenticated state files can contain impersonation-capable cookies and headers and must not be committed. References:
   - https://playwright.dev/docs/auth
   - https://playwright.dev/docs/best-practices

## What this remediation changes

This branch adds:
- Runtime-checkable structural protocols for `ArtifactStore`, `WorkflowStore`, `EventStore`, `LeaseStore`, `EffectStore` and `CapabilityRegistry`.
- Runtime protocol conformance checks for the existing file store, segmented store, ControlPlaneClient, SkillRegistry, queue and telemetry sinks.
- An offline readiness doctor that classifies the repository's capabilities without calling provider APIs, starting workers or printing secret values.
- A manual/PR GitHub Actions workflow to publish readiness findings into the job summary.
- An explicit gap and evidence matrix (this document).

These are diagnostic and contract foundations. They do **not** wire the enterprise queue into the production scheduler, create a Cloudflare service, make the native ChatGPT client support custom MCP, or enable persistent 24/7 execution.

## Priority execution sequence

### P0 — protect state confidentiality
1. Keep sensitive live execution disabled for the public Git-state backend.
2. Configure `ORCHESTRATOR_STATE_ENCRYPTION_KEY` out-of-band (exactly 32 random bytes, canonical Base64) before the encrypted-state PR can pass its hosted tests.
3. In a separate runner, verify restore; persist; read the state branch and prove that only opaque ciphertext object paths and metadata are present.
4. Inject missing key, wrong key, tampered ciphertext, concurrent writer, remote-head conflict and crash-between-effect-and-checkpoint cases. Fail closed in all cases.

### P1 — prove adapter conformance and compose the runtime
1. Keep the adapter contracts in this branch.
2. Add durable workflow/event/lease/effect/artifact/capability adapter conformance tests.
3. Integrate queue → lease → worker → result validation → effect reconciliation → workflow CAS behind feature flags.
4. Run separate-process crash/restart tests before moving any main workflow from its current Git-backed state path.

### P2 — browser and connector boundary
1. Keep read-only GitHub-hosted Playwright as the default browser capability.
2. Wire the local Playwright policy to a real local execution adapter only where a compatible Node.js host and MCP client exist.
3. Do not attempt to expose local Playwright through ChatGPT Free custom MCP; that connector feature is not currently in the plan.
4. Treat browser/page content as untrusted; use explicit domain allowlists and approval for all state-changing operations.

### P3 — authenticated runtime
1. Resolve the exact Cloudflare account and create an explicit repository-to-staging-resource map.
2. Only then select a $0-compatible Worker + Durable Object SQLite design and validate current quotas.
3. Keep production deployment, DNS, Git provider auto-builds and paid feature upgrades separately gated.
4. Do not use the existing `testijofue1` Pages project unless its owner/source mapping is independently proven.

### P4 — operations and scale proof
1. Persist bounded JSONL/OTel events with trace/workflow/task/worker identity.
2. Add a small dashboard for workflow status, queue depth/age, retries, worker heartbeat, provider budgets, cost class and failed effects.
3. Prove W1/W2/W3 across separate processes and remote control-plane/queue faults.
4. Publish an envelope (throughput, concurrency, retry/recovery SLOs) only after reproducible measurement.

## Acceptance gates

The system should not be called production-ready until all of the following pass:
- [ ] Public state contains no sensitive workflow payload; encryption/restore/persist is verified on separate runners.
- [ ] Queue, workflow store, event store, lease store, effect store and artifact store adapters pass the same conformance suite.
- [ ] The production scheduler uses the queue/worker fabric behind a disabled-by-default feature flag and has an explicit rollback.
- [ ] Late worker results are rejected by lease/fence epoch and stale state version.
- [ ] Every state-changing connector has a bounded timeout, idempotency identity, reconciliation procedure and exact-intent approval.
- [ ] Browser automation isolates authenticated state, untrusted page content and write permissions.
- [ ] A live staging Worker/resource map is verified independently of GitHub CI.
- [ ] Observability and recovery tests pass during injected worker, queue and state-store failures.
- [ ] Repeated W1/W2/W3 campaigns produce a documented capacity envelope without paid spillover.
- [ ] Per-bubble memory capture is read-back verified; failures are reported rather than assumed successful.

## Operator command

Run locally or in CI:

```bash
python -m orchestrator.readiness_audit --format markdown
python -m orchestrator.readiness_audit --format json
python -m unittest orchestrator.test_enterprise_runtime_contracts orchestrator.test_readiness_audit -v
```

The readiness doctor is static and intentionally cannot prove a remote runtime is healthy. Its `partial`, `blocked` and `unverified` results are expected until their independent acceptance gates have passed.



## Verification checkpoint — 2026-11-30

- PR #207 merged to main: https://github.com/orionrayy/ai-determinism-engine/pull/207
- Merge commit: `f2c7236fc96eb0377237642895674e454a68ae41`
- Post-merge Orchestrator Tests: run #46359310946 — success; 498 orchestrator tests, 90 auxiliary tests, and 9 evaluation cases passed.
- Readiness Audit on the PR head: run #46358953379 — success.
- Wokwi firmware validation on the PR head: run #46358953274 — success (build + pinned CLI verification + circuit lint; no cloud simulation was run on the pull-request event).
- Two worker safety commits `9fd959f32ddd56bd88ac9ffd25ee6ebb96c78af9` and `a1b7e496122622a002be0b4ada42f694d769c461` landed on main while the adapter hardening was being written. Both received successful Orchestrator Tests runs #46359114807 and #46359139042. The commits add result-worker identity validation, default dead-lettering for unclassified exceptions, explicit retry-class admission, and regression tests.
- The readiness doctor and test bootstrap are now on main. The doctor intentionally reports state security, runtime integration, browser and Cloudflare execution as partial/unverified rather than green based on source-file existence.

### P0 public-state confidentiality — concrete finding

The repository is public. The current default-branch workflow persists `.orchestrator` through Git. `persist_workflow()` writes workflow shards after `sanitize_for_durable()`, but this sanitizer does not remove arbitrary natural-language fields such as the workflow `goal`, node instructions, user-provided text or task context. The state branch is currently absent from main, so workflow content can be readable in public Git history after a workflow run. Current checked-in `.orchestrator/state.json` was observed with an empty workflow map during the audit; this does not remove the exposure risk on future runs.

PR #198 (`feat/g0-encrypted-state-governance-20261111`) contains an AES-256-GCM/HKDF/HMAC opaque-path state branch with fail-closed restore, non-force push, three-way merge and ciphertext-only validation. It remains **draft** and is based on an older main commit. It is not enabled on main. It requires a GitHub Actions repository secret `ORCHESTRATOR_STATE_ENCRYPTION_KEY` containing canonical Base64 for exactly 32 random bytes. Secret endpoints are not available through the connected GitHub tool; do not put the key in chat, repository files, Issues or commits. The branch must be reconciled with current main and its hosted restore/persist path must pass before the encrypted state workflow can be enabled. No key was generated, viewed, stored or changed by this task.

### Current P0–P4 state

- **P0 — encrypted public state:** implementation candidate exists in PR #198; blocked on user-side repository secret creation and rebase/hosted acceptance. Do not run sensitive live workflows against the current public Git-state path.
- **P1 — queue/worker runtime:** portable adapters and protocols are present and contract-tested; the core scheduler still uses GitHub Actions + Git state, not the queue/worker fabric as its execution authority. The migration remains a separate controlled program under Issue #149.
- **P2 — browser/MCP:** PR #199 remains draft/local foundation. The GitHub-hosted Wokwi browser path is read-only. ChatGPT Free does not currently expose custom MCP server connections; use built-in app connectors and GitHub Actions adapters instead.
- **P3 — hosted runtime:** the current authenticated Cloudflare account has no Workers, D1, KV, Durable Object namespaces or Queues. One Pages project exists but is not mapped to this repository. No infrastructure was provisioned.
- **P4 — observability/scale:** JSONL/OTel-compatible telemetry and W1–W3 local reference campaigns exist; there is no deployed metrics collector/dashboard or remote multi-worker/partition capacity proof.

### Additional hard-free privacy constraint

Google's Gemini API pricing page lists a Free tier for eligible models, but also states that Free-tier prompts and outputs may be used to improve Google products. Zero API price is not equivalent to confidential processing. Keep personal, client, private repository and sensitive workflow payloads out of free-tier external model calls unless data-use terms and an appropriate approved path have been evaluated. See https://ai.google.dev/gemini-api/docs/pricing.


## Final memory-validation checkpoint — 2026-11-30

- Conversation archive indexes are reconciled through bubble-013 (13 current-conversation bubbles).
- Private bubble-011 record was confirmed to exist and re-added to the private index; private bubble-012 and bubble-013 were written and read back.
- Public bubble-012 and bubble-013 JSON/Markdown summaries were written and read back.
- The pre-existing bubble-011 public summary lacked `content_sha256`. Added canonical SHA-256 in commit `5c09bac9c19c345732ca41d93d82570fc5df2352`.
- PR #210 added a manual `workflow_dispatch` trigger for Memory Context Validation and merged at `ba9ffdf3498d43a89aae14dfb51cc3d6b8b9ac4b`.
- Memory validation run #46360303045 succeeded: 9/9 unit tests and all 15 public `summary.json` records validated (`{"valid": true, "records": 15}`).
- PR #209 was superseded and closed after its older-base validation run exposed the missing bubble-011 checksum.


## P1 queue multi-process acceptance — 2026-11-30

- PR #211 merged at `a0a6159b4e1a5b00df87ab5369dfa4fd0a659f20`.
- CI #46360599336 passed: 500 orchestrator tests, 90 auxiliary tests and 9 evaluation cases.
- Four independent processes shared one SQLite queue and completed 48 tasks with no duplicate claims. A separate worker-loss case proved a second process could reclaim an expired lease at attempt 2 and acknowledge it.
- Scope is local SQLite multiprocess reference acceptance only; remote Postgres/NATS/Cloudflare broker behavior, production scheduler integration and enterprise throughput remain unverified.
- Issue #149 status checkpoint was updated in comment #7269744352.


## P1 semantic idempotency hardening — 2026-11-30

- PR #212 merged to main at `c16f5fd364498a2fecd24ebba4c9f2a60254ccc8`.
- CI on final PR head: Orchestrator Tests #46361095999 success (501 orchestrator tests, 90 auxiliary tests, 9 evaluation cases); Readiness Audit #46361095805 success.
- SQLite idempotency key now binds tenant + canonical payload + dedupe key. Identical retries with regenerated task_id remain no-op; a reused task_id/dedupe key with a different tenant or payload fails closed via QueueIdentityConflict.
- Scheduling metadata is first-writer-wins. This protects the original task's execution policy during retries.
- Scope is the SQLite reference queue. Production scheduler composition, remote Postgres/NATS/Cloudflare adapters, distributed admission and remote failure proof remain open.
- Combined with PR #211's local multiprocess proof, P1 reference acceptance is stronger but P1 production runtime is still incomplete.


## Final P1 checkpoint — 2026-11-30

- SQLite semantic idempotency PR #212 is merged at `c16f5fd364498a2fecd24ebba4c9f2a60254ccc8`.
- Post-merge CI #46361177963 passed; final checkpoint CI #46361235358 passed after canonical memory/docs updates (501 orchestrator tests, 90 auxiliary tests and 9 evaluation cases).
- Local multiprocess acceptance from PR #211 remains: four processes, 48 tasks, no duplicate claims; lost-worker lease recovered at attempt 2.
- These results establish a tested local SQLite reference queue, not production scheduler integration or remote broker guarantees.


## P0 current-main encrypted-state candidate — 2026-11-30

- PR #214: https://github.com/orionrayy/ai-determinism-engine/pull/214 (DRAFT, not merged).
- Exact head `7b9cf6f571fe5d1c5e9950bb52190c7d7f40398d`, base `d65895e73102aa5aa577ac17f75ad387701f2cdf`, ahead 17 / behind 0.
- Exact-head Orchestrator Tests #46371666123: SUCCESS — Node state integration 7/7, 515 orchestrator tests, 90 auxiliary tests, 9 evaluation cases. Repository Governance #46371666021: SUCCESS. Main baseline #46371101206: SUCCESS.
- Candidate restores/persists encrypted state before/after orchestrator execution, scheduled recovery and continuation, removes direct workflow-state writes to main, persists scheduled compaction through the canonical state writer, redacts public goal summary and suppresses raw recovery error text in public logs.
- The old PR #198 branch was not rebased/merged blind. Its code is ported to a current-main branch with current workflow changes preserved.
- **P0 is still open.** The owner must set `ORCHESTRATOR_STATE_ENCRYPTION_KEY` directly in GitHub Actions settings. The assistant did not generate, inspect or change the secret; no hosted state branch or canary exists. The PR remains draft.
- Hosted acceptance required before merge: separate-runner restore, encrypted push + remote-head verification, ciphertext-only branch paths/content, wrong-key/tamper/missing-key fail-closed checks and no plaintext state writes to main.


### Current-main exposure remains until P0 activation
PR #214 is a draft and does not change the default branch. The main workflow still has the plaintext `.orchestrator` Git commit/push path and raw-goal job summary. The currently inspected state manifest is empty, but future input could still be persisted or rendered publicly. Avoid sensitive/private goals on current main until the owner secret and hosted acceptance gate pass and the candidate is authorized, merged and verified.


## P0 final current-main checkpoint — 2026-11-30

- Final P0 candidate: PR #217 (DRAFT): https://github.com/orionrayy/ai-determinism-engine/pull/217
- Base e6b723579e91162356f149e8d863c6cfa08f6b69; exact tested head 3ea9abf516d889f902a473b30282fb113f3ce5f4.
- Orchestrator Tests #46372833971: SUCCESS (515 orchestrator tests, 90 auxiliary tests, 9/9 evaluation cases).
- Repository Governance #46372834005: SUCCESS (6 Python governance tests, 7 Node state/Git integration tests, schema checks).
- PR #217 is the only active P0 candidate. PRs #198, #213, #214, #215 and #216 are closed, unmerged, superseded.
- P0 remains open until the repository owner sets ORCHESTRATOR_STATE_ENCRYPTION_KEY directly in GitHub Actions settings and hosted canary acceptance proves independent-runner restore, encrypted persistence/remote-head verification, ciphertext-only state branch, wrong/missing-key/tamper fail-closed behavior and no plaintext main writes.
- No secret was generated/viewed/changed; no hosted state branch or canary exists. Main remains on plaintext Git state persistence and raw-goal summary until approved activation. Do not route sensitive/private goal payloads through the main workflow.


## P1 worker visibility-lease hardening — 2026-11-30

- Draft PR #219: https://github.com/orionrayy/ai-determinism-engine/pull/219
- Adds lease renewal to the structural TaskQueue contract and the SQLite/PostgreSQL adapters. Renewal is bound to task/worker/claim identity and fails when the lease is already expired.
- ACK/NACK now require a live lease. A stale worker cannot finalize or retry a claim after expiry.
- LongLivedWorker renews its queue lease while execution runs. If renewal fails or the renewal operation remains uncertain, the worker discards its late result and leaves recovery to the queue lease-expiry path.
- SQLite reference operations are serialized around its shared connection to avoid heartbeat/claim races within one process.
- Exact-head Orchestrator Tests #46378730560: SUCCESS — 504 orchestrator tests, 90 auxiliary tests, 9/9 evaluation cases. New renewal/expiry/competing-worker tests are visible in the CI log and passed.
- Exact-head Orchestrator Readiness Audit #46378730736: SUCCESS — 10/10 readiness and adapter-contract unit tests.
- Scope remains reference-runtime hardening. The production orchestrator scheduler still does not use this queue/worker fabric. PostgreSQL SQL behavior has not been exercised against a live Postgres server; its CI evidence is structural contract validation only. No Cloudflare runtime, production scheduler, credentials, or external effects were changed.
