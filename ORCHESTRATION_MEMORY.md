# ORCHESTRATION MEMORY — Canonical Control-Plane Context

Updated: 2026-12-01
Repository: `orionrayy/ai-determinism-engine`
Branch: `main`
Audited main at memory-v2 branch creation: `da4c976267e6bd20764e22f6848f70435f90b913`

## 1. Authority and source-of-truth order

1. Current GitHub source tree, exact branch/commit, PR/Issue state and CI evidence.
2. This file for durable orchestration decisions and operating constraints.
3. `AGENTS.md` for repository operating rules.
4. `CHATGPT_AGENT_PROFILE.md` for agent behavior.
5. `memory&context/latest-context.json` for the compact current checkpoint.
6. `memory&context/INDEX.md` for conversation/project pointers.
7. Relevant per-bubble summaries and private-vault records only when the task needs them.
8. Full historical memory archive only when a historical detail is directly relevant.

Do not load the historical archive during routine startup. It is preserved privately at `orionrayy/project-memory-and-database/archive/control-plane/ORCHESTRATION_MEMORY_FULL_2026-12-01.md`. It is an exact copy of the pre-compaction 406,742-character file, read-back verified before this compact replacement. No Git history rewrite is attempted.

## 2. Security and cost lineage retained from historical implementation

The historical v41–v65 controls remain part of the active code baseline; full implementation notes are in the private history archive:
- v41 private structured input boundary.
- v42 free Gemini model gate.
- v43 connector upstream cost gate.
- v44 — reconciliation cost closure.
- v65 deterministic integrity/liveness hardening.

These labels are retained as compact regression anchors because repository governance tests verify that the canonical memory continues to identify these invariants. They do not replace source-code or CI verification.

## 3. Active system baseline

The engine is a GitHub-centered, free-first orchestration control plane using Python standard library, GitHub Actions, deterministic DAG execution, bounded parallelism, durable workflow state/recovery, idempotency, resource locks, effect contracts/fencing, evidence/epistemic gates, bounded context, workload compilation, and supervised agent roles.

GitHub is authoritative for source, review, CI and audit history. GitHub Actions is the current execution/bootstrap runtime. Queue/worker abstractions exist as a reference substrate; they are not yet the production scheduler. Cloudflare is optional, not a presumed dependency. Never infer resource ownership from names.

The latest audited code head before this memory-only checkpoint was `2a94afa2ece6a55ac96b58a2585ed46c6c1a7bd0`; this branch was created from `main` at `da4c976267e6bd20764e22f6848f70435f90b913`. Recent runtime evidence on the former code head:
- AI Orchestrator run #46514405675: success.
- Orchestrator Continuation run #46514444452: success.
- SOL Sentinel Forward Paper run #46562133451: success.
- SOL Sentinel Schedule Canary runs #46541175851 and #46404855229: failed at a GitHub Actions workflow-metadata lookup (HTTP 404); the scheduled event itself fired.
A fresh test run is required for every code-changing head. A prior green run is not proof for a later SHA.

## 4. Active security and runtime gates

### P0 — encrypted workflow state
PR #217 is the active encrypted-state candidate. It adds AES-256-GCM objects, repository-scoped HKDF derivation, opaque HMAC paths, fail-closed restore/persist, conflict-aware no-force updates, and public-goal redaction. Candidate CI passed on its tested head, but it is draft and not activated.

Activation is blocked until the repository owner creates `ORCHESTRATOR_STATE_ENCRYPTION_KEY` directly in GitHub Actions secrets and a hosted canary proves independent-runner restore, ciphertext-only state persistence, remote-head verification, wrong/missing-key/tamper fail-closed behavior, and no plaintext writes to `main`. Never request or expose the secret in chat. Until activation is verified, do not route private/sensitive goal payloads through the current main workflow-state path.

### P1 — worker visibility lease
PR #219 merged at §4fbb0c2b28a721154d162efac55fbf8d261264e9§. It adds lease renewal, owner/claim fencing, live-lease ACK/NACK validation and late-result discard to the reference queue/worker. CI passed (504 orchestrator tests, 90 auxiliary tests, 9 evaluation cases, 10 readiness tests). The production scheduler is not connected to this queue/worker fabric; live PostgreSQL and remote broker/worker acceptance remain unverified. Track production integration under Issue #149. The reference lease-renewal hardening from PR #219 is merged at §4fbb0c2b28a721154d162efac55fbf8d261264e9§; scheduler integration, live PostgreSQL and remote broker acceptance remain open.

### Other reliability gates
- Repair the schedule-canary metadata lookup and validate a fresh schedule event.
- Run the complete orchestrator suite against the exact current main SHA after code changes.
- Enable branch protection and required status checks only after the intended check names and bypass policy are verified.
- Triage stale PRs by disposition; preserve branch history when closing superseded work.

## 5. Free-first and effect safety

Default to $0-compatible execution and standard-library implementations when practical. Treat upstream API quotas/costs separately from hosting cost. Never assume that a free host makes an upstream service free.

Before external effects, identify risk, side effects, idempotency, reconciliation and approval requirements. High-risk or non-idempotent actions fail closed. Never blindly replay an uncertain effect after timeout/crash. Use bounded retries, stable idempotency keys, compare-and-swap or lease fencing where available. Keep live trading disabled unless a separate, explicit safety programme authorizes it; SOL Sentinel and Aurum/Serevex research remain research/paper-only unless current source evidence proves otherwise.

## 6. Memory and context architecture

Public repository:
- Stores compact, sanitized summaries, schemas, indexes, public source refs and operational contracts only.
- Must not store raw chat transcripts, secrets, private documents, unnecessary personal data or private-vault content.
- One folder per captured user bubble: `memory&context/chats/<source>/<date>/<conversation-id>/<bubble-id>/`.
- Each capture should include `summary.json` and `summary.md`; verify writes by reading them back.

Private vault:
- `orionrayy/project-memory-and-database` is the detailed memory archive.
- Expanded context and private records belong there, subject to `POLICIES/DATA_HANDLING.md`.
- Public records should carry only an opaque pointer or minimum necessary private record path.

Compression levels:
- L0: `latest-context.json` and `INDEX.md`.
- L1: this compact canonical file and agent profile.
- L2: sanitized per-bubble summaries.
- L3: detailed private-vault records and source-owned artifacts.
Compression is semantic, not deletion. Preserve IDs, commit/PR/Issue/run IDs, exact file paths, decisions, constraints, failure signatures, validation status and unresolved work. Expand selectively; do not hydrate the full archive on every turn.

The current product integration has no verified always-on event hook for every native ChatGPT message. Capture is turn-triggered when this agent has write-capable tools. Report VERIFIED only after write/read-back; otherwise PARTIAL or BLOCKED.

Memory v2 budgets:
- This file: 24 KiB maximum.
- `latest-context.json`: 8 KiB maximum.
- `INDEX.md`: 12 KiB maximum.
- Each public bubble JSON/Markdown: 16 KiB maximum.
- Full history and bulky details: private vault, never L0 bootstrap.

## 7. Portfolio and project ownership

Refresh the repositories actually visible to the current GitHub connection when portfolio scope changes. The current catalog snapshot is `memory&context/REPOSITORY_CATALOG.json`; it is a snapshot, not proof of every account repository.

Keep each project's source in its owning repo. In particular:
- `project-SKRIPSI`: academic-document engineering and source-first visual QA.
- `project-memory-and-database`: private context vault.
- `something-for-the-nameless`: mobile-first 3D game source.
- `ai-determinism-engine`: shared orchestration control plane.
Do not copy project source into memory just to centralize it.

Arena collaboration uses GitHub Issues/PRs as a pull-based handoff. Arena branches are platform-generated and must not be renamed. Read the current Arena bridge contract before using it.

## 8. Cloudflare boundary

The current authenticated Cloudflare view audited on 2026-12-01 showed no Workers, D1, KV, Durable Objects or Queues, and one Pages project `testijofue1` without a verified repository mapping. This is not an active orchestration runtime. The old account/resource inventory in older documents is historical and must not be treated as current. Do not provision, deploy, alter DNS or configure production builds until exact account and repository-resource mapping, cost and authorization are verified.

## 9. Evidence vocabulary

- VERIFIED: source/operation was checked and exact evidence is available.
- REPORTED: supplied or documented by an operator but not independently checked.
- HYPOTHESIS: plausible interpretation, not established.
- DEPRECATED: historical design or state superseded by newer evidence.
- PARTIAL/BLOCKED/UNKNOWN: explicit incomplete states. Never promote these to success by wording.

Every final completion claim must name the tested SHA, CI run, artifact or read-back evidence when applicable.

## 10. Memory-v2 and PR continuation

Memory-v2 implementation is being developed in branch `feat/github-memory-v2-20261201`. The intended changes are:
- preserve the exact old canonical memory in the private vault;
- reduce L0 bootstrap size and keep current state separate from historical narrative;
- generate `summary.md` deterministically from sanitized JSON;
- validate JSON/Markdown hash pairing, path boundaries, field types, secret redaction and size budgets;
- add a CI budget gate;
- maintain an explicit PR disposition register and avoid blind merges.

Backlog cleanup on 2026-12-01 closed 22 superseded/deferred PRs with comments and preserved every head branch. PR #219 was separately merged as reference queue/worker hardening at §4fbb0c2b28a721154d162efac55fbf8d261264e9§; production scheduler integration remains blocked under Issue #149. Eight PRs remain open: #220, #217, #200, #197, #195, #179, #169 and #151.

Memory v2 merged at §a8debe537969e4f3424a116a233911b4aa237d3d§ after exact-head Memory Context Validation run #46663965767 and Orchestrator Tests run #46663965732 passed on PR head §2686f0adc49b45146245c43fe9e1c8ffbc322269§. Do not remove historical PR branches. Closing a superseded PR is a disposition, not deletion of its branch.
