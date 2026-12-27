# ORCHESTRATION MEMORY — Canonical Control-Plane Context

Updated: 2026-12-27
Repository: `orionrayy/ai-determinism-engine`
Branch: `main`
Observed main before v25.187 memory checkpoint: `1ad0fa36b79ef8f5cbe389cdb70c9f4292ffcbf5`. The v25.187 checkpoint is recorded on a draft branch; source runtime is not merged into this repository.

## 1. Authority and source-of-truth order

1. Current GitHub source tree, exact branch/commit, PR/Issue state and CI evidence.
2. This file for durable orchestration decisions and operating constraints.
3. `AGENTS.md` for repository operating rules.
4. `CHATGPT_AGENT_PROFILE.md` for agent behavior.
5. `memory&context/latest-context.json` for compact current checkpoint.
6. `memory&context/INDEX.md` and project catalog when relevant.
7. Relevant per-bubble summaries and private-vault records only when the task needs them.
8. Full historical memory archive only for direct historical questions.

Do not load the historical archive during routine startup. It is preserved byte-for-byte in the private vault at `orionrayy/project-memory-and-database/archive/control-plane/ORCHESTRATION_MEMORY_FULL_2026-12-01.md`.

## 2. Security and cost lineage

Historical v41–v65 controls remain in the active code baseline. Their complete implementation notes are in the private history archive. Compact regression anchors: v41 private structured input boundary; v42 free Gemini model gate; v43 connector upstream cost gate; v44 — reconciliation cost closure; v65 deterministic integrity/liveness hardening. These anchors do not replace source-code or CI verification.

## 3. Active system baseline

The engine is a GitHub-centered, free-first orchestration control plane using Python standard library, GitHub Actions, deterministic DAG execution, bounded parallelism, durable workflow state/recovery, idempotency, resource locks, effect contracts/fencing, evidence/epistemic gates, bounded context, workload compilation and supervised agent roles.

GitHub is authoritative for source, review, CI and audit history. GitHub Actions is the current execution/bootstrap runtime. Queue/worker abstractions exist as a reference substrate; they are not yet the production scheduler. Cloudflare is optional, not a presumed dependency. Never infer resource ownership from names.

## 4. Active security and runtime gates

### P0 — encrypted workflow state

PR #217 is the encrypted-state candidate. It adds AES-256-GCM objects, repository-scoped HKDF derivation, opaque HMAC paths, fail-closed restore/persist, conflict-aware no-force updates and public-goal redaction.

Activation is blocked until the repository owner creates `ORCHESTRATOR_STATE_ENCRYPTION_KEY` directly in GitHub Actions secrets and a hosted canary proves independent-runner restore, ciphertext-only state persistence, remote-head verification, wrong/missing-key/tamper fail-closed behavior and no plaintext writes to `main`. Never request or expose the secret in chat. Until activation is verified, do not route private/sensitive goal payloads through the main workflow-state path.

### P1 — worker visibility lease

PR #219 merged at `4fbb0c2b28a721154d162efac55fbf8d261264e9`. It adds lease renewal, owner/claim fencing, live-lease ACK/NACK validation and late-result discard to the reference queue/worker. CI passed (504 orchestrator tests, 90 auxiliary tests, 9 evaluation cases, 10 readiness tests). Production scheduler integration, live PostgreSQL and remote broker/worker acceptance remain unverified. Track under Issue #149.

### Other reliability gates

- Schedule-canary HTTP 404 metadata lookup was removed by PR #228; a fresh post-merge natural schedule event remains unverified.
- Run the complete orchestrator suite against the exact current main SHA after code changes.
- Main branch protection remains disabled. Verify intended status-check names and bypass policy before enabling it.
- Close/rebase old PRs by explicit disposition; preserve branch history.

## 5. Free-first and effect safety

Default to $0-compatible execution and standard-library implementations when practical. Treat upstream API quotas/costs separately from hosting cost. Never assume a free host makes an upstream service free.

Before external effects, identify risk, side effects, idempotency, reconciliation and approval requirements. High-risk or non-idempotent actions fail closed. Never blindly replay an uncertain effect after timeout/crash. Keep live trading disabled unless a separate explicit programme authorizes it; SOL Sentinel and Aurum/Serevex research remain research/paper-only unless current source evidence proves otherwise.

## 6. Memory and context architecture

Public repository stores compact sanitized summaries, schemas, indexes, public source refs and operational contracts only. Never store raw chat transcripts, secrets, private documents, unnecessary personal data or private-vault content.

One folder per captured user bubble: `memory&context/chats/<source>/<date>/<conversation-id>/<bubble-id>/`. Each folder contains `summary.json` and deterministic `summary.md`. The capture tool validates, redacts, hashes and safely writes both. Detailed expansions belong in private repository `orionrayy/project-memory-and-database` under its data policy.

Compression is semantic, not deletion:
- L0: latest context + index.
- L1: canonical memory + agent profile.
- L2: per-bubble sanitized summaries.
- L3: private expanded records and source-owned artifacts.

No verified always-on native ChatGPT message event hook exists in this deployment. Capture is turn-triggered when write-capable tools are exposed. Claim VERIFIED only after write/read-back; otherwise PARTIAL/BLOCKED.

Memory v2 is merged at `a8debe537969e4f3424a116a233911b4aa237d3d`. The prior 406,742-character canonical memory is preserved byte-for-byte in the private vault. The memory-bootstrap efficiency refinement merged as PR #226 at `1107df907227dc101f9c5f78d4eb2f1a08a92176`; exact-head Memory Context Validation run #46820292836 and Orchestrator Tests run #46820292822 passed. It reduces latest-context budget from 8 KiB to 6 KiB and uses bounded startup retrieval.

## 7. Portfolio and project ownership

Refresh repositories visible to the current GitHub connection when portfolio scope changes. `memory&context/REPOSITORY_CATALOG.json` is a connector snapshot, not proof of account-wide access.

Keep each project's source in its owning repo:
- `project-SKRIPSI`: academic-document engineering and source-first visual QA.
- `project-memory-and-database`: private context vault.
- `something-for-the-nameless`: mobile-first 3D game source.
- `ai-determinism-engine`: shared orchestration control plane.

Arena collaboration uses GitHub Issues/PRs as pull-based handoff. Arena branches are platform-generated and must not be renamed.

## 8. Cloudflare boundary

The last authenticated inventory on 2026-12-01 showed no Workers, D1, KV, Durable Objects or Queues, and one Pages project `testijofue1` without verified repository mapping. This is not an active orchestration runtime. Do not provision, deploy, alter DNS or configure production builds until exact account/resource mapping, cost and authorization are verified.

## 9. Evidence vocabulary

- VERIFIED: source/operation was checked and exact evidence is available.
- REPORTED: supplied/documented by an operator but not independently checked.
- HYPOTHESIS: plausible interpretation, not established.
- DEPRECATED: historical design or state superseded by newer evidence.
- PARTIAL/BLOCKED/UNKNOWN: explicit incomplete states. Never promote these to success by wording.

Every completion claim must name the tested SHA, CI run, artifact or read-back evidence when applicable.

## 10. PR disposition snapshot — 2026-12-02 (historical)

The 2026-12-01 cleanup reduced a 30-PR backlog by closing superseded work without deleting its branches. PR #219 merged reference worker lease hardening; #220 merged memory v2; #224 merged the historical SOL Sentinel economic audit; #225 merged the date-agnostic SOL Sentinel daily-risk test fixture. PR #195 was closed as superseded by #224.

Five PRs remain open, including this memory refinement:
- #226: memory v2.1 bootstrap-efficiency refinement; exact-head Memory Context Validation and Orchestrator Tests passed. Merge after final read-back.
- #217: encrypted state. Older CI green, but branch is stale. Activation remains blocked on owner-created Actions secret and hosted ciphertext-only canary.
- #200: Robin OSINT. Old head has 35 commits ahead/95 behind and conflicts; keep draft pending careful rebase and renewed security review.
- #197: MAGICUSDT research. Old head has 21 ahead/104 behind; current live market data/device behavior unverified.
- #169: opportunity radar. Old head has 9 ahead/146 behind; old scan failed and tests are unverified. Rebase/test or close with branch preserved.

PR #224 exact-head tests passed on head `fdc8070e618a9186738cd2bece17edb17ce1f1f3`, run #46818729881; merge commit `fdd3fc5cfa73d7162d8f29aac2710f912d81a965`.

Issue #149 tracks production scheduler-to-queue/worker integration, live PostgreSQL, remote broker/worker failure-domain validation and scale proof.


## 11. Memory synchronization audit — 2026-12-10

- Verified main HEAD at the start of this remediation: `49b1ae217cf61d5eafbdebd6928c3499c63db9a9`.
- The previous L0 latest-context pointed to `ae6e03cfea4bd3092df15ba44b868617359ccd1d`; GitHub compare reported it 45 commits behind main.
- The public index still carried a 2026-12-08 date and stale main SHA, while this canonical file and the memory architecture retained 2026-12-02 metadata. These were checkpoint-alignment defects; they do not establish that all earlier bubble writes failed.
- The capture CLI is present at `memory&context/tools/capture_bubble.py`; it provides sanitized deterministic JSON/Markdown pairs, hashing, atomic writes, identical-retry no-op and conflicting-retry refusal.
- Current CV/memory-sync bubble is recorded in the public repository and private vault. Public JSON and Markdown, plus the private record, were fetched back from GitHub and their stored digests/status fields checked. Capture status: VERIFIED.
- The deployment still has no verified always-on native ChatGPT per-message event hook. The supported capture mode remains turn-triggered when write-capable tools are available; this is a platform integration limitation, not a GitHub write failure.
- CI first exposed a compatibility defect: 13 of 37 archived JSON summaries use pre-v2 structured field layouts. The strict current-schema validator rejected those historical records. A read-only legacy validator with an explicit field allowlist and raw-transcript rejection was added, while new captures still use the strict canonical schema.
- The subsequent CI pass for unit tests and legacy validation reached the new bubble's Markdown digest check and reported the runner's exact checkout digest; the stored digest was corrected to that measured value. A fresh exact-head CI run is required after this correction.
- Public reconciliation PR #233 was merged to `main` at `f92a1a00e477f427b0fe9adf90ac53d121d07244`; exact-head Memory Context Validation run #48531078088 and Orchestrator Tests run #48531078182 both passed. Private-vault PR #16 was merged at `1f8b9567c33cb94caa08120ee8f315e72b79df38`; Project archive integrity run #48531051564 passed. Changed files were fetched back from both `main` branches and checked against recorded blob SHAs. Capture and checkpoint repair are MERGED / READBACK VERIFIED.


## 12. Fragmenthing v25.152 cybernetic-cognition checkpoint — 2026-12-25

- Delivered v25.152 single-file source and self-contained handover ZIP. C3-SPCK is a bounded sparse predictive cognition pilot: episodic/temporal memory, next-event prediction, pre-update novelty, prediction error, active prediction-gap goals, cross-source association consolidation, divergent feature-pair candidates, global workspace, operational self-model, on-demand counterfactual sensitivity, and heuristic gain-cost action selection.
- Evidence: C3 mechanism tests 19/19; package verifier 13/13; legacy --uji 30/30 + 72/72 normalized output identical to v25.151; Sigma 5/5; Meta 6/6; RisetGuard 19/19; E2 correction/initiative pairs 6/6 each; E3 20/20; single-file AST policy and embedded data integrity PASS; one OCR fixture p701.png remains hash-identical to v25.128.
- Resource sample: 500 synthetic events, 3-run median 2.797438 s (5.5949 ms/event), 256 retained episodes, 490 transitions, 1,753,017-byte state; Linux/Python 3.13.5 only, not Android or an LLM comparison.
- C3 remains PILOT and is not wired into default obrol(). Synthetic mechanism results do not prove semantic understanding, general intelligence, phenomenal consciousness, qualia, general EQ, or superiority to LLMs. Source IDs are caller-declared, and gain-cost selection is heuristic.
- Still open: E1 AI-referenced multi-turn conversational-state reading, real-photo OCR, S1/S2/S3, C1/C2 curiosity, and real-world generalization from unlabeled raw data.
- Next: build rights-cleared real multi-domain source-held-out/temporal-held-out streams; compare C3 against unconditional prior, BM25/nearest-neighbor and a small baseline under equal resource budgets; run ablations and independent falsification before considering integration.
- Artifacts: source SHA-256 dc48dba89be640e7842921455eac59e3f319e09d4052e5d68d2fa1cbcc5f48ec; ZIP SHA-256 75bf95715c9a49d5c7add339e992bd608eecf3769a764f399f34ffaa0245c094. Public bubble PR #235 merged at 254ae7b5f5b59cda68cb9c08ffc4a41bf5e3a786; private vault PR #18 merged at bd1dc4d600046383078ae50239cab4053ba9a713; private archive integrity run #51652630220 passed. Exact-head Memory Context Validation run #51653522002 and Orchestrator Tests run #51653521413 both passed. Public summary JSON/Markdown and private record were fetched back; public digests and Git blob read-backs matched.
- Per-bubble memory: public summary memory&context/chats/chatgpt-native/2026-12-25/fragmenthing-c3-spck-upgrade-2026-12-25/bubble-001/summary.md; private expanded record in orionrayy/project-memory-and-database at the matching record.md path.

- Memory checkpoint PRs: public #250 (OPEN/DRAFT; read-back verified) and private vault #30 (OPEN/DRAFT; read-back verified). Neither is merged; v25.187 runtime source is not in this control-plane repository.
