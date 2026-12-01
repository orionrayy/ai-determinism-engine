# New-Chat Startup Checklist — Memory v2

## Phase 0 — execution surface
- [ ] Identify ChatGPT native, Work/Codex, or Arena.
- [ ] Enumerate connectors actually available this turn; distinguish read and write access.
- [ ] Record exact repository, branch and commit before source changes.

## Phase 1 — bounded bootstrap
- [ ] Read latest `main` HEAD.
- [ ] Read `AGENTS.md`, compact `ORCHESTRATION_MEMORY.md`, `CHATGPT_AGENT_PROFILE.md`, and `MEMORY_CONTEXT_ARCHITECTURE.md`.
- [ ] Read `memory&context/latest-context.json`, `INDEX.md`, `README.md`, `REPOSITORY_CATALOG.json`, and this checklist.
- [ ] Read private-vault `README.md`, `INDEX.md` and `POLICIES/DATA_HANDLING.md`.
- [ ] Retrieve only relevant bubble/project records. Do not load the full historical archive during routine bootstrap.

## Phase 2 — repository truth
- [ ] Refresh repositories visible to the current GitHub connection when project scope changes.
- [ ] Inspect current PRs, Issues, branch heads, review state and exact-head CI.
- [ ] Compare the current source tree to the last checkpoint; never treat memory as a substitute for source.
- [ ] For Cloudflare-dependent work, verify account and exact resource mapping independently.

## Phase 3 — execution
- [ ] Define goal, DAG, dependencies, risk and success evidence.
- [ ] Prefer free-first paths and bounded parallelism.
- [ ] Use stable idempotency keys, leases/CAS and effect fencing where relevant.
- [ ] Do not blindly replay uncertain external side effects.
- [ ] Attempt one-folder-per-bubble memory capture when write tools are available.

## Phase 4 — validation and checkpoint
- [ ] Validate code/tests against the exact branch head.
- [ ] Read back every changed file and verify commit/PR/Issue/CI evidence.
- [ ] Capture JSON + Markdown; run memory integrity and budget checks.
- [ ] Update compact L0/L1 only for durable current state; archive detail privately.
- [ ] Label status VERIFIED, PARTIAL, BLOCKED or UNKNOWN.

## No-false-automation rule

No verified always-on native ChatGPT message webhook is available in this setup. The capture instruction is a per-turn agent behavior, not a guarantee that every native message will automatically trigger a GitHub write.
