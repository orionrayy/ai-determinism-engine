# New-Chat Startup Checklist — Bounded Memory v2.1

## Required L0/L1 bootstrap
- [ ] Identify execution surface and actual read/write connectors.
- [ ] Verify repository, main SHA and branch before editing.
- [ ] Read `AGENTS.md`, `ORCHESTRATION_MEMORY.md`, `CHATGPT_AGENT_PROFILE.md` and `memory&context/latest-context.json`.
- [ ] Inspect relevant source repository, PRs/Issues, review state and exact-head CI.

## Conditional retrieval
- [ ] Read `memory&context/INDEX.md` when locating prior records.
- [ ] Read `REPOSITORY_CATALOG.json` when connector visibility or project scope changes.
- [ ] Read memory architecture/design/README docs only for memory-related work.
- [ ] Read private-vault policy and selected records only when expanded context is needed.
- [ ] Never load the complete historical archive during routine bootstrap.

## Execution and safety
- [ ] Define goal, dependencies, risk, evidence and success conditions.
- [ ] Prefer free-first tools and bounded parallelism.
- [ ] Use stable IDs, idempotency, checkpoints, CAS/leases and effect fencing where applicable.
- [ ] Never blindly replay uncertain side effects.
- [ ] Keep private payloads and secrets out of public Git state.

## Validation and memory capture
- [ ] Test the exact branch head; record run IDs and outcomes.
- [ ] Read back changed files and verify commits/PR/Issue state.
- [ ] Capture one sanitized public JSON + Markdown bubble and one appropriate private record when write tools are available.
- [ ] Validate integrity and memory budgets.
- [ ] Report VERIFIED, PARTIAL, BLOCKED or UNKNOWN accurately.

## Native-chat limitation

No verified always-on native ChatGPT per-message webhook exists in this deployment. Capture is turn-triggered agent behavior, not guaranteed automatic synchronization.
