# Memory v2 — Implemented Design and v2.1 Bootstrap Tuning

Status: v2 and v2.1 bootstrap-efficiency refinement implemented and merged on `main`.
Last audited main SHA before this memory-sync branch: `49b1ae217cf61d5eafbdebd6928c3499c63db9a9`.

## Implemented v2

- Public sanitized per-bubble JSON and deterministic Markdown companion.
- Private expanded context in `orionrayy/project-memory-and-database`.
- Stable bubble identity and deterministic SHA-256 integrity.
- Credential redaction, nested raw-transcript rejection, path traversal rejection and symlink-parent protection.
- Atomic writes, identical-retry no-op, conflicting-retry refusal and Markdown pair integrity.
- CI unit tests, record validation, schema syntax and size-budget enforcement.
- Former 406,742-character canonical history preserved byte-for-byte in the private vault.

## Retrieval policy

Required startup: `AGENTS.md`, `ORCHESTRATION_MEMORY.md`, `CHATGPT_AGENT_PROFILE.md`, `memory&context/latest-context.json`.

Conditional retrieval: index when locating records; repository catalog when scope changes; architecture/design docs for memory work; selected private records when expanded context is required. Never bulk-load the archive.

## v2.1 efficiency targets

| Store | Hard limit | Working target |
|---|---:|---:|
| Canonical memory | 24 KiB | under 16 KiB |
| Latest context | 6 KiB | under 5 KiB |
| Index | 12 KiB | under 6 KiB |
| Agent profile | 8 KiB | under 6 KiB |
| Architecture | 6 KiB | under 5 KiB |
| Bubble JSON / Markdown | 16 KiB each | under 8 KiB each |
| Public bubble archive | 4 MiB total | monitor growth |

## Validation

Require exact-head capture unit tests, JSON/Markdown integrity, symlink/path traversal and no-overwrite tests, L0/L1 budgets, per-bubble budgets, and workflow triggers for all bootstrap/memory files.

No always-on native ChatGPT per-message event ingestion is implemented or claimed. Capture remains turn-triggered when write tools exist.

## 2026-12-10 synchronization finding

The capture implementation exists and a new bubble was written/read back in both stores. The observed fault was stale L0/L1/index references: the prior L0 main SHA was 45 commits behind. Public checkpoint repair merged through PR #233 at `f92a1a00e477f427b0fe9adf90ac53d121d07244`; Memory Context Validation run #48531078088 and Orchestrator Tests run #48531078182 passed. The private expanded record and index merged through PR #16 at `1f8b9567c33cb94caa08120ee8f315e72b79df38`; archive integrity run #48531051564 passed. Both repos' changed files were fetched back from `main`. Native ChatGPT per-message webhook ingestion remains unavailable/unverified; capture is turn-triggered.

## Legacy archive compatibility — 2026-12-10

The archived `memory&context/chats` tree contains 37 JSON summaries at this audit point. Thirteen use structured pre-v2 top-level layouts rather than the strict capture schema. The validator now selects the strict canonical schema for new records (identified by canonical summary fields) and a narrow read-only legacy allowlist for historical records. Both paths reject raw-transcript keys, enforce date/identity/size/path constraints, and preserve historical evidence without rewriting it. Unit tests cover this behavior. The compatibility update merged in PR #233 at `f92a1a00e477f427b0fe9adf90ac53d121d07244`. Exact-head Memory Context Validation run #48531078088 passed with all 37 archived JSON summaries valid, and Orchestrator Tests run #48531078182 passed.
