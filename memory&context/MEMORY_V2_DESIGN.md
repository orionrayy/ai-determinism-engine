# Memory v2 — Implemented Design and v2.1 Bootstrap Tuning

Status: v2 implemented on `main`; v2.1 bootstrap-efficiency proposal.
Last audited main SHA: `fdd3fc5cfa73d7162d8f29aac2710f912d81a965`.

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
