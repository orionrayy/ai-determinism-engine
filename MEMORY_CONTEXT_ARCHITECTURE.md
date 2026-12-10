# Memory & Context Architecture

Status: IMPLEMENTED — Memory v2 and v2.1 bootstrap-efficiency refinement merged on main.
Updated: 2026-12-10
Control plane: `orionrayy/ai-determinism-engine`
Private vault: `orionrayy/project-memory-and-database`

## Source-of-truth boundaries

- Public orchestration repository: sanitized summaries, schemas, indexes, compact operating memory and code.
- Private memory vault: expanded conversation records under `POLICIES/DATA_HANDLING.md`.
- Project repositories: source code, original documentation, datasets and release artifacts.
- GitHub: canonical branches, PR review, Issues, commits, CI and audit trail.

Do not put raw transcripts, credentials, cookies, private keys, private source documents or unnecessary personal data in the public repository. Do not move project source into the vault.

## Retrieval hierarchy

| Level | Store | Normal use |
|---|---|---|
| L0 | `latest-context.json` + `INDEX.md` | Current routing, blockers and pointers |
| L1 | `ORCHESTRATION_MEMORY.md` + `CHATGPT_AGENT_PROFILE.md` | Durable rules and current status |
| L2 | One bubble folder with `summary.json` + `summary.md` | Relevant prior decisions/evidence |
| L3 | Private vault or owning project repository | Expanded records, files, source, logs and artifacts |

Routine startup must not load all L2 records or the full L3 vault. Retrieve only records relevant to the task. The former 406,742-character canonical memory is preserved in the private vault at `archive/control-plane/ORCHESTRATION_MEMORY_FULL_2026-12-01.md`.

## Bounded bootstrap

Required on a new task: verify main HEAD and connector capabilities; read `AGENTS.md`, `ORCHESTRATION_MEMORY.md`, `CHATGPT_AGENT_PROFILE.md` and `latest-context.json`.

Conditional retrieval:
- `INDEX.md`: when locating prior records.
- `REPOSITORY_CATALOG.json`: when connector visibility or repository scope changes.
- Architecture/design/README/checklist docs: when modifying memory.
- Private-vault policy + selected records: when expanded/private context is required.
- Historical archive: only for old implementation detail.

## Bubble capture contract

Path: `memory&context/chats/<source>/<YYYY-MM-DD>/<conversation-id>/<bubble-id>/`.

Each bubble has a sanitized canonical JSON summary and deterministic Markdown companion. The capture CLI validates fields, rejects nested raw-transcript keys, redacts credential patterns, rejects path traversal and symlink-parent escapes, writes atomically, computes SHA-256 integrity, makes identical retries no-op and refuses conflicting overwrites. Read both outputs back before marking capture VERIFIED.

Expanded/private details belong in the private vault. Public records contain minimal project references and evidence pointers. If either store cannot be written/read back, mark capture PARTIAL/BLOCKED.

## Native-chat limitation

No verified always-on event hook/webhook exists here for every native ChatGPT message. Capture is attempted when a tool-enabled turn has a write-capable connector; it is not guaranteed automatic ingestion. Historical import requires a user-provided export and controlled review.

## Integrity and budgets

Memory CI runs capture tests, validates JSON/Markdown records, checks archive size and enforces bootstrap budgets:
- `ORCHESTRATION_MEMORY.md`: 24 KiB maximum.
- `latest-context.json`: 6 KiB maximum for v2.1 (8 KiB was the v2 limit).
- `INDEX.md`: 12 KiB maximum.
- Agent profile: 8 KiB maximum.
- Architecture: 6 KiB maximum.
- Bubble JSON/Markdown: 16 KiB each.
- Public bubble archive: 4 MiB total.

Require a clean exact-head validation run for each memory-changing PR.

## 2026-12-10 checkpoint audit

The prior `latest-context.json` SHA was 45 commits behind the observed main HEAD, and the public index/canonical metadata had older dates. The sanitized bubble and expanded private record were written and read back successfully. Public PR #233 merged at `f92a1a00e477f427b0fe9adf90ac53d121d07244`; Memory Context Validation run #48531078088 and Orchestrator Tests run #48531078182 passed. Private-vault PR #16 merged at `1f8b9567c33cb94caa08120ee8f315e72b79df38`; Project archive integrity run #48531051564 passed. The repaired public/private records and indexes were read back from their `main` branches. No always-on ChatGPT message hook is available/verified; capture remains turn-triggered.
