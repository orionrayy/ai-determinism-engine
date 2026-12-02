# memory&context — GitHub Control-Plane Memory

Status: Memory v2 implemented on `main`.
Private expanded archive: `orionrayy/project-memory-and-database`.

## Purpose and levels

This public directory routes current context; it is not a raw transcript archive.

- **L0:** `latest-context.json` + `INDEX.md` for current routing, blockers and pointers.
- **L1:** `ORCHESTRATION_MEMORY.md` + `CHATGPT_AGENT_PROFILE.md` for durable rules and current system state.
- **L2:** one folder per captured user bubble with sanitized `summary.json` + deterministic `summary.md`.
- **L3:** detailed/private context in the private vault and original files/code in their owning repositories.

Do not load all L2/L3 records on routine startup. Expand only records relevant to the active task. The former 406,742-character canonical memory is preserved byte-for-byte in the private vault at `archive/control-plane/ORCHESTRATION_MEMORY_FULL_2026-12-01.md`.

## Capture contract

`chats/<source>/<date>/<conversation-id>/<bubble-id>/`

The capture CLI redacts credential patterns, rejects nested transcript fields and unsafe paths/symlinks, writes JSON and Markdown deterministically, hashes the result, makes identical retries no-op and refuses conflicting overwrite. Read both files back before marking capture VERIFIED. Keep private expansion in the vault.

## Budgets

CI enforces bounded L0/L1 files, per-bubble limits and total public archive size. The latest context target is 6 KiB rather than approaching the previous 8 KiB cap. See `MEMORY_V2_DESIGN.md` and `tools/check_memory_budgets.py`.

## Native-chat limitation

No verified always-on native ChatGPT per-message webhook exists in this deployment. Capture is turn-triggered when write-capable tools are available; missing write tools must be reported PARTIAL/BLOCKED.

## Entry points

- [Latest context](latest-context.json)
- [Bubble index](INDEX.md)
- [Architecture](../MEMORY_CONTEXT_ARCHITECTURE.md)
- [Memory v2 design](MEMORY_V2_DESIGN.md)
- [Capture CLI](tools/capture_bubble.py)
- [Startup checklist](startup/CHAT_STARTUP_CHECKLIST.md)
- [Private vault](https://github.com/orionrayy/project-memory-and-database)
