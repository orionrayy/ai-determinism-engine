# memory&context — GitHub Memory v2

This public directory is a compact, sanitized control-plane index. Expanded records and private details belong in `orionrayy/project-memory-and-database`.

## Canonical stores

| Layer | Canonical source | Rule |
|---|---|---|
| Technical operating memory | `ORCHESTRATION_MEMORY.md` | Compact, current, actionable |
| Live checkpoint | `latest-context.json` | Small L0 pointers and active gates only |
| Navigation | `INDEX.md` | Conversation/project pointers, no copied narratives |
| Per-bubble summary | `chats/<source>/<date>/<conversation>/<bubble>/` | Sanitized JSON + deterministic Markdown |
| Detailed context | Private vault | Expanded records, private notes and source pointers |
| Project implementation | Owning repository | Never duplicate source code into memory |

The pre-v2 406,742-character canonical memory is preserved byte-for-byte in the private vault at `archive/control-plane/ORCHESTRATION_MEMORY_FULL_2026-12-01.md`. Routine bootstrap must not load it.

## Retrieval protocol

1. Read `latest-context.json` and `INDEX.md`.
2. Read compact `ORCHESTRATION_MEMORY.md`, repository `AGENTS.md`, and the agent profile.
3. Resolve the relevant project from the catalog.
4. Retrieve only matching L2 bubble records and L3 private records.
5. Expand artifacts or historical archive sections only when the active task requires them.
6. Validate all conclusions against current source/CI, not stale summaries.

## Capture contract

Each captured user bubble gets one stable folder:

```
chats/<source>/<YYYY-MM-DD>/<conversation-id>/<bubble-id>/
  summary.json
  summary.md
```

The capture tool:
- rejects raw-transcript fields, path traversal and unsupported schema fields;
- redacts common credential formats before persistence;
- applies per-field and per-record size limits;
- writes deterministic canonical JSON and Markdown;
- computes content and Markdown SHA-256 digests;
- refuses conflicting retries and supports safe idempotent retries;
- validates JSON/Markdown pairing and integrity during CI.

A capture is VERIFIED only after both files have been read back and checked. If a connector is read-only or unavailable, report PARTIAL/BLOCKED. The platform does not expose a verified native ChatGPT message-event hook in this setup, so memory capture remains turn-triggered, not always-on.

## Public/private boundary

Public summaries may contain concise intent, decisions, task status, sanitized evidence identifiers and public repository links. Do not store raw user messages, private client documents, sensitive personal details, credentials, OAuth tokens, cookies, private keys or secrets. Store expanded/private material only in the private vault, under its data-handling policy.

## L0 size budgets

| File/class | Maximum |
|---|---:|
| `ORCHESTRATION_MEMORY.md` | 24 KiB |
| `latest-context.json` | 8 KiB |
| `INDEX.md` | 12 KiB |
| Each bubble JSON | 16 KiB |
| Each bubble Markdown | 16 KiB |

Archives are excluded from bootstrap budgets and should remain private unless intentionally sanitized for public release.

## Validation

Run:

```sh
python -m unittest discover -s 'memory&context/tests' -p 'test_*.py' -v
python 'memory&context/tools/capture_bubble.py' validate --root 'memory&context/chats'
python 'memory&context/tools/check_memory_budgets.py'
```

Workflow: `.github/workflows/memory-context-validation.yml`.
