# memory&context — Public Control-Plane Index

This folder belongs to the public orchestration repository. It stores sanitized indexes, schemas, per-bubble summaries, and pointers only.

## Canonical stores

- Control-plane instructions and runtime: root repository.
- Canonical technical memory: ORCHESTRATION_MEMORY.md.
- Detailed/private conversation archive: orionrayy/project-memory-and-database, under its private memory&context directory.
- Project source code: each project's own repository.
- Arena handoff: GitHub Issues/PRs, especially Issue #202 and PR #201.

## Folder contract

Each captured user bubble gets one directory:

memory&context/chats/<source>/<YYYY-MM-DD>/<conversation-id>/<bubble-id>/

Each directory contains summary.json and summary.md. It should include the user intent summary, assistant response digest, decisions, constraints, tasks, evidence, source refs, privacy classification, schema version, and private vault pointer.

The public record must not include raw chat text, credentials, tokens, cookies, private keys, passwords, or sensitive personal data. A more detailed expansion belongs in the private vault. If a bubble cannot be captured because a write connector is unavailable, report BLOCKED/PARTIAL and do not claim it was saved.

## Compression and expansion

- L0: INDEX.md + latest-context.json.
- L1: project digest and status.
- L2: one folder per bubble with structured summary.
- L3: full/expanded records and original artifacts in the private vault or their owning repositories.

Compression is a semantic summary, not deletion. Preserve source IDs and references. Expansion retrieves source records instead of inventing omitted content.

## Capture

Use tools/capture_bubble.py to validate and write a sanitized public record from a structured JSON payload. The summary itself must be composed by the agent. The tool redacts common credential formats, rejects raw transcript fields, prevents path traversal, and refuses to overwrite a different record at the same identity.

## Known limitations

Native ChatGPT does not expose a verified webhook that automatically forwards every user bubble into this repository. ChatGPT Memory is selective and is not a full transcript archive. Full historic import requires a user-initiated ChatGPT data export and a reviewed import into the private vault.

ChatGPT custom MCP server connections are currently documented for Business and Enterprise/Edu, not this user's Free plan. Use built-in connected GitHub access when available; report exact limitations if a future chat is read-only or lacks the connector.

## Current context pointers

- [Latest context checkpoint](latest-context.json)
- [Per-bubble archive index](INDEX.md)
- [Startup checklist](startup/CHAT_STARTUP_CHECKLIST.md)
- [Capture/validate/expand CLI](tools/capture_bubble.py)
