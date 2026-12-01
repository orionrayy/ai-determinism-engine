# GitHub Memory v2 — Design and Acceptance

Date: 2026-12-01
Status: implementation candidate in `feat/github-memory-v2-20261201`.

## Goals
1. Reduce routine bootstrap size and GitHub file/API hydration.
2. Separate current state from append-only history.
3. Preserve historical detail in the private vault without routine loading.
4. Make per-bubble JSON and Markdown a deterministic pair.
5. Detect truncation, tampering, path drift, accidental transcript capture and excessive record growth.
6. Keep writes idempotent and no-overwrite by default.

## Storage model
- L0: latest-context JSON and small navigation index.
- L1: compact canonical technical memory and agent profile.
- L2: per-bubble sanitized JSON/Markdown summaries.
- L3: private expanded records and project-owned source artifacts.
- History: private vault archive, retrieved only by targeted search or explicit need.

## Write protocol
1. Compose a semantic summary, never a raw transcript.
2. Validate top-level schema, types, field size and nested field names.
3. Redact known credential formats.
4. Normalize and validate stable path components.
5. Render deterministic Markdown from sanitized JSON.
6. Compute `summary_md_sha256`, then `content_sha256`.
7. Write both files without overwriting a conflicting identity.
8. Read both back and validate the hashes.
9. Update L0/index only when a durable checkpoint changes.

## Integrity contract
- Identical retry: no-op.
- Same bubble ID with different content: fail closed.
- Missing Markdown for identical JSON: deterministic repair only.
- Markdown hash mismatch: validation failure.
- Raw transcript field anywhere in nested input: reject.
- Oversized record or bootstrap file: CI failure.
- Private expanded record: stored only in the private vault.

## Efficiency objectives
- Avoid full 400 KB history reads during startup.
- Keep latest-context below 8 KiB and canonical memory below 24 KiB.
- Keep each bubble summary below 16 KiB per representation.
- Keep indexes pointer-oriented rather than duplicating full project narratives.
- Prefer one Git tree/commit for a logical memory-v2 update instead of one commit per file.

## Acceptance gates
- Capture CLI unit tests pass.
- Legacy records without `summary_md_sha256` remain readable.
- New writes create JSON+Markdown deterministically.
- Duplicate retry is idempotent; conflicting retry is rejected.
- Secret redaction, path traversal and nested raw-field rejection are tested.
- Existing archive records validate.
- Size-budget CI passes on the exact PR head.
- Changed files are read back from GitHub before merge.
- No native ChatGPT event automation or Cloudflare runtime is claimed without separate evidence.
