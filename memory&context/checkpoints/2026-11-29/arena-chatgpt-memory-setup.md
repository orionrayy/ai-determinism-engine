# Setup Checkpoint — Arena/ChatGPT Persistent Memory Foundation

- Date: 2026-11-29
- Type: implementation checkpoint, not a user chat bubble
- Control-plane PR: https://github.com/orionrayy/ai-determinism-engine/pull/201
- Arena handshake: https://github.com/orionrayy/ai-determinism-engine/issues/202
- Private vault: https://github.com/orionrayy/project-memory-and-database/tree/main/memory%26context

## Verified archive accounting

The visible native ChatGPT conversation contains six user messages (bubble-001 through bubble-006). A provisional bubble-007 was found to duplicate bubble-006 and has been removed from both public and private indexes. Setup progress is recorded here rather than as a seventh user bubble.

## Implementation

- Technical persona: CHATGPT_AGENT_PROFILE.md
- Free-plan custom instructions: CHATGPT_CUSTOM_INSTRUCTIONS_FREE.md (1,286 characters; not installed in product settings)
- Architecture: MEMORY_CONTEXT_ARCHITECTURE.md
- Public index: memory&context/
- Private expansion vault: project-memory-and-database/memory&context/
- Capture CLI: memory&context/tools/capture_bubble.py
- Schema: memory&context/schema/bubble_record.schema.json
- Validation workflow: .github/workflows/memory-context-validation.yml

## Platform boundaries

- Native ChatGPT has no verified per-message event hook in this deployment; automatic capture of every future bubble cannot be guaranteed.
- Historic ChatGPT import requires a user-requested export and a reviewed import process.
- Arena and ChatGPT sessions cannot wake each other directly; GitHub Issues/comments/PRs provide pull-based handoff.
- Cloudflare connected account differs from the stale repository mapping. There are no Workers, D1, KV, DO, or Queues in the currently visible account, and one unmapped Pages project exists. No resource mutations performed.

## Current operational status

- Six private conversation records are read-back verified.
- Six public sanitized records are staged on PR #201.
- PR #201 remains open and draft; not merged.
- User must install custom instructions manually.
- New CI run is required after duplicate-record cleanup.
