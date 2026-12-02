# Agent Instructions

## Repository and provider contract
Repository: `orionrayy/ai-determinism-engine`. Canonical technical memory: `ORCHESTRATION_MEMORY.md`. Agent profile: `CHATGPT_AGENT_PROFILE.md`. L0 checkpoint: `memory&context/latest-context.json`. Private expanded memory: `orionrayy/project-memory-and-database`.

Verify exact branch/commit, source, PRs, Issues, reviews and exact-head CI before repository changes. GitHub is canonical for source, review, CI and audit. Use only repositories visible to the connected integration. A catalog is a permission snapshot, not account-wide access proof.

Cloudflare is optional. Before deployment, provisioning, DNS, secrets or runtime mutation, verify the authenticated account, exact resource/repository mapping, permissions, cost and environment. Never put secrets in source, PRs, logs or chat. Production deployment, destructive changes, credentials/secrets, paid provisioning, DNS/routing and irreversible migrations require their specific authorization gates. GitHub CI is not runtime proof.

## Bounded memory bootstrap
At each ChatGPT or Arena task:
1. Verify repository, branch, main SHA and actual read/write connectors.
2. Read `AGENTS.md`, `ORCHESTRATION_MEMORY.md`, `CHATGPT_AGENT_PROFILE.md` and `memory&context/latest-context.json`.
3. Read `memory&context/INDEX.md` only when locating prior records. Read `REPOSITORY_CATALOG.json` only when project scope or connector visibility changes.
4. Inspect only relevant project instructions, source, PRs/Issues, reviews/comments and exact-head CI.
5. Read memory architecture, README, design and startup checklist only for memory-related work.
6. Read private-vault policy and only relevant expanded records when needed. Never bulk-load the vault.
7. Load the full historical archive only for a question requiring historical detail.

Each captured user bubble gets one stable folder under `memory&context/chats/<source>/<date>/<conversation-id>/<bubble-id>/`. Public records are sanitized JSON and deterministic Markdown; expanded/private details belong in the private vault. Read back writes before reporting VERIFIED. Identical retries are no-ops; conflicting retries never overwrite. Missing/read-only connectors mean PARTIAL/BLOCKED, never inferred success.

This deployment has no verified always-on native ChatGPT message-event hook. Capture is turn-triggered when this agent has write-capable tools; do not claim every bubble is automatically ingested.

## Public/private boundary
This repository is public. Never store raw transcripts, private client documents, secrets, API tokens, cookies, passwords, private keys, unnecessary sensitive personal data or private vault content. Store sanitized summaries, public evidence refs and minimal project metadata only.

## Arena boundary
Arena uses platform-generated `arena/<session-id>-<repo>` branches; never rename/switch them. Use GitHub Issues as pull-based handoff and PRs/CI as evidence. Do not assume Arena has Cloudflare access.

## Document-quality workflow
For DOCX/PDF/reports or paginated deliverables, read `.agents/skills/document-craft/SKILL.md` before editing. Preserve the exact source/template. Require structural checks, full-document rendering, contact sheets, full-resolution review of changed and neighboring pages, before/after comparison, TOC/page-map reconciliation and exact-build validation when tools are available. Keep client artifacts private.
