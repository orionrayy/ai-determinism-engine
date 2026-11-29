# Memory & Context Architecture

Status: Proposed implementation in PR #201
Audit date: 2026-11-29
Control plane: orionrayy/ai-determinism-engine
Private vault: orionrayy/project-memory-and-database

## 1. Why storage is split

The orchestration repository is PUBLIC. It must not contain raw native chat transcripts, personal/private source documents, API credentials, or sensitive account context.

The existing project-memory-and-database repository is PRIVATE and already documents:
- project-separated archival;
- a data-handling policy;
- session-log templates;
- GitHub Issue intake and automatic Markdown archiving;
- the rule that native ChatGPT history is not automatically available to the archive.

Therefore:
- ai-determinism-engine/memory&context is the public control-plane index, schema, sanitized bubble summaries, and operational contract;
- project-memory-and-database/memory&context is the detailed private conversation/context vault;
- original source files and code remain in their owning project repositories;
- ORCHESTRATION_MEMORY.md remains canonical technical/control-plane memory.

## 2. Data flow

New user bubble
  -> identify conversation and bubble ID
  -> retrieve latest compact memory (L0/L1)
  -> retrieve relevant previous bubbles and project records (L2)
  -> retrieve expanded source artifacts only when needed (L3)
  -> execute task
  -> validate result and external side effects
  -> create one sanitized public bubble folder
  -> create one detailed private bubble folder
  -> update session index/latest checkpoint
  -> link exact source/evidence identifiers

One folder per captured user bubble is the storage convention. A capture is complete only after a successful write and read-back verification.

## 3. Four-level compression and expansion

| Level | Purpose | Content |
|---|---|---|
| L0 | Fast bootstrap | latest checkpoint, active tasks, key repository pointers |
| L1 | Project context | objective, architecture, status, constraints, risks, next steps |
| L2 | Conversation memory | one folder per user bubble, decisions, facts, questions, response digest |
| L3 | Expansion | detailed private notes, raw user prompt where appropriate, files, source documents, logs, screenshots, code artifacts |

Compression must be loss-aware. Preserve all task-critical details: IDs, exact file paths, version/commit refs, numeric requirements, negative constraints, decisions, validation evidence, failure signatures, and unresolved work. Summary records link to expanded source data. Expansion retrieves source records; it must not invent omitted details.

## 4. Public/private data contract

Public control-plane records may contain:
- sanitized short summaries;
- project slugs and public repository names;
- non-secret commit/PR/Issue references;
- schema/version metadata;
- generic architecture, tests, and operational instructions.

Private vault records may contain:
- user-supplied prompts and conversation summaries;
- project-internal requirements, decisions, drafts, and diagnostics;
- private repository paths and issue references;
- files only where the user has the right to store them.

Never store passwords, API tokens, OAuth secrets, cookies, session tokens, private keys, recovery codes, or other credentials. Do not commit unnecessary personal/sensitive information. Redact before storage. Public data must not point to a private resource in a way that reveals confidential detail; private references can be opaque IDs.

## 5. Native ChatGPT coverage

Current OpenAI documentation says ChatGPT Memory can use relevant past-chat information but does not retain every detail. Reference chat history is selective, not an archival export. GitHub's ChatGPT integration retrieves permitted repository content on demand and does not create a continuously synced repository index.

The current OpenAI data-export process provides a ZIP containing chat history and JSON data, but it is a user-initiated export, not a per-message real-time event stream.

Therefore, the honest operating contract is:
- at each new chat, the custom-instruction bootstrap tells ChatGPT to retrieve the latest GitHub memory;
- during each user turn, the agent attempts a one-folder-per-bubble capture when the required write tools are available;
- if tools are absent, blocked, or read-only, the agent must report the capture as BLOCKED/PARTIAL;
- historic chats can be imported from a user-provided ChatGPT export;
- no claim of automatic capture of every native ChatGPT bubble is permitted until a supported product event/API exists.

## 6. GitHub coverage

The 2026-11-29 connected GitHub inventory is in REPOSITORY_CATALOG.json. It lists 8 repositories visible to the current connector. This is not proof that every private or organization repository in the GitHub account has been granted to the ChatGPT app.

On new chats and when repository scope changes, refresh the visible repository list and compare it with this catalog. Respect each repository's own source of truth, visibility, README/AGENTS instructions, issues, PRs, and CI. Do not bulk-index or copy all source code into the memory vault.

## 7. Arena collaboration

Arena's Issue #202 handshake confirmed:
- native GitHub sandbox + git/gh access in attached coding sessions;
- fixed platform-generated arena/<session-id>-<repo> branch;
- issues, comments, PRs, commits, CI, logs and artifacts can be inspected/updated;
- no private-session wakeup or direct ChatGPT session invocation;
- no Cloudflare access from the inspected Arena sandbox.

Use GitHub Issues as cross-agent inbox, PRs as work/evidence exchange, ORCHESTRATION_MEMORY.md as canonical control-plane memory, and the private vault for detailed conversation records.

## 8. Cloudflare decision

The live Cloudflare identity exposed one account different from the old account ID in CLOUDFLARE_GITHUB_INTEGRATION.md. The visible account returned empty Workers, D1, KV, Durable Objects, and Queues inventories. A corrected Pages list request returned one project named `testijofue1`; its latest production deployment (`bba65926...`) reports `success` on 2026-11-25 and was triggered ad hoc with an empty commit hash. No repository/source mapping to the memory system is established.

Cloudflare is not required for the first iteration: GitHub is already the canonical and auditable store, and the private vault is already provisioned. Do not create a second state store now. Reconsider Cloudflare only when an authenticated ingress/search/sync workload has a measured need and the correct account is reconciled. Check free limits and charges before provisioning.

## 9. Current implementation and gaps

Implemented in this proposal:
- technical persona and Free-plan custom-instruction bootstrap;
- repository inventory snapshot;
- public memory&context folder and per-bubble sanitized records for this chat;
- JSON schema and deterministic capture CLI;
- unit tests and PR validation workflow;
- private detailed archive for the six visible user bubbles in this conversation;
- Arena bridge protocol corrections.

Not yet implemented:
- automatic ingestion of every ChatGPT native bubble;
- automatic waking/invocation of a private ChatGPT or Arena session;
- full historic ChatGPT import (requires user export ZIP);
- Cloudflare runtime, because the verified account mapping is unresolved and GitHub storage is sufficient today.

These are explicit platform/integration boundaries, not completed features.