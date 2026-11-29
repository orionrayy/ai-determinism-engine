# Agent Instructions

## GitHub + Cloudflare operating rule

This repository participates in a cross-provider development environment. For every task that reads, searches, edits, tests, reviews, merges, or deploys this repository through GitHub:

1. Read the platform contract before substantive changes: [GitHub–Cloudflare Integration Contract](https://github.com/orionrayy/ai-determinism-engine/blob/main/CLOUDFLARE_GITHUB_INTEGRATION.md).
2. Use the connected GitHub account (`orionrayy`) for source, history, issues, PRs, and CI evidence.
3. Also inspect the connected Cloudflare account when the task can affect an app, API, deployment, database, storage, schedule, domain, or runtime. Verify current state; do not rely on stale chat context.
4. Map the repository to exact Cloudflare resources before deploying or changing them. Similar names are not proof of ownership.
5. Treat GitHub CI and Cloudflare runtime verification as separate acceptance gates.
6. Prefer free-first Cloudflare capabilities; check current limits and potential billing before provisioning.
7. Never put secrets in source, PRs, logs, or chat. Use provider-managed secrets and do not echo secret values.
8. Do not trigger production deployment, change DNS/routing, delete resources, revoke/rotate credentials, enable paid features, or run destructive migrations without explicit authorization for that operation.
9. Use preview/staging first. Keep production deployment gated until its own validation and authorization.
10. If no relevant Cloudflare resource exists, document that result rather than inventing a mapping or provisioning blindly.

## Repository context

- Repository: `orionrayy/ai-determinism-engine`.
- For `orionrayy/ai-determinism-engine`, `ORCHESTRATION_MEMORY.md` remains the canonical technical/project memory.
- GitHub remains the canonical source-control system. Cloudflare complements it as the runtime and infrastructure plane; do not replace Git history or PR review with Cloudflare Artifacts.


## Mandatory conversation memory bootstrap

For every new ChatGPT or Arena task, attempt to retrieve the latest control-plane context before substantive work:
1. Read ORCHESTRATION_MEMORY.md, CHATGPT_AGENT_PROFILE.md, MEMORY_CONTEXT_ARCHITECTURE.md, and memory&context/README.md.
2. Read memory&context/INDEX.md, latest-context.json, and the current repository catalog.
3. Retrieve relevant records from the private repository orionrayy/project-memory-and-database. Follow POLICIES/DATA_HANDLING.md.
4. Inspect relevant GitHub handoff Issues, PRs, comments, CI runs, and exact base commit.
5. Refresh the list of repositories actually visible to the connected GitHub integration when scope changes.

For each captured user bubble, attempt to create a unique folder under memory&context/chats/<source>/<date>/<conversation-id>/<bubble-id>/. Store only sanitized summary metadata in this public repository. Detailed conversation records belong in the private memory vault. Verify each write by reading the record back. A failed or unavailable connector must be reported as PARTIAL/BLOCKED; never claim automatic capture or persistence without evidence.

The current ChatGPT product does not expose a verified always-on event hook for every native user message in this deployment. These instructions define the required agent behavior when a tool-enabled turn begins; they do not guarantee that the platform triggers a tool call for every bubble.

## Arena Agent Mode branch and provider boundaries

Arena coding sessions use a platform-generated branch such as arena/<session-id>-<repo>. Do not instruct the Arena agent to rename or switch away from that branch. Arena's audited coding sandbox supports native git/gh and GitHub issue/PR workflows but did not have Cloudflare access. Cloudflare live inspection must use an authorized ChatGPT Cloudflare connection or the user.

## Public/private memory boundary

This repository is public. Never store raw native chat transcripts, secrets, API tokens, cookies, passwords, private keys, or unnecessary personal/sensitive data here. Store sanitized summaries and opaque private-vault references only. Use orionrayy/project-memory-and-database for expanded conversation records, subject to its data policy.


## Mandatory document-quality workflow

For every DOCX/PDF/report or other paginated deliverable, read `.agents/skills/document-craft/SKILL.md` before substantive drafting or editing. Preserve the user's actual template and source structure. Treat all-page rendering, contact sheets, full-resolution inspection of changed and neighboring pages, before/after comparisons, TOC/page-map reconciliation and exact-build validation as required QA when rendering tools are available. Any meaningful content/style/section/image/table change invalidates previous visual QA. Keep private client artifacts out of this public repository.
