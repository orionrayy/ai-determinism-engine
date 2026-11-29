# Arena Agent Mode ↔ ChatGPT Collaboration Bridge

Status: Proposed shared operating contract
Created: 2026-11-29
Canonical repository: `orionrayy/ai-determinism-engine`

## 1. Purpose

This document defines a durable handoff protocol between the user's Arena.ai Agent Mode agent and ChatGPT. It does not claim that the two private agent sessions can call each other directly. They coordinate through shared, user-authorized artifacts in GitHub.

The goals are:
- preserve project context across separate chat bubbles and separate sessions;
- let either agent continue work without relying on the other agent's private conversation history;
- exchange task assignments, decisions, diffs, evidence, blockers, and next steps;
- reduce conflicting edits and duplicate external side effects.

## 2. Verified platform boundary (audited 2026-11-29)

Arena.ai Agent Mode publicly documents:
- a GitHub connector that lets the agent work in a sandbox copy of a selected repository, inspect diffs, commit, push, and open pull requests;
- additional connectors including Notion, Linear, Google Drive, Gmail, Calendar, Supabase, and Vercel;
- connectors are opt-in per turn: a connected service must also be enabled for the current turn;
- one pull request per Agent Mode chat session; after that PR is merged or closed, the session can no longer push to GitHub.

Official references:
- https://help.arena.ai/articles/5432423882-how-to-use-agent-mode
- https://help.arena.ai/articles/1655691990-how-to-use-coding-in-agent-mode
- https://arena.ai/blog/connectors-in-agent-mode

The published Arena.ai Agent Mode documentation reviewed for this contract documents provider connectors, not arbitrary user-hosted MCP server registration. Do not infer that MCP registration is available just because a different product named Arena IA publishes MCP-server documentation. Re-check Arena.ai's own documentation before changing this boundary.

## 3. Canonical context and memory

For this repository:
1. `AGENTS.md` is the repository operating instruction.
2. `ORCHESTRATION_MEMORY.md` is the canonical technical and project memory.
3. This file is the cross-agent collaboration contract.
4. GitHub issues, comments, commits, PRs, CI runs, and artifacts are the durable task/event ledger.

Do not create an independent competing memory file in Arena or a second knowledge base unless the user explicitly changes this policy. Arena's session workspace is temporary execution context, not canonical memory.

Before substantive work, both agents must:
1. enable/use the GitHub connector for the current turn;
2. open the latest default branch, not a stale local/session copy;
3. read `AGENTS.md`, `ORCHESTRATION_MEMORY.md`, and this file;
4. inspect open issues and PRs related to the same work;
5. state the exact base commit/branch used.

## 4. Shared task mailbox protocol

Use GitHub Issues as the cross-agent inbox. Create one issue per discrete work item with this title prefix:

`[AGENT HANDOFF] <short task title>`

Recommended labels:
- `agent-handoff`
- `agent:arena` or `agent:chatgpt`
- one lifecycle label: `status:open`, `status:in-progress`, `status:blocked`, or `status:review`

If labels are unavailable, preserve the lifecycle state in the issue body and latest comment.

Issue body template:

```markdown
## Task ID
Stable identifier, e.g. AHB-2026-11-29-001

## Goal
One measurable outcome.

## Context
Links to relevant files, prior issues, PRs, and decisions.

## Constraints
Scope, free-first policy, compatibility, prohibited actions, and acceptance rules.

## Owner
Arena / ChatGPT / User

## Status
OPEN | IN_PROGRESS | BLOCKED | REVIEW | COMPLETE

## Acceptance criteria
- [ ] Observable criterion
- [ ] Test/evidence criterion
- [ ] Documentation/handoff criterion

## Current checkpoint
Base branch + commit, changed files, validation evidence, blockers, and next action.
```

Communication rules:
- The agent claiming work posts a comment with owner, intended branch, and scope before editing.
- The other agent reads the latest issue comments before starting related work.
- Use comments for short agent-to-agent messages and checkpoint updates; use commits/PRs for durable file changes.
- Never assume that an agent saw a message unless the issue/comment or PR change is visible.
- Before repeating an action after an uncertain timeout/crash, inspect the issue, branch, PR, and commit history first.

## 5. Branch and pull-request protocol

Use one task per branch and one PR per task. Recommended branch names:
- `agent/arena/<task-slug>-YYYYMMDD`
- `agent/chatgpt/<task-slug>-YYYYMMDD`

PR description must include:
- originating handoff issue and Task ID;
- goal and scope;
- exact files changed;
- decisions/assumptions;
- tests run and their exact results;
- evidence links (CI run, logs, screenshots, artifacts);
- known gaps and what was not tested;
- next agent action, if any.

Neither agent may merge its own PR automatically. The user retains merge approval. Do not deploy, change DNS, alter secrets, provision paid services, delete resources, or perform other irreversible actions without explicit authorization for that specific action.

Because Arena Agent Mode currently documents one PR per session and a session's GitHub push access ends after its PR is merged or closed, complete all intended commits for that session before asking the user to merge. If more work is needed afterward, start a new session and re-open the repository from the latest default branch.

## 6. Durable memory update rules

Update `ORCHESTRATION_MEMORY.md` only for durable facts:
- accepted architecture or policy decisions;
- verified repository/runtime baselines;
- completed milestones with evidence;
- unresolved blockers and explicit interlocks;
- changed project ownership or acceptance criteria.

Do not store:
- raw full chat transcripts;
- unverified claims;
- credentials, tokens, private keys, passwords, or secret values;
- transient speculation or temporary debugging noise.

For a task-specific handoff, prefer the issue and PR. Append a concise checkpoint to canonical memory only when it is durable and materially affects future work. Record evidence identifiers and exact commit/PR references. Never mark work complete without independent validation evidence.

## 7. Agent responsibilities

### Arena Agent Mode
- Use the GitHub connector when the user asks to continue work shared with ChatGPT.
- Read the canonical files listed above before making changes.
- Post a checkpoint to the handoff issue before and after substantive work.
- Work on a task branch, create one PR for the task, and link it to the issue.
- Do not assume private Arena chat history is available to ChatGPT.

### ChatGPT
- Use the connected GitHub tools to inspect the same repository, issues, PRs, commits, and evidence.
- Read the same canonical files before continuing work.
- Review Arena's changes from the actual diff and validation evidence, not from summaries alone.
- Post comments/checkpoints through GitHub when a durable response to Arena is needed.
- Do not claim access to Arena's private session, tools, or messages.

### User
- Connect the same GitHub account in Arena Agent Mode and grant access to `orionrayy/ai-determinism-engine`.
- Enable the GitHub connector on each Arena turn that requires shared work.
- Review and merge PRs only after the desired validation and approval gates pass.

## 8. Copy-paste bootstrap prompt for Arena

Use this at the start of a new Arena Agent Mode session after enabling its GitHub connector:

```text
We are continuing a shared multi-agent project with ChatGPT. Use the GitHub connector (enabled for this turn) and open orionrayy/ai-determinism-engine.

Before acting, read these files from the latest main branch:
- AGENTS.md
- ORCHESTRATION_MEMORY.md
- ARENA_CHATGPT_AGENT_BRIDGE.md

Then inspect existing open [AGENT HANDOFF] issues and related pull requests. Do not rely on this chat's previous-session memory as the source of truth.

For this task, use GitHub Issues as the durable cross-agent mailbox, comments as handoff messages, and a dedicated task branch + PR for code/document changes. Claim the relevant issue before editing. Record exact base commit, changed files, validation commands/results, evidence links, blockers, and next action. Do not merge the PR or perform deployments, secret changes, paid provisioning, DNS changes, or destructive actions without my explicit approval.

If there is no matching handoff issue, create one using the template in ARENA_CHATGPT_AGENT_BRIDGE.md. Keep ORCHESTRATION_MEMORY.md as the canonical durable project memory; update it only for verified, long-lived decisions or milestones.
```

## 9. What this bridge does and does not automate

It provides durable cross-session memory and an auditable agent-to-agent handoff through GitHub. Once an agent writes an issue comment, commit, or PR, the other agent can retrieve it in a later chat, provided its GitHub connector is enabled and authorized.

It does **not** create a background connection between private chat sessions, automatically inject Arena messages into an active ChatGPT conversation, or guarantee that ChatGPT is invoked when Arena changes a repository. The public Arena.ai documentation reviewed here also does not establish a user-configurable arbitrary MCP endpoint for Agent Mode.

For true event-driven orchestration, a separately hosted bridge would need:
1. a public authenticated ingress (for example, a GitHub App/webhook receiver);
2. durable event/task storage with idempotency and an audit trail;
3. an agent runtime with a documented callable API on each side;
4. policy gates for writes and external side effects.

Do not treat the Arena model API as an API for resuming or invoking a private Agent Mode session. Those are different interfaces.

## 10. Minimal recurring operating loop

`Read canonical memory → inspect handoff issues/PRs → claim task → execute on isolated branch → validate → publish evidence → update issue → review/approve → merge`

This is the supported, low-cost interoperability path until both products expose a stable, documented agent-to-agent invocation interface.
