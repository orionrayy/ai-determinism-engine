# New-Chat Startup Checklist

This checklist is a required attempt at the beginning of each new ChatGPT or Arena session. It cannot override missing product connectors or unavailable APIs.

## Phase 0 — identify the execution surface
- [ ] Determine whether this is ChatGPT native chat, ChatGPT Work/Codex, or Arena Agent Mode.
- [ ] Identify available GitHub, Cloudflare, and file connectors for this turn.
- [ ] Identify whether GitHub write operations are available or only read-only repository search.
- [ ] Do not assume prior private-chat memory is present.

## Phase 1 — canonical bootstrap
- [ ] Read latest ai-determinism-engine main HEAD.
- [ ] Read AGENTS.md.
- [ ] Read ORCHESTRATION_MEMORY.md (prefer targeted ranges/index before full hydration).
- [ ] Read CHATGPT_AGENT_PROFILE.md.
- [ ] Read MEMORY_CONTEXT_ARCHITECTURE.md.
- [ ] Read memory&context/README.md, INDEX.md, latest-context.json, and repository catalog.
- [ ] Read private project-memory-and-database README, INDEX, and DATA_HANDLING policy.
- [ ] Retrieve only relevant prior bubble records and project notes.

## Phase 2 — GitHub portfolio and collaboration
- [ ] Refresh repositories visible to the current GitHub connection.
- [ ] Compare inventory to the last catalog snapshot.
- [ ] Inspect relevant open handoff Issues, PRs, CI jobs, artifacts, and latest comments.
- [ ] For Arena sessions, accept the generated arena/<session-id>-<repo> branch; do not rename it.
- [ ] Record base branch and commit SHA before writing.

## Phase 3 — classify and act
- [ ] Separate Verified / Reported / Hypothesis / Deprecated.
- [ ] Define task goal, DAG, dependencies, risk, side effects, approval needs, and validation.
- [ ] Execute free-first and use bounded retries with idempotency.
- [ ] On each user bubble, create a distinct folder record if write tools and authorization are available.
- [ ] Keep sensitive/raw content inside the private vault only.

## Phase 4 — checkpoint
- [ ] Verify every created/updated file by reading it back.
- [ ] Record exact commit, PR, Issue, CI, test, and artifact IDs.
- [ ] State memory capture status as VERIFIED, PARTIAL, or BLOCKED.
- [ ] Update canonical memory only for durable decisions or milestones.

## No-false-automation rule

No system in this deployment is currently subscribed to native ChatGPT user-message events. A new-chat bootstrap can be instructed through Custom Instructions, and the agent can write records during a tool-enabled turn, but neither guarantees capture when the connector is unavailable or a message is never followed by an agent tool action.