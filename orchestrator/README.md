# AI Orchestrator Core — Free Execution Path

This is a no-builder-quota control plane.

Architecture: **goal → DAG planner → state machine → execution adapters → validation → retry → checkpoint → persistent state**

The GitHub Actions runner is the execution worker. State is kept in `.orchestrator/state.json`, so a separate workflow SaaS is not required. Long DAGs run one node per worker run; `.github/workflows/orchestrator-continuation.yml` dispatches the next node only after the previous worker has completed and pushed state.

## Modes

- Dry-run is the default and has no external side effects.
- Live execution is persisted in the workflow state; scheduled runs can therefore resume a previously-live workflow.
- `ORCHESTRATOR_FREE_ONLY=true` is the default safety mode. It blocks OpenAI, Firecrawl, and generic webhook adapters during live execution so the runner cannot create an unexpected API bill.
- Free live execution can use Gemini (Free Tier), Wikipedia, GitHub Actions, and GitHub APIs. Deployment/publishing that requires an external paid API remains blocked until a free-compatible adapter is configured.
- High-risk nodes (for example deploy/publish) pause for explicit approval unless the run is invoked with `approve_high_risk=true`.

## LLM backends

- `GEMINI_API_KEY` enables the primary Gemini adapter. Google currently lists Gemini 3.8 Flash as free-of-charge at the standard API tier.
- `OPENAI_API_KEY` is an optional fallback.
- `ORCHESTRATOR_WEBHOOK_URL` for a generic HTTPS tool gateway.
- `ORCHESTRATOR_WEBHOOK_SECRET` for bearer authentication to that gateway.

A ChatGPT subscription does not itself provide an OpenAI API key or API billing.

## Triggers

- Manual: Actions → AI Orchestrator → Run workflow.
- Event-driven: `repository_dispatch` type `orchestrator.event` with payload `{ "goal": "..." }`.
- Scheduled: every 15 minutes for recovery of stalled/running workflows.

## Connector boundary

GitHub Actions cannot directly invoke the ChatGPT-installed connector catalog (Firecrawl, Notion, Figma, Canva, etc.). Those services need their own API credentials or a webhook gateway. The state machine is connector-agnostic and the adapters can be expanded without changing orchestration semantics.

## Alternative visual engines

Activepieces and Windmill both have free/open-source paths; n8n also publishes a self-hosted Community Edition. For a zero-new-builder-dependency route, this repository uses GitHub Actions instead.


## Repository-local skill routing

The planner adds deterministic intent hints from `.agents/skills/catalog.json`. After planning or fallback, the orchestrator verifies and authorizes the selected skill context before adding it to relevant LLM nodes.

- **Hallmark v2.0.0** handles website/front-end/UI design, responsive behavior, accessibility, and visual review.
- **Document Craft v1.0.0** handles makalah/academic papers, essays, practicum/lab reports, internship/PKL reports, proposals and professional documents. It prioritizes natural, specific prose, authentic author voice when supplied, and strict evidence/citation integrity.

The router verifies the prompt file against a pinned Git blob SHA, creates a `SkillManifest`, registers and authorizes it through `enterprise_runtime.SkillRegistry`, then injects its text only into matching LLM nodes. Context is guidance, not executable code. Routing is local and free-first; it does not invoke an external API. Mixed writing/UI tasks are routed by node role, capability and instruction so unrelated guidance is not applied indiscriminately.

"Humanized" means readable, non-formulaic, evidence-grounded writing; it does not mean fabricating experiences or evading AI-detection systems. Missing practicum observations, measurements, quotes and citations must be identified rather than invented.


## Runtime maturity and readiness

The current GitHub Actions path is the working $0 bootstrap and fallback execution fabric. It is not a persistent worker service. The modules under `enterprise_runtime/` provide portable reference implementations and contract seams for queues, segmented state, workers, admission, skills and telemetry; they are not all wired into the production scheduler.

Run the offline readiness doctor:

```bash
python -m orchestrator.readiness_audit
python -m orchestrator.readiness_audit --format markdown
python -m orchestrator.readiness_audit --format json
```

The doctor checks repository-local configuration only. It does not call Cloudflare/Gemini/GitHub APIs, start workers, inspect secret values, or certify remote runtime health. Expect `partial`, `blocked`, and `unverified` statuses until the separate acceptance gates in [ORCHESTRATION_GAP_REMEDIATION.md](../docs/ORCHESTRATION_GAP_REMEDIATION.md) pass.

### Important boundaries

- Do not use the public Git-backed workflow-state path for sensitive live payloads. The encrypted state-branch migration requires an out-of-band `ORCHESTRATOR_STATE_ENCRYPTION_KEY` and separate-runner restore/persist verification.
- ChatGPT Free cannot currently attach a custom local stdio MCP server. The local Playwright MCP foundation is not a hosted ChatGPT integration.
- The remote Wokwi Playwright workflow is read-only browser inspection. It does not edit or save projects or start simulations.
- A connected Cloudflare account is not proof of a runtime deployment. Verify exact repository/resource mapping, bindings, health and recovery before treating any Worker as active.
- GitHub-hosted standard runners are free for public repositories, but artifacts/cache and external provider quotas remain bounded.
