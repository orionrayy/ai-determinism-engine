#!/usr/bin/env python3
"""Offline readiness audit for the AI orchestration control plane.

This tool inspects repository-local configuration only. It never calls provider
APIs, prints secret values, starts workers, or changes remote resources.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "1.0"


def _read(root: Path, relative: str) -> str:
    try:
        return (root / relative).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def _exists(root: Path, relative: str) -> bool:
    return (root / relative).is_file()


def _check(
    check_id: str,
    title: str,
    status: str,
    maturity: str,
    evidence: list[str],
    gap: str,
    next_action: str,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "title": title,
        "status": status,
        "maturity": maturity,
        "evidence": sorted(set(evidence)),
        "gap": gap,
        "next_action": next_action,
    }


def audit_repository(
    root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return a privacy-safe, repository-local readiness report."""
    base = Path(root or Path(__file__).resolve().parents[1]).resolve()
    env = dict(os.environ if environ is None else environ)
    checks: list[dict[str, Any]] = []

    orchestrator_workflow = _read(base, ".github/workflows/orchestrator.yml")
    continuation_workflow = _read(base, ".github/workflows/orchestrator-continuation.yml")
    test_workflow = _read(base, ".github/workflows/orchestrator-tests.yml")
    trigger_paths = [
        ".github/workflows/orchestrator.yml",
        ".github/workflows/orchestrator-continuation.yml",
        ".github/workflows/orchestrator-tests.yml",
    ]
    triggers_ready = (
        all(_exists(base, path) for path in trigger_paths)
        and "workflow_dispatch:" in orchestrator_workflow
        and "repository_dispatch:" in orchestrator_workflow
        and "schedule:" in orchestrator_workflow
        and 'workflows: ["AI Orchestrator"]' in continuation_workflow
        and "workflow_dispatch:" in test_workflow
    )
    checks.append(_check(
        "github_actions_bootstrap",
        "GitHub Actions execution bootstrap",
        "ready" if triggers_ready else "blocked",
        "repository-configured" if triggers_ready else "incomplete",
        [path for path in trigger_paths if _exists(base, path)],
        "A repository workflow file or required trigger is missing." if not triggers_ready
        else "The repository defines manual, event, scheduled-recovery and continuation entry points; remote runner execution is not probed by this offline audit.",
        "Restore the missing workflow/trigger, then execute a harmless dry-run from GitHub Actions." if not triggers_ready
        else "Run the manual dry-run acceptance workflow and inspect its run summary.",
    ))

    core_source = _read(base, "orchestrator/orchestrator.py")
    registry_source = _read(base, "orchestrator/tools.json")
    free_mode = 'ORCHESTRATOR_FREE_ONLY: "true"' in orchestrator_workflow
    budget_gate = "reserve_llm_call" in core_source and "gemini_model_allowed" in core_source
    checks.append(_check(
        "hard_free_policy",
        "Hard-free provider and LLM budget gate",
        "ready" if free_mode and budget_gate else "blocked",
        "workflow-enforced" if free_mode and budget_gate else "not-enforced",
        [
            ".github/workflows/orchestrator.yml",
            "orchestrator/orchestrator.py",
            "orchestrator/tools.json",
        ],
        "The workflow does not enforce hard-free mode or the core LLM budget/model gate is missing."
        if not (free_mode and budget_gate)
        else "The main workflow pins ORCHESTRATOR_FREE_ONLY=true and the core contains LLM call budgeting/model allowlist checks. This does not certify third-party usage as unlimited.",
        "Restore the hard-free workflow environment and provider/model allowlist checks." if not (free_mode and budget_gate)
        else "Keep hard-free mode enabled and review external provider quotas before each new adapter.",
    ))

    state_path = base / ".orchestrator/state.json"
    state_format = "missing"
    workflow_count = 0
    state_error = ""
    if state_path.is_file():
        try:
            state_data = json.loads(state_path.read_text(encoding="utf-8"))
            state_format = str(state_data.get("storage_format") or "legacy")
            workflows = state_data.get("workflows", {})
            if not isinstance(workflows, dict):
                raise ValueError("workflows must be an object")
            workflow_count = len(workflows)
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError, ValueError) as exc:
            state_error = type(exc).__name__ + ": " + str(exc)[:160]
    encrypted_adapter = _exists(base, "orchestrator/state_branch.mjs")
    encryption_key_present = bool(env.get("ORCHESTRATOR_STATE_ENCRYPTION_KEY", "").strip())
    state_valid = state_path.is_file() and not state_error and state_format == "sharded-v1"
    if not state_valid:
        state_status = "blocked"
        state_gap = "The current state file is missing, malformed, or not in the expected sharded format."
    else:
        state_status = "partial"
        state_gap = (
            "Workflow state is committed under the public repository. "
            "The encrypted state-branch adapter is not part of this branch's default source, "
            "so confidentiality depends on the durable payload sanitizer and repository visibility."
        )
        if encrypted_adapter and encryption_key_present:
            state_gap = "Encrypted state adapter and key are configured locally, but hosted restore/persist and ciphertext-only verification still require a real Actions run."
    checks.append(_check(
        "durable_state_security",
        "Durable state and confidentiality",
        state_status,
        "encrypted-branch-configured-unverified" if encrypted_adapter and encryption_key_present
        else "git-sharded-state",
        [".orchestrator/state.json"] + (["orchestrator/state_branch.mjs"] if encrypted_adapter else []),
        state_gap + (f" Current persisted workflow count: {workflow_count}." if state_valid else f" State parse detail: {state_error}"),
        "Complete the encrypted-state migration only after the repository Actions secret is configured; test restore in a separate runner and verify the remote state branch contains ciphertext only.",
    ))

    contract_source = _read(base, "orchestrator/enterprise_runtime/contracts.py")
    enterprise_files = [
        "orchestrator/enterprise_runtime/queue.py",
        "orchestrator/enterprise_runtime/state.py",
        "orchestrator/enterprise_runtime/workers.py",
        "orchestrator/enterprise_runtime/admission.py",
        "orchestrator/enterprise_runtime/skills.py",
        "orchestrator/enterprise_runtime/telemetry.py",
        "orchestrator/enterprise_runtime/scale.py",
    ]
    protocol_names = [
        "ArtifactStore", "WorkflowStore", "EventStore", "LeaseStore",
        "EffectStore", "CapabilityRegistry",
    ]
    protocols_present = all(f"class {name}(Protocol)" in contract_source for name in protocol_names)
    modules_present = all(_exists(base, path) for path in enterprise_files)
    runtime_integrated = any(
        token in core_source
        for token in ("SQLiteTaskQueue", "SegmentedWorkflowStore", "LongLivedWorker")
    )
    checks.append(_check(
        "enterprise_runtime_fabric",
        "Portable enterprise-runtime contracts and adapters",
        "ready" if protocols_present and modules_present and runtime_integrated else "partial",
        "reference-only" if not runtime_integrated else "core-integrated",
        ["orchestrator/enterprise_runtime/contracts.py"] + [p for p in enterprise_files if _exists(base, p)],
        "Reference modules and local tests exist, but the core GitHub Actions scheduler does not consume the queue/worker/state-store fabric as its production execution path."
        if protocols_present and modules_present and not runtime_integrated
        else ("One or more portable contracts/adapters are missing." if not (protocols_present and modules_present)
              else "Core integration exists; this static audit does not prove remote worker operation."),
        "Implement one adapter at a time behind these protocols, starting with queue/store conformance, then prove lease expiry, fenced result commit and crash recovery across separate processes.",
    ))

    cp_url = env.get("ORCHESTRATOR_CONTROL_PLANE_URL", "").strip()
    cp_secret = env.get("ORCHESTRATOR_CONTROL_PLANE_SECRET", "").strip()
    cp_source_present = _exists(base, "orchestrator/control_plane.py") and _exists(base, "control-plane/cloudflare/src/worker.js")
    if bool(cp_url) != bool(cp_secret):
        cp_status, cp_maturity = "blocked", "incomplete-credentials"
        cp_gap = "Only one of the control-plane URL/secret pair is configured. Values are intentionally not reported."
    elif cp_url and cp_secret:
        cp_status, cp_maturity = "partial", "configured-not-probed"
        cp_gap = "Control-plane endpoint and secret are present, but this offline audit does not perform an authenticated health check."
    else:
        cp_status, cp_maturity = "unverified", "source-only"
        cp_gap = "The client and Worker source exist, but no authenticated endpoint is configured in this execution environment."
    checks.append(_check(
        "distributed_control_plane",
        "Distributed control-plane runtime",
        cp_status,
        cp_maturity,
        ["orchestrator/control_plane.py", "control-plane/cloudflare/src/worker.js"] if cp_source_present else [],
        cp_gap,
        "Map the repository to an exact staging Worker and state/coordination resources, then run authenticated health, binding and lease/CAS tests. Do not use an unrelated Pages project.",
    ))

    browser_workflow = _read(base, ".github/workflows/playwright-remote-wokwi.yml")
    browser_script_present = _exists(base, "tooling/playwright-free-first/scripts/inspect-wokwi.mjs")
    browser_ready = bool(browser_workflow) and browser_script_present
    checks.append(_check(
        "browser_automation",
        "Browser automation",
        "partial" if browser_ready else "blocked",
        "remote-read-only-wokwi" if browser_ready else "not-configured",
        [p for p in [
            ".github/workflows/playwright-remote-wokwi.yml",
            "tooling/playwright-free-first/scripts/inspect-wokwi.mjs",
        ] if _exists(base, p)],
        "The current GitHub-hosted browser path is read-only and Wokwi-scoped. It does not authenticate, edit projects, modify firmware/wiring, or start simulations; a local MCP foundation is not the same as a hosted ChatGPT Free connector.",
        "Keep browser tasks read-only by default. For state-changing automation, implement a separate reviewed adapter with URL allowlists, untrusted-page-content isolation, scoped permissions and exact-intent approval.",
    ))

    capture_present = _exists(base, "memory&context/tools/capture_bubble.py")
    memory_workflow_present = _exists(base, ".github/workflows/memory-context-validation.yml")
    memory_architecture = _read(base, "MEMORY_CONTEXT_ARCHITECTURE.md")
    native_hook_absent = any(token in memory_architecture.lower() for token in (
        "no verified always-on native-chat webhook",
        "no verified always-on native chat",
        "native-chat webhook",
    ))
    memory_ready = capture_present and memory_workflow_present
    checks.append(_check(
        "persistent_context_capture",
        "Persistent context and per-bubble memory",
        "partial" if memory_ready else "blocked",
        "agent-mediated" if memory_ready and native_hook_absent else "capture-tool-only",
        ["memory&context/tools/capture_bubble.py", ".github/workflows/memory-context-validation.yml"] if memory_ready else [],
        "Capture, sanitization, digesting and validation exist, but native ChatGPT does not expose a verified always-on event hook in this deployment. A tool-enabled turn must explicitly capture each bubble.",
        "Retain one idempotent record per bubble, run schema/hash validation, and report BLOCKED/PARTIAL whenever a write connector is unavailable. Use user-exported history for reviewed backfill.",
    ))

    bridge = _read(base, "ARENA_CHATGPT_AGENT_BRIDGE.md")
    bridge_present = bool(bridge)
    checks.append(_check(
        "agent_handoff",
        "Arena–ChatGPT collaboration bridge",
        "partial" if bridge_present else "blocked",
        "pull-based" if bridge_present else "not-configured",
        ["ARENA_CHATGPT_AGENT_BRIDGE.md"] if bridge_present else [],
        "The GitHub issue/PR handoff is durable, but private Arena and ChatGPT sessions cannot directly wake or invoke one another.",
        "Use stable handoff issues, claims, branch/PR evidence and read-back checkpoints. Do not advertise real-time agent-to-agent invocation.",
    ))

    telemetry_source = _read(base, "orchestrator/enterprise_runtime/telemetry.py")
    scale_source = _read(base, "orchestrator/enterprise_runtime/scale.py")
    telemetry_ready = "class JsonlTelemetrySink" in telemetry_source
    scale_ready = all(token in scale_source for token in ("def run_w1", "def run_w2", "def run_w3"))
    checks.append(_check(
        "observability_and_scale",
        "Observability and scale proof",
        "partial" if telemetry_ready and scale_ready else "blocked",
        "jsonl-and-local-reference-campaigns" if telemetry_ready and scale_ready else "incomplete",
        [p for p, ok in [
            ("orchestrator/enterprise_runtime/telemetry.py", telemetry_ready),
            ("orchestrator/enterprise_runtime/scale.py", scale_ready),
        ] if ok],
        "JSONL/OTel-compatible event fields and deterministic W1–W3 local campaigns exist. They do not provide a deployed metrics collector, live saturation dashboard, multi-region partition test or enterprise throughput guarantee.",
        "Persist bounded event summaries, correlate workflow/task/worker traces, add a small operational dashboard, and publish throughput only after repeatable multi-process and remote-failure campaigns.",
    ))

    statuses = [item["status"] for item in checks]
    overall = "blocked" if "blocked" in statuses else "partial" if any(s in {"partial", "unverified"} for s in statuses) else "ready"
    counts = {name: sum(1 for s in statuses if s == name) for name in ("ready", "partial", "blocked", "unverified")}
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "repository-local static audit; no provider API calls or live side effects",
        "repository_root": str(base),
        "overall_status": overall,
        "summary": counts,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Orchestration Readiness Audit",
        "",
        f"- Overall: **{report['overall_status'].upper()}**",
        f"- Scope: {report['scope']}",
        f"- Checks: {summary['ready']} ready, {summary['partial']} partial, "
        f"{summary['blocked']} blocked, {summary['unverified']} unverified",
        "",
        "| Capability | Status | Maturity |",
        "|---|---|---|",
    ]
    for item in report["checks"]:
        lines.append(f"| {item['title']} | {item['status']} | {item['maturity']} |")
    for item in report["checks"]:
        lines.extend([
            "",
            f"## {item['title']}",
            "",
            f"**Gap:** {item['gap']}",
            "",
            f"**Next action:** {item['next_action']}",
            "",
            f"**Evidence:** {', '.join(item['evidence']) or 'none'}",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    parser.add_argument("--output", type=Path, help="optional report path; never written by default")
    parser.add_argument("--strict", action="store_true", help="return non-zero when any check is not ready")
    args = parser.parse_args()

    report = audit_repository(args.root)
    if args.format == "json":
        rendered = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    elif args.format == "markdown":
        rendered = render_markdown(report)
    else:
        rendered = (
            f"Overall: {report['overall_status']}\n"
            f"Ready: {report['summary']['ready']} | Partial: {report['summary']['partial']} | "
            f"Blocked: {report['summary']['blocked']} | Unverified: {report['summary']['unverified']}\n"
            + "\n".join(
                f"- {item['id']}: {item['status']} ({item['maturity']})"
                for item in report["checks"]
            )
        ) + "\n"

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_name(args.output.name + ".tmp")
        temp.write_text(rendered, encoding="utf-8")
        temp.replace(args.output)
    else:
        print(rendered, end="")

    if args.strict and report["overall_status"] != "ready":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
