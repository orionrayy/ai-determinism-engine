import tempfile
import unittest
from pathlib import Path

import sys
from pathlib import Path

_ORCHESTRATOR_DIR = Path(__file__).resolve().parent
if str(_ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_ORCHESTRATOR_DIR))

from readiness_audit import audit_repository, render_markdown


class ReadinessAuditTests(unittest.TestCase):
    def build_fixture(self, root: Path) -> None:
        (root / ".github/workflows").mkdir(parents=True)
        (root / ".orchestrator").mkdir()
        (root / "orchestrator/enterprise_runtime").mkdir(parents=True)
        (root / "memory&context/tools").mkdir(parents=True)
        (root / ".agents/skills").mkdir(parents=True)

        (root / ".github/workflows/orchestrator.yml").write_text(
            "on:\n  workflow_dispatch:\n  repository_dispatch:\n  schedule:\n"
            '    - cron: "*/15 * * * *"\n'
            'env:\n  ORCHESTRATOR_FREE_ONLY: "true"\n',
            encoding="utf-8",
        )
        (root / ".github/workflows/orchestrator-continuation.yml").write_text(
            'on:\n  workflow_run:\n    workflows: ["AI Orchestrator"]\n',
            encoding="utf-8",
        )
        (root / ".github/workflows/orchestrator-tests.yml").write_text(
            "on:\n  workflow_dispatch:\n", encoding="utf-8"
        )
        (root / ".orchestrator/state.json").write_text(
            '{"version":4,"storage_format":"sharded-v1","workflows":{}}',
            encoding="utf-8",
        )
        (root / "orchestrator/orchestrator.py").write_text(
            "def reserve_llm_call(): pass\ndef gemini_model_allowed(): pass\n",
            encoding="utf-8",
        )
        (root / "orchestrator/tools.json").write_text("{}", encoding="utf-8")
        (root / "orchestrator/enterprise_runtime/contracts.py").write_text(
            "\n".join(f"class {name}(Protocol): ..." for name in (
                "ArtifactStore", "WorkflowStore", "EventStore", "LeaseStore",
                "EffectStore", "CapabilityRegistry"
            )),
            encoding="utf-8",
        )
        for name in ("queue.py", "state.py", "workers.py", "admission.py",
                     "skills.py", "telemetry.py", "scale.py"):
            (root / "orchestrator/enterprise_runtime" / name).write_text(
                "# reference module\n", encoding="utf-8"
            )
        (root / "orchestrator/enterprise_runtime/telemetry.py").write_text(
            "class JsonlTelemetrySink: pass\n", encoding="utf-8"
        )
        (root / "orchestrator/enterprise_runtime/scale.py").write_text(
            "def run_w1(): pass\ndef run_w2(): pass\ndef run_w3(): pass\n",
            encoding="utf-8",
        )
        (root / "memory&context/tools/capture_bubble.py").write_text(
            "# capture\n", encoding="utf-8"
        )
        (root / ".github/workflows/memory-context-validation.yml").write_text(
            "name: memory\n", encoding="utf-8"
        )
        (root / "MEMORY_CONTEXT_ARCHITECTURE.md").write_text(
            "No verified always-on native-chat webhook is available.\n",
            encoding="utf-8",
        )
        (root / "ARENA_CHATGPT_AGENT_BRIDGE.md").write_text(
            "# Pull-based bridge\n", encoding="utf-8"
        )
        (root / ".github/workflows/playwright-remote-wokwi.yml").write_text(
            "name: remote browser\n", encoding="utf-8"
        )
        (root / "tooling/playwright-free-first/scripts").mkdir(parents=True)
        (root / "tooling/playwright-free-first/scripts/inspect-wokwi.mjs").write_text(
            "// readonly\n", encoding="utf-8"
        )
        (root / "orchestrator/control_plane.py").write_text(
            "# client\n", encoding="utf-8"
        )
        (root / "control-plane/cloudflare/src").mkdir(parents=True)
        (root / "control-plane/cloudflare/src/worker.js").write_text(
            "// worker\n", encoding="utf-8"
        )

    def test_audit_classifies_reference_runtime_without_claiming_production(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_fixture(root)
            report = audit_repository(root, environ={})
            checks = {item["id"]: item for item in report["checks"]}
            self.assertEqual(checks["github_actions_bootstrap"]["status"], "ready")
            self.assertEqual(checks["hard_free_policy"]["status"], "ready")
            self.assertEqual(checks["durable_state_security"]["status"], "partial")
            self.assertEqual(checks["enterprise_runtime_fabric"]["status"], "partial")
            self.assertEqual(checks["distributed_control_plane"]["status"], "unverified")
            self.assertEqual(report["overall_status"], "partial")
            self.assertIn("not consume", checks["enterprise_runtime_fabric"]["gap"])

    def test_incomplete_control_plane_credentials_are_blocked_without_echo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_fixture(root)
            report = audit_repository(root, environ={
                "ORCHESTRATOR_CONTROL_PLANE_URL": "https://example.invalid",
                "ORCHESTRATOR_CONTROL_PLANE_SECRET": "",
            })
            check = next(x for x in report["checks"] if x["id"] == "distributed_control_plane")
            self.assertEqual(check["status"], "blocked")
            rendered = render_markdown(report)
            self.assertNotIn("example.invalid", rendered)
            self.assertNotIn("SECRET", rendered)

    def test_malformed_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_fixture(root)
            (root / ".orchestrator/state.json").write_text("{not-json", encoding="utf-8")
            report = audit_repository(root, environ={})
            check = next(x for x in report["checks"] if x["id"] == "durable_state_security")
            self.assertEqual(check["status"], "blocked")
            self.assertIn("JSONDecodeError", check["gap"])

    def test_missing_enterprise_protocol_is_not_reported_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_fixture(root)
            (root / "orchestrator/enterprise_runtime/contracts.py").write_text(
                "class ArtifactStore(Protocol): ...\n", encoding="utf-8"
            )
            report = audit_repository(root, environ={})
            check = next(x for x in report["checks"] if x["id"] == "enterprise_runtime_fabric")
            self.assertEqual(check["status"], "partial")
            self.assertIn("missing", check["gap"])

    def test_report_has_no_environment_secret_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_fixture(root)
            secret = "very-secret-test-value"
            report = audit_repository(root, environ={
                "ORCHESTRATOR_CONTROL_PLANE_URL": "https://example.invalid",
                "ORCHESTRATOR_CONTROL_PLANE_SECRET": secret,
            })
            self.assertNotIn(secret, render_markdown(report))


if __name__ == "__main__":
    unittest.main()
