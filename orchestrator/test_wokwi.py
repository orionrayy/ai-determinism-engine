from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ORCHESTRATOR_DIR = Path(__file__).resolve().parent
if str(_ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_ORCHESTRATOR_DIR))

import wokwi
import orchestrator as core
from effect_contract import resolve_effect_contract


class WokwiGoalParsingTests(unittest.TestCase):
    def test_detects_explicit_simulation_goal(self):
        self.assertTrue(wokwi.is_wokwi_simulation_goal(
            "Run Wokwi simulation project_path=examples/demo timeout_ms=30000"
        ))
        self.assertTrue(wokwi.is_wokwi_simulation_goal(
            "jalankan simulasi firmware lewat wokwi-cli"
        ))
        self.assertFalse(wokwi.is_wokwi_simulation_goal(
            "Review the Wokwi integration architecture"
        ))

    def test_parses_bounded_directives(self):
        parsed = wokwi.parse_wokwi_directives(
            "Run Wokwi simulation project_path=examples/demo timeout_ms=45000 "
            "expect_text=BOOT_OK fail_text=PANIC scenario=scenarios/boot.yaml"
        )
        self.assertEqual(parsed["project_path"], "examples/demo")
        self.assertEqual(parsed["timeout_ms"], 45000)
        self.assertEqual(parsed["expect_text"], "BOOT_OK")
        self.assertEqual(parsed["fail_text"], "PANIC")
        self.assertEqual(parsed["scenario"], "scenarios/boot.yaml")

    def test_rejects_over_budget_timeout(self):
        with self.assertRaisesRegex(wokwi.WokwiExecutionError, "between 1000 and 60000"):
            wokwi.parse_wokwi_directives("Run Wokwi simulation timeout_ms=60001")


class WokwiProjectValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root / "examples" / "demo"
        (self.project / "src").mkdir(parents=True)
        (self.project / "build").mkdir()
        (self.project / "build" / "firmware.bin").write_bytes(b"firmware")
        (self.project / "build" / "firmware.elf").write_bytes(b"elf")
        (self.project / "wokwi.toml").write_text(
            "[wokwi]\nversion = 1\nfirmware = 'build/firmware.bin'\nelf = 'build/firmware.elf'\n",
            encoding="utf-8",
        )
        (self.project / "diagram.json").write_text(
            json.dumps({
                "version": 1,
                "parts": [{"type": "board-esp32-devkit-c-v4", "id": "esp", "attrs": {}}],
                "connections": [],
            }),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_validates_project_and_firmware_paths(self):
        project, metadata = wokwi.validate_project(
            self.root, "examples/demo", ""
        )
        self.assertEqual(project, self.project.resolve())
        self.assertEqual(metadata["firmware"], "build/firmware.bin")
        self.assertEqual(metadata["part_count"], 1)

    def test_rejects_repository_path_traversal(self):
        with self.assertRaisesRegex(wokwi.WokwiExecutionError, "stay inside"):
            wokwi.validate_project(self.root, "../outside", "")

    def test_rejects_missing_compiled_firmware(self):
        (self.project / "build" / "firmware.bin").unlink()
        with self.assertRaisesRegex(wokwi.WokwiExecutionError, "firmware is missing"):
            wokwi.validate_project(self.root, "examples/demo", "")

    def test_rejects_unsupported_or_malformed_diagram(self):
        (self.project / "diagram.json").write_text('{"version":2,"parts":[],"connections":[]}')
        with self.assertRaisesRegex(wokwi.WokwiExecutionError, "version = 1"):
            wokwi.validate_project(self.root, "examples/demo", "")

    def test_scenario_must_exist_inside_project(self):
        with self.assertRaisesRegex(wokwi.WokwiExecutionError, "scenario is missing"):
            wokwi.validate_project(self.root, "examples/demo", "scenarios/missing.yaml")


class WokwiExecutionTests(unittest.TestCase):
    def _fixture(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        project = root / "examples" / "demo"
        (project / "build").mkdir(parents=True)
        (project / "build" / "firmware.bin").write_bytes(b"firmware")
        (project / "wokwi.toml").write_text(
            "[wokwi]\nversion = 1\nfirmware = 'build/firmware.bin'\n",
            encoding="utf-8",
        )
        (project / "diagram.json").write_text(
            json.dumps({
                "version": 1,
                "parts": [{"type": "board-esp32-devkit-c-v4", "id": "esp"}],
                "connections": [],
            }),
            encoding="utf-8",
        )
        node = SimpleNamespace(
            id="n01-wokwi-simulate",
            input={
                "workflow_id": "wf-test",
                "project_path": "examples/demo",
                "timeout_ms": 30000,
                "expect_text": "BOOT_OK",
            },
        )
        return temp, root, project, node

    def test_missing_token_fails_closed_before_cli(self):
        temp, root, _, node = self._fixture()
        self.addCleanup(temp.cleanup)
        with patch.dict(os.environ, {}, clear=True), patch.object(
            wokwi.shutil, "which", return_value="/usr/bin/wokwi-cli"
        ), patch.object(wokwi, "run_cli") as runner:
            with self.assertRaisesRegex(wokwi.WokwiExecutionError, "WOKWI_CLI_TOKEN"):
                wokwi.execute_wokwi_simulation(node, root)
        runner.assert_not_called()

    def test_token_format_is_validated_without_disclosing_value(self):
        temp, root, _, node = self._fixture()
        self.addCleanup(temp.cleanup)
        with patch.dict(os.environ, {"WOKWI_CLI_TOKEN": "not-a-real-token"}, clear=True), patch.object(
            wokwi.shutil, "which", return_value="/usr/bin/wokwi-cli"
        ), patch.object(wokwi, "run_cli") as runner:
            with self.assertRaisesRegex(wokwi.WokwiExecutionError, "missing or invalid") as raised:
                wokwi.execute_wokwi_simulation(node, root)
        self.assertNotIn("not-a-real-token", str(raised.exception))
        runner.assert_not_called()

    def test_success_checks_serial_monitor_and_writes_sanitized_artifact(self):
        temp, root, project, node = self._fixture()
        self.addCleanup(temp.cleanup)
        token = "wok_" + "A" * 40

        def fake_run(command, *, cwd, env, timeout_seconds):
            if "--version" in command:
                return 0, "wokwi-cli v0.29.1"
            log_index = command.index("--serial-log-file") + 1
            log_path = Path(cwd) / command[log_index]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("BOOT_OK\nREADY\n", encoding="utf-8")
            self.assertNotIn(token, " ".join(command))
            return 0, "simulation completed"

        with patch.dict(os.environ, {"WOKWI_CLI_TOKEN": token}, clear=True), patch.object(
            wokwi.shutil, "which", return_value="/usr/bin/wokwi-cli"
        ), patch.object(wokwi, "run_cli", side_effect=fake_run):
            result = wokwi.execute_wokwi_simulation(node, root)

        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["serial_log_sha256"])
        self.assertTrue((root / result["serial_log_file"]).is_file())
        self.assertIn("BOOT_OK", (root / result["serial_log_file"]).read_text())
        self.assertNotIn(token, (root / result["serial_log_file"]).read_text())

    def test_uncertain_nonzero_exit_is_never_reported_as_success(self):
        temp, root, project, node = self._fixture()
        self.addCleanup(temp.cleanup)
        token = "wok_" + "B" * 40

        def fake_run(command, *, cwd, env, timeout_seconds):
            if "--version" in command:
                return 0, "wokwi-cli v0.29.1"
            log_index = command.index("--serial-log-file") + 1
            log_path = Path(cwd) / command[log_index]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("BOOT_OK\n", encoding="utf-8")
            return 2, "authorization or simulation error"

        with patch.dict(os.environ, {"WOKWI_CLI_TOKEN": token}, clear=True), patch.object(
            wokwi.shutil, "which", return_value="/usr/bin/wokwi-cli"
        ), patch.object(wokwi, "run_cli", side_effect=fake_run):
            with self.assertRaises(wokwi.WokwiExecutionError) as raised:
                wokwi.execute_wokwi_simulation(node, root)
        self.assertTrue(raised.exception.uncertain)

    def test_existing_log_is_not_overwritten(self):
        temp, root, project, node = self._fixture()
        self.addCleanup(temp.cleanup)
        identity = __import__("hashlib").sha256(
            b"wf-test:n01-wokwi-simulate"
        ).hexdigest()[:16]
        existing = project / ".orchestrator-artifacts" / f"wokwi-serial-{identity}.log"
        existing.parent.mkdir(parents=True, exist_ok=True)
        existing.write_text("OLD EVIDENCE\\n", encoding="utf-8")
        token = "wok_" + "C" * 40

        with patch.dict(os.environ, {"WOKWI_CLI_TOKEN": token}, clear=True), patch.object(
            wokwi.shutil, "which", return_value="/usr/bin/wokwi-cli"
        ), patch.object(wokwi, "run_cli") as runner:
            with self.assertRaisesRegex(wokwi.WokwiExecutionError, "Refusing to overwrite"):
                wokwi.execute_wokwi_simulation(node, root)
        self.assertEqual(existing.read_text(), "OLD EVIDENCE\\n")
        runner.assert_not_called()


    def test_capability_is_free_gated_and_never_retryable(self):
        registry = json.loads(
            (Path(__file__).resolve().parent / "tools.json").read_text(encoding="utf-8")
        )
        spec = registry["wokwi_cli"]
        contract = resolve_effect_contract(
            SimpleNamespace(tool="wokwi_cli", input={}),
            registry,
        )
        self.assertTrue(spec["free_tier"])
        self.assertEqual(spec["required_env"], "WOKWI_CLI_TOKEN")
        self.assertEqual(spec["max_timeout_ms"], 60000)
        self.assertIn("simulation_quota", spec["side_effects"])
        self.assertEqual(contract.retry, "blocked")
        self.assertEqual(contract.reconciliation, "none")
        self.assertEqual(contract.identity, "engine")

    def test_explicit_goal_routes_to_one_wokwi_node(self):
        registry = json.loads(
            (Path(__file__).resolve().parent / "tools.json").read_text(encoding="utf-8")
        )
        nodes = core.deterministic_plan(
            "Run Wokwi simulation project_path=examples/demo timeout_ms=20000 expect_text=BOOT_OK",
            registry,
            live=False,
        )
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].tool, "wokwi_cli")
        self.assertEqual(nodes[0].capability, "wokwi")
        self.assertEqual(nodes[0].max_retries, 0)
        self.assertEqual(nodes[0].input["project_path"], "examples/demo")
        self.assertEqual(nodes[0].input["timeout_ms"], 20000)
        self.assertEqual(nodes[0].input["expect_text"], "BOOT_OK")

    def test_live_plan_fails_with_actionable_missing_secret_message(self):
        registry = json.loads(
            (Path(__file__).resolve().parent / "tools.json").read_text(encoding="utf-8")
        )
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "configure WOKWI_CLI_TOKEN"):
                core.deterministic_plan("Run Wokwi simulation", registry, live=True)


    def test_requires_explicit_expected_serial_text(self):
        temp, root, _, node = self._fixture()
        self.addCleanup(temp.cleanup)
        node.input["expect_text"] = ""
        with self.assertRaisesRegex(wokwi.WokwiExecutionError, "expect_text is required"):
            wokwi.execute_wokwi_simulation(node, root)



if __name__ == "__main__":
    unittest.main()
