import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


from scheduled_recovery import (
    DEFAULT_STALE_SECONDS,
    ACTIVE_RUN_STATUSES,
    FEDERATION_STALE_SECONDS,
    is_recovery_candidate,
    is_stale_federation,
    is_stale_running,
    _normalize_stderr,
    recovery_event_id,
    recovery_generation,
    main,
)


class ScheduledRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 10, 4, 10, 0, tzinfo=timezone.utc)

    def test_waiting_approval_is_not_a_scheduled_candidate(self):
        workflow = {
            "id": "wf-approval",
            "status": "waiting_approval",
            "updated_at": "2026-10-04T00:00:00+00:00",
        }
        self.assertFalse(is_recovery_candidate(workflow, self.now))

    def test_recovery_due_false_does_not_override_fresh_running_workflow(self):
        workflow = {
            "id": "wf-2",
            "status": "running",
            "updated_at": self.now.isoformat(),
        }
        self.assertFalse(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status="missing",
                stale_seconds=3600,
                recovery_due=False,
            )
        )

    def test_recovery_alarm_overrides_active_run_status_after_staleness(self):
        workflow = {
            "id": "wf-3",
            "status": "running",
            "updated_at": self.now.isoformat(),
        }
        self.assertTrue(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status="in_progress",
                stale_seconds=3600,
                recovery_due=True,
            )
        )

    def test_control_plane_alarm_can_mark_running_workflow_due_before_timestamp_threshold(self):
        workflow = {
            "id": "wf-1",
            "status": "running",
            "updated_at": self.now.isoformat(),
        }
        self.assertTrue(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status="missing",
                stale_seconds=3600,
                recovery_due=True,
            )
        )

    def test_running_workflow_becomes_stale_only_after_threshold(self):
        fresh = {
            "id": "wf-running",
            "status": "running",
            "updated_at": (
                self.now - timedelta(seconds=DEFAULT_STALE_SECONDS - 1)
            ).isoformat(),
        }
        stale = {
            **fresh,
            "updated_at": (
                self.now - timedelta(seconds=DEFAULT_STALE_SECONDS)
            ).isoformat(),
        }
        self.assertFalse(is_stale_running(fresh, self.now))
        self.assertTrue(is_stale_running(stale, self.now))

    def test_active_github_run_suppresses_recovery(self):
        workflow = {
            "id": "wf-active",
            "status": "running",
            "updated_at": "2026-10-04T00:00:00+00:00",
        }
        for status in ACTIVE_RUN_STATUSES:
            with self.subTest(status=status):
                self.assertFalse(
                    is_recovery_candidate(
                        workflow,
                        self.now,
                        active_run_status=status,
                    )
                )

    def test_missing_github_run_allows_recovery_but_unknown_status_fails_closed(self):
        workflow = {
            "id": "wf-missing-run",
            "status": "running",
            "updated_at": "2026-10-04T00:00:00+00:00",
        }
        self.assertTrue(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status=None,
            )
        )
        self.assertFalse(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status="unknown",
            )
        )

    def test_recovery_event_id_is_stable_when_only_updated_at_changes(self):
        first = {
            "id": "wf-stable",
            "status": "failed",
            "updated_at": "2026-10-04T08:00:00+00:00",
            "failed_node": "n1",
            "nodes": [{"id": "n1", "status": "failed", "error": {"execution_uncertain": True}}],
        }
        second = {
            **first,
            "updated_at": "2026-10-04T09:00:00+00:00",
        }
        self.assertEqual(recovery_event_id(first), recovery_event_id(second))
        self.assertEqual(recovery_generation(first), recovery_generation(second))

    def test_failed_durability_barrier_is_recoverable(self):
        workflow = {
            "id": "wf-barrier",
            "status": "failed",
            "nodes": [{"id": "n1", "status": "failed"}],
            "executions": {
                "placeholder": {"status": "barrier_failed"},
            },
        }
        execution_id = __import__("hashlib").sha256(
            b"wf-barrier:n1"
        ).hexdigest()
        workflow["executions"] = {
            execution_id: {"status": "barrier_failed"},
        }
        self.assertTrue(is_recovery_candidate(workflow, self.now))

    def test_uncertain_non_reconcilable_tool_does_not_trigger_side_effect_recovery(self):
        workflow = {
            "id": "wf-uncertain",
            "status": "failed",
            "nodes": [{
                "id": "n1",
                "status": "failed",
                "tool": "openai",
                "error": {"execution_uncertain": True},
            }],
        }
        self.assertFalse(is_recovery_candidate(workflow, self.now))

    def test_fresh_federation_is_not_a_recovery_candidate(self):
        workflow = {
            "id": "wf-fresh-fed",
            "status": "waiting_agents",
            "federation": {
                "status": "dispatched",
                "created_at": (
                    self.now - timedelta(seconds=FEDERATION_STALE_SECONDS - 1)
                ).isoformat(),
            },
        }
        self.assertFalse(is_stale_federation(workflow, self.now))
        self.assertFalse(is_recovery_candidate(workflow, self.now))

    def test_stale_federation_is_a_recovery_candidate(self):
        workflow = {
            "id": "wf-stale-fed",
            "status": "waiting_agents",
            "federation": {
                "status": "dispatched",
                "created_at": (
                    self.now - timedelta(seconds=FEDERATION_STALE_SECONDS)
                ).isoformat(),
            },
        }
        self.assertTrue(is_stale_federation(workflow, self.now))
        self.assertTrue(is_recovery_candidate(workflow, self.now))

    def test_recovery_due_can_override_age_but_only_from_control_plane(self):
        workflow = {
            "id": "wf-due-fed",
            "status": "waiting_agents",
            "federation": {
                "status": "dispatched",
                "created_at": self.now.isoformat(),
            },
        }
        self.assertFalse(is_stale_federation(workflow, self.now))
        self.assertTrue(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status="missing",
                recovery_due=True,
            )
        )

    def test_active_run_suppression_also_covers_waiting_agents(self):
        workflow = {
            "id": "wf-agents",
            "status": "waiting_agents",
            "federation": {"status": "prepared"},
            "updated_at": "2026-10-04T00:00:00+00:00",
        }
        self.assertFalse(
            is_recovery_candidate(
                workflow,
                self.now,
                active_run_status="in_progress",
            )
        )

    def test_recovery_event_id_changes_when_plan_or_effect_intent_changes(self):
        base = {
            "id": "wf-effect",
            "status": "failed",
            "plan_fingerprint": "plan-a",
            "nodes": [{
                "id": "n1",
                "status": "failed",
                "tool": "connector_bridge",
                "error": {"execution_uncertain": True},
            }],
            "executions": {
                "effect-1": {
                    "status": "inflight",
                    "effect_id": "effect-1",
                    "effect_semantic_digest": "digest-a",
                },
            },
        }
        changed_plan = {
            **base,
            "plan_fingerprint": "plan-b",
        }
        changed_effect = {
            **base,
            "executions": {
                "effect-1": {
                    "status": "inflight",
                    "effect_id": "effect-1",
                    "effect_semantic_digest": "digest-b",
                },
            },
        }
        self.assertNotEqual(recovery_event_id(base), recovery_event_id(changed_plan))
        self.assertNotEqual(recovery_event_id(base), recovery_event_id(changed_effect))


    def test_main_writes_failure_marker_and_defers_exit_decision(self):
        import builtins

        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "recovery.json")
            real_open = builtins.open

            def open_side_effect(path, *args, **kwargs):
                if path == "/tmp/orchestrator_recovery_failures.json":
                    path = marker
                return real_open(path, *args, **kwargs)

            with patch("scheduled_recovery.run", return_value=(2, 1, ["wf-1: dispatch failed"])) as run_mock, patch(
                "builtins.open",
                side_effect=open_side_effect,
            ):
                self.assertEqual(main(), 0)
                run_mock.assert_called_once()

            with real_open(marker, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), ["wf-1: dispatch failed"])

    def test_recovery_event_id_changes_when_recovery_state_changes(self):
        first = {
            "id": "wf-change",
            "status": "failed",
            "failed_node": "n1",
            "nodes": [{"id": "n1", "status": "failed", "error": {"execution_uncertain": True}}],
        }
        second = {
            **first,
            "nodes": [{"id": "n1", "status": "failed", "error": {"execution_uncertain": False}}],
        }
        self.assertNotEqual(recovery_event_id(first), recovery_event_id(second))


    def test_module_invocation_executes_main_and_writes_empty_failure_marker(self):
        # Exercise the exact workflow command in a disposable copy of the package.
        # The copied project starts with no workflow state, so recovery cannot
        # dispatch anything to GitHub or mutate the real repository.
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp)
            project_root = temp_root / "project"
            shutil.copytree(
                ROOT,
                project_root / "orchestrator",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            marker = temp_root / "recovery-failures.json"
            env = os.environ.copy()
            env.update({
                "PYTHONPATH": str(project_root),
                "REPOSITORY": "test/example-repo",
                "SCHEDULE_RUN_ID": "unit-test-schedule-run",
                "ORCHESTRATOR_RECOVERY_FAILURE_MARKER": str(marker),
            })
            env.pop("ORCHESTRATOR_CONTROL_PLANE_URL", None)
            env.pop("ORCHESTRATOR_CONTROL_PLANE_SECRET", None)
            for token_name in ("GITHUB_TOKEN", "GH_TOKEN"):
                env.pop(token_name, None)

            result = subprocess.run(
                [sys.executable, "-m", "orchestrator.scheduled_recovery"],
                cwd=project_root,
                env=env,
                text=True,
                capture_output=True,
                timeout=20,
                check=False,
            )

            self.assertEqual(
                result.returncode,
                0,
                msg=f"module invocation failed\\nstdout:\\n{result.stdout}\\nstderr:\\n{result.stderr}",
            )
            self.assertTrue(marker.is_file(), "module invocation did not write the recovery marker")
            self.assertEqual(json.loads(marker.read_text(encoding="utf-8")), [])
            self.assertIn("recovery_failures=0", result.stdout)


    def test_normalize_stderr_flattens_actual_and_escaped_whitespace(self):
        raw_actual = " dispatch failed \r\n status: 404\tHTTP\tend "
        raw_escaped = r"failed\nwith escaped\r whitespace\tend"
        self.assertEqual(
            _normalize_stderr(raw_actual),
            "dispatch failed status: 404 HTTP end",
        )
        self.assertEqual(
            _normalize_stderr(raw_escaped),
            "failed with escaped whitespace end",
        )

    def test_normalize_stderr_limits_output(self):
        self.assertEqual(_normalize_stderr("x" * 350), "x" * 300)

    def test_normalize_stderr_handles_empty_and_none(self):
        self.assertEqual(_normalize_stderr(None), "")
        self.assertEqual(_normalize_stderr(" \r\n\t "), "")

    def test_terminal_compaction_is_persisted_to_workflow_shards(self):
        from unittest.mock import patch

        state = {"workflows": {}}
        with patch("orchestrator.load_state", return_value=state), patch(
            "orchestrator.compact_terminal_workflows",
            return_value=["wf-terminal"],
        ), patch("orchestrator.save_state") as save_state, patch.dict(
            os.environ,
            {
                "REPOSITORY": "owner/repo",
                "SCHEDULE_RUN_ID": "run-1",
                "ORCHESTRATOR_CONTROL_PLANE_URL": "",
                "ORCHESTRATOR_CONTROL_PLANE_SECRET": "",
            },
            clear=False,
        ):
            dispatched, compacted, failures = __import__(
                "scheduled_recovery"
            ).run()
        self.assertEqual((dispatched, compacted, failures), (0, 1, []))
        save_state.assert_called_once_with(state)

    def test_recovery_failure_details_are_not_written_to_public_stdout(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        private_detail = "sensitive-provider-response-body"
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "recovery.json"
            with patch(
                "scheduled_recovery.run",
                return_value=(0, 0, [private_detail]),
            ), patch.dict(
                os.environ,
                {"ORCHESTRATOR_RECOVERY_FAILURE_MARKER": str(marker)},
                clear=False,
            ):
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(main(), 0)
            self.assertNotIn(private_detail, output.getvalue())
            self.assertIn("recovery_failures=1", output.getvalue())
            self.assertEqual(json.loads(marker.read_text(encoding="utf-8")), [private_detail])


if __name__ == "__main__":
    unittest.main()
