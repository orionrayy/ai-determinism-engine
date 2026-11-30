from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def read_workflow(name: str) -> str:
    path = WORKFLOWS / name
    if not path.is_file():
        raise AssertionError(f"missing workflow: {path}")
    return path.read_text(encoding="utf-8")


class EncryptedStateWorkflowGovernanceTests(unittest.TestCase):
    def test_main_orchestrator_restores_before_any_state_reader_and_persists_encrypted(self):
        workflow = read_workflow("orchestrator.yml")
        restore = workflow.index("node orchestrator/state_branch.mjs restore")
        reader = workflow.index("python3 orchestrator/orchestrator.py")
        persist = workflow.index("node orchestrator/state_branch.mjs persist")
        self.assertLess(restore, reader)
        self.assertLess(reader, persist)
        self.assertIn("id: state_restore", workflow)
        self.assertIn("ORCHESTRATOR_STATE_ENCRYPTION_KEY: ${{ secrets.ORCHESTRATOR_STATE_ENCRYPTION_KEY }}", workflow)
        self.assertIn("if: always() && steps.state_restore.outcome == 'success'", workflow)
        self.assertNotIn("git add .orchestrator", workflow)
        self.assertNotIn("git push origin HEAD:main", workflow)

    def test_scheduled_recovery_restores_and_persists_encrypted_state(self):
        workflow = read_workflow("orchestrator.yml")
        schedule = workflow.index("schedule-recovery:")
        restore = workflow.index("node orchestrator/state_branch.mjs restore", schedule)
        reader = workflow.index("python3 -m orchestrator.scheduled_recovery", schedule)
        persist = workflow.index("node orchestrator/state_branch.mjs persist", schedule)
        self.assertLess(restore, reader)
        self.assertLess(reader, persist)
        self.assertNotIn("git add .orchestrator/workflows", workflow)
        self.assertNotIn("git push origin HEAD:main", workflow)

    def test_continuation_restores_before_reading_workflow_state(self):
        workflow = read_workflow("orchestrator-continuation.yml")
        restore = workflow.index("node orchestrator/state_branch.mjs restore")
        reader = workflow.index("python3 -m orchestrator.continuation_runtime")
        self.assertLess(restore, reader)
        self.assertIn("ORCHESTRATOR_STATE_ENCRYPTION_KEY: ${{ secrets.ORCHESTRATOR_STATE_ENCRYPTION_KEY }}", workflow)

    def test_public_job_summary_redacts_goal_text(self):
        workflow = read_workflow("orchestrator.yml")
        self.assertIn('"- Goal: [redacted]"', workflow)
        self.assertNotIn('cat /tmp/orchestrator_goal.txt', workflow)
        self.assertNotIn('Goal: $goal_summary', workflow)

    def test_summary_state_reader_is_guarded_by_restore_success(self):
        workflow = read_workflow("orchestrator.yml")
        step = workflow.split("- name: Restored workflow summary", 1)[1].split("\n      - name:", 1)[0]
        self.assertIn("if: always() && steps.state_restore.outcome == 'success'", step)
        self.assertIn("from orchestrator.orchestrator import load_state", step)

    def test_scheduled_terminal_compaction_is_saved_before_encrypted_persist(self):
        runtime = (ROOT / "orchestrator" / "scheduled_recovery.py").read_text(encoding="utf-8")
        self.assertIn("save_state,", runtime)
        self.assertIn("save_state(state)", runtime)


if __name__ == "__main__":
    unittest.main()
