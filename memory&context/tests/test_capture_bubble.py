import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import capture_bubble


def sample():
    return {
        "schema_version": "1.0",
        "conversation_id": "chatgpt-native-2026-11-29-test",
        "bubble_id": "bubble-001",
        "date": "2026-11-29",
        "source": "chatgpt-native",
        "status": "partial",
        "intent_summary": "Test a safe memory record.",
        "user_message_summary": "Please save this note.",
        "assistant_digest": "The capture tool should redact credentials.",
        "decisions": [],
        "constraints": ["No raw transcript in the public record."],
        "tasks": ["Run unit tests."],
        "evidence": [],
        "projects": ["ai-determinism-engine"],
        "private_vault_ref": "private-vault://test/bubble-001",
        "source_refs": []
    }


class CaptureBubbleTests(unittest.TestCase):
    def test_creates_one_folder_and_redacts_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = sample()
            record["user_message_summary"] = "sample token=ghp_abcdefghijklmnopqrstuvwxyz1234567890"
            path, status = capture_bubble.capture_record(record, Path(tmp))
            self.assertEqual(status, "created")
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("[REDACTED_GITHUB_TOKEN]", saved["user_message_summary"])
            self.assertEqual(path.name, "summary.json")
            self.assertTrue(path.parent.name == "bubble-001")

    def test_identical_retry_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = sample()
            path1, status1 = capture_bubble.capture_record(record, Path(tmp))
            path2, status2 = capture_bubble.capture_record(record, Path(tmp))
            self.assertEqual(path1, path2)
            self.assertEqual(status1, "created")
            self.assertEqual(status2, "idempotent-noop")

    def test_conflicting_retry_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture_bubble.capture_record(sample(), root)
            changed = sample()
            changed["assistant_digest"] = "different result"
            with self.assertRaises(FileExistsError):
                capture_bubble.capture_record(changed, root)

    def test_raw_transcript_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = sample()
            record["raw_transcript"] = "do not store"
            with self.assertRaises(ValueError):
                capture_bubble.capture_record(record, Path(tmp))

    def test_path_traversal_is_rejected(self):
        with self.assertRaises(ValueError):
            capture_bubble.slug("../outside")

    def test_unknown_status_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = sample()
            record["status"] = "PASS"
            with self.assertRaises(ValueError):
                capture_bubble.capture_record(record, Path(tmp))


if __name__ == "__main__":
    unittest.main()
