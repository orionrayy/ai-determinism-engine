import hashlib
import os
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
        "source_refs": [],
    }


class CaptureBubbleTests(unittest.TestCase):
    def test_creates_json_and_markdown_and_redacts_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = sample()
            record["user_message_summary"] = "token=ghp_abcdefghijklmnopqrstuvwxyz1234567890"
            path, status = capture_bubble.capture_record(record, Path(tmp))
            self.assertEqual(status, "created")
            saved = json.loads(path.read_text(encoding="utf-8"))
            markdown_path = path.with_suffix(".md")
            self.assertTrue(markdown_path.is_file())
            self.assertIn("[REDACTED_GITHUB_TOKEN]", saved["user_message_summary"])
            self.assertEqual(saved["summary_md_sha256"], hashlib.sha256(markdown_path.read_bytes()).hexdigest())
            self.assertEqual(path.name, "summary.json")
            self.assertEqual(path.parent.name, "bubble-001")

    def test_identical_retry_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path1, status1 = capture_bubble.capture_record(sample(), Path(tmp))
            path2, status2 = capture_bubble.capture_record(sample(), Path(tmp))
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

    def test_missing_markdown_is_repaired_deterministically(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = capture_bubble.capture_record(sample(), Path(tmp))
            path.with_suffix(".md").unlink()
            _, status = capture_bubble.capture_record(sample(), Path(tmp))
            self.assertEqual(status, "repaired-markdown")
            self.assertTrue(path.with_suffix(".md").is_file())

    def test_conflicting_markdown_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = capture_bubble.capture_record(sample(), Path(tmp))
            path.with_suffix(".md").write_text("tampered", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                capture_bubble.capture_record(sample(), Path(tmp))

    def test_nested_raw_transcript_fields_are_rejected(self):
        record = sample()
        record["evidence"] = [{"raw_transcript": "do not store"}]
        with self.assertRaises(ValueError):
            capture_bubble.capture_record(record, Path(tempfile.gettempdir()))

    def test_raw_transcript_fields_are_rejected(self):
        record = sample()
        record["raw_transcript"] = "do not store"
        with self.assertRaises(ValueError):
            capture_bubble.capture_record(record, Path(tempfile.gettempdir()))

    def test_rejects_symlink_directory_before_writing_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            (root / "chats").mkdir()
            os.symlink(outside, root / "chats" / "chatgpt-native")
            with self.assertRaisesRegex(ValueError, "symlink directory component"):
                capture_bubble.capture_record(sample(), root)
            self.assertEqual(list(outside.iterdir()), [])

    def test_path_traversal_is_rejected(self):
        for value in ("../outside", "..\\\\outside", "folder/child", "folder\\\\child"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                capture_bubble.slug(value)

    def test_schema_version_is_required(self):
        record = sample()
        del record["schema_version"]
        with self.assertRaises(ValueError):
            capture_bubble.capture_record(record, Path(tempfile.gettempdir()))

    def test_unknown_status_is_rejected(self):
        record = sample()
        record["status"] = "PASS"
        with self.assertRaises(ValueError):
            capture_bubble.capture_record(record, Path(tempfile.gettempdir()))

    def test_record_digest_is_stable(self):
        record = sample()
        self.assertEqual(capture_bubble.record_digest(record), capture_bubble.record_digest(dict(record)))

    def test_validation_detects_tampered_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = capture_bubble.capture_record(sample(), Path(tmp))
            path.with_suffix(".md").write_text("# changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Markdown digest mismatch"):
                capture_bubble.command_validate(type("Args", (), {"root": Path(tmp) / "chats"})())

    def test_legacy_record_without_digest_remains_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = capture_bubble.capture_record(sample(), Path(tmp))
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved.pop("content_sha256", None)
            saved.pop("summary_md_sha256", None)
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            capture_bubble.command_validate(type("Args", (), {"root": Path(tmp) / "chats"})())


    def test_legacy_structured_summary_remains_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "chats"
            folder = root / "chatgpt-native" / "2026-12-09" / "pkl-report-checkpoint" / "bubble-001"
            folder.mkdir(parents=True)
            legacy = {
                "schema_version": "1.0",
                "date": "2026-12-09",
                "source": {
                    "uploaded_zip": "source.zip",
                    "source_zip_sha256": "a" * 64,
                    "used_as": "editable DOCX source baseline",
                },
                "conversation_id": "pkl-report-checkpoint",
                "bubble_id": "bubble-001",
                "status": "DELIVERABLE_READY_FOR_USER_REVIEW",
                "source_lineage": {"baseline": "V18", "progression": "V18 to V19"},
                "outputs": {"archive": "release.zip"},
                "qa": {"pages_reviewed": 10, "integrity": "PASS"},
                "open_gates": ["institutional approval"],
                "evidence": ["source pages and rendered QA"],
                "disposition": "ready_for_review",
            }
            (folder / "summary.json").write_text(
                json.dumps(legacy, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            capture_bubble.command_validate(type("Args", (), {"root": root})())

    def test_legacy_record_still_rejects_unknown_and_raw_fields(self):
        legacy = {
            "schema_version": "1.0",
            "date": "2026-12-09",
            "conversation_id": "legacy-chat",
            "bubble_id": "bubble-001",
            "status": "verified",
            "intent": "A historic summary",
            "privacy": {"raw_transcripts_saved": False},
        }
        with self.assertRaisesRegex(ValueError, "unsupported legacy fields"):
            capture_bubble.validate_legacy_record({**legacy, "unexpected": "field"})
        with self.assertRaisesRegex(ValueError, "raw transcript"):
            capture_bubble.validate_legacy_record({**legacy, "privacy": {"raw_transcript": "forbidden"}})

    def test_validation_accepts_captured_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = capture_bubble.capture_record(sample(), Path(tmp))
            saved = json.loads(path.read_text(encoding="utf-8"))
            capture_bubble.command_validate(type("Args", (), {"root": Path(tmp) / "chats"})())
            self.assertEqual(saved["content_sha256"], capture_bubble.record_digest(saved))


if __name__ == "__main__":
    unittest.main()
