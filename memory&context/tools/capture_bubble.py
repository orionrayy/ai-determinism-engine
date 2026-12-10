#!/usr/bin/env python3
"""Create, validate and expand sanitized per-bubble memory records."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
MAX_FIELD_CHARS = 8_000
MAX_ARRAY_ITEMS = 100
MAX_RECORD_BYTES = 16 * 1024
MAX_MARKDOWN_BYTES = 16 * 1024

ALLOWED_TOP_LEVEL = {
    "schema_version", "conversation_id", "bubble_id", "date", "source",
    "status", "intent_summary", "user_message_summary", "assistant_digest",
    "decisions", "constraints", "tasks", "evidence", "projects",
    "private_vault_ref", "source_refs", "summary_md_sha256", "content_sha256",
}
REQUIRED = {
    "schema_version", "conversation_id", "bubble_id", "date", "source", "status",
    "intent_summary", "user_message_summary", "assistant_digest", "decisions",
    "constraints", "tasks", "evidence", "private_vault_ref",
}
RAW_FIELD_NAMES = {
    "raw_message", "raw_transcript", "full_prompt", "transcript",
    "conversation_dump", "entire_chat", "raw_content", "transcript_text",
    "full_chat", "messages", "chat_export", "conversation_export",
}
SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|password|passwd|client[_ -]?secret)\s*[:=]\s*[\"']?[^\s\"',;]+"), r"\1=[REDACTED]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b"), "[REDACTED_BOT_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+[^\s,;]+"), "Bearer [REDACTED]"),
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.S), "[REDACTED_PRIVATE_KEY]"),
]


def slug(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("path component must be a string")
    raw = value.strip()
    if not raw or raw in {".", ".."} or ".." in raw:
        raise ValueError("invalid path component")
    if "/" in raw or "\\" in raw or any(ord(char) < 32 for char in raw):
        raise ValueError("path separators/control characters are forbidden")
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip(".-_")
    if not normalized or normalized in {".", ".."} or ".." in normalized:
        raise ValueError("invalid normalized path component")
    return normalized.lower()[:100]


def redact_text(value: str) -> str:
    result = value
    for pattern, replacement in SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def _reject_raw_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).strip().lower() in RAW_FIELD_NAMES:
                raise ValueError("raw transcript fields are forbidden")
            _reject_raw_keys(child)
    elif isinstance(value, list):
        for child in value:
            _reject_raw_keys(child)


def sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    return value


def validate_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    _reject_raw_keys(record)
    unknown = set(record) - ALLOWED_TOP_LEVEL
    missing = REQUIRED - set(record)
    if unknown:
        raise ValueError("unsupported fields: " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError("missing required fields: " + ", ".join(sorted(missing)))
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    try:
        date.fromisoformat(str(record["date"]))
    except ValueError as exc:
        raise ValueError("date must be an ISO 8601 calendar date") from exc
    if record["source"] not in {"chatgpt-native", "arena", "github-issue", "github-pr", "other"}:
        raise ValueError("invalid source")
    if record["status"] not in {"verified", "partial", "blocked", "unknown"}:
        raise ValueError("invalid status")
    for field in ("decisions", "constraints", "tasks", "evidence", "projects", "source_refs"):
        value = record.get(field, [])
        if not isinstance(value, list) or len(value) > MAX_ARRAY_ITEMS:
            raise ValueError(field + " must be a bounded array")
        if any(not isinstance(item, str) for item in value):
            raise ValueError(field + " entries must be strings")
        if any(len(item) > MAX_FIELD_CHARS for item in value):
            raise ValueError(field + " entry exceeds the field-size limit")
    text_fields = ("conversation_id", "bubble_id", "intent_summary", "user_message_summary", "assistant_digest", "private_vault_ref")
    for field in text_fields:
        value = record[field]
        if not isinstance(value, str):
            raise ValueError(field + " must be a string")
        if field != "assistant_digest" and not value.strip():
            raise ValueError(field + " must be non-empty")
        if len(value) > MAX_FIELD_CHARS:
            raise ValueError(field + " exceeds the field-size limit")
    for digest_field in ("summary_md_sha256", "content_sha256"):
        if digest_field in record and not re.fullmatch(r"[a-f0-9]{64}", str(record[digest_field])):
            raise ValueError("invalid " + digest_field)
    slug(record["source"])
    slug(record["conversation_id"])
    slug(record["bubble_id"])



# Read-only compatibility for pre-v2 structured summaries already in the archive.
# New writes must continue to use the strict canonical schema above.
LEGACY_ALLOWED_TOP_LEVEL = {
    "schema_version", "date", "source", "conversation_id", "bubble_id", "status", "evidence",
    "intent", "work_completed", "qa", "limitations", "privacy", "artifact",
    "private_record", "artifact_sha256", "result", "style_profile",
    "reopened_user_reported_issues", "retrieval", "disposition",
    "user_reported_latest_checkpoint", "evidence_labels", "re_opened_defects",
    "latest_checkpoint", "request", "checks", "excluded_substitutions", "build",
    "required_inputs", "open_findings", "next_action", "user_instruction",
    "screenshot_findings", "qa_plan", "current_state", "baseline", "artifacts",
    "verified", "open_items", "version_decision", "outputs", "changes",
    "style_reference_caveat", "open_gates", "source_lineage", "corrections",
    "visual_review", "scope", "structural", "pdf", "confirmed_high_findings",
    "other_findings", "diagnostic_files",
}
LEGACY_REQUIRED = {"schema_version", "date", "conversation_id", "bubble_id", "status"}


def validate_legacy_record(record: dict[str, Any]) -> None:
    """Validate old structured bubble records without rewriting their schema."""
    if not isinstance(record, dict):
        raise ValueError("legacy record must be a JSON object")
    _reject_raw_keys(record)
    unknown = set(record) - LEGACY_ALLOWED_TOP_LEVEL
    missing = LEGACY_REQUIRED - set(record)
    if unknown:
        raise ValueError("unsupported legacy fields: " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError("missing legacy fields: " + ", ".join(sorted(missing)))
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported legacy schema_version")
    try:
        date.fromisoformat(str(record["date"]))
    except ValueError as exc:
        raise ValueError("legacy date must be an ISO 8601 calendar date") from exc
    for field in ("conversation_id", "bubble_id", "status"):
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("legacy " + field + " must be a non-empty string")
        if len(value) > MAX_FIELD_CHARS:
            raise ValueError("legacy " + field + " exceeds the field-size limit")
    slug(record["conversation_id"])
    slug(record["bubble_id"])
    source = record.get("source")
    if source is not None and not (
        isinstance(source, str) and source.strip()
        or isinstance(source, dict) and bool(source)
    ):
        raise ValueError("legacy source must be a non-empty string or object")


def canonical_bytes(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def record_digest(record: dict[str, Any]) -> str:
    payload = {key: value for key, value in record.items() if key != "content_sha256"}
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def render_markdown(record: dict[str, Any]) -> str:
    lines = [
        "# Bubble memory summary", "",
        f"- Date: {record['date']}",
        f"- Source: {record['source']}",
        f"- Conversation: `{record['conversation_id']}`",
        f"- Bubble: `{record['bubble_id']}`",
        f"- Status: **{record['status'].upper()}**", "",
        "## Intent", "", record["intent_summary"], "",
        "## User request summary", "", record["user_message_summary"], "",
        "## Assistant result digest", "",
        record.get("assistant_digest", "") or "_No assistant digest supplied._",
    ]
    for field, heading in (
        ("decisions", "Decisions"), ("constraints", "Constraints"),
        ("tasks", "Tasks / next steps"), ("evidence", "Evidence"),
        ("projects", "Projects"), ("source_refs", "Sources"),
    ):
        values = record.get(field, [])
        if values:
            lines.extend(["", f"## {heading}", ""])
            lines.extend(f"- {item}" for item in values)
    lines.extend(["", "## Private expansion", "", f"`{record.get('private_vault_ref', '')}`", ""])
    return "\n".join(lines)


def _assert_no_symlink_components(root: Path, destination: Path) -> None:
    """Reject pre-existing symlink parents before mkdir can traverse them."""
    relative = destination.relative_to(root)
    current = root
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("symlink directory component is forbidden: " + str(current))


def _write_exclusive(path: Path, payload: bytes) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=".memory-", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp_path, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError("concurrent writer created conflicting content")
    finally:
        temp_path.unlink(missing_ok=True)


def capture_record(record: dict[str, Any], root: Path) -> tuple[Path, str]:
    validate_record(record)
    clean = sanitize(record)
    clean.pop("content_sha256", None)
    clean.pop("summary_md_sha256", None)
    markdown = render_markdown(clean).encode("utf-8")
    if len(markdown) > MAX_MARKDOWN_BYTES:
        raise ValueError("rendered Markdown exceeds the record-size limit")
    clean["summary_md_sha256"] = hashlib.sha256(markdown).hexdigest()
    clean["content_sha256"] = record_digest(clean)
    payload = canonical_bytes(clean)
    if len(payload) > MAX_RECORD_BYTES:
        raise ValueError("canonical JSON exceeds the record-size limit")

    root_resolved = root.resolve()
    output_dir = root_resolved / "chats" / slug(clean["source"]) / clean["date"] / slug(clean["conversation_id"]) / slug(clean["bubble_id"])
    _assert_no_symlink_components(root_resolved, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not output_dir.resolve().is_relative_to(root_resolved):
        raise ValueError("output path escaped the configured root")
    json_path = output_dir / "summary.json"
    markdown_path = output_dir / "summary.md"

    if json_path.exists():
        if json_path.is_symlink() or not json_path.is_file():
            raise ValueError("existing JSON path is not a regular file")
        if json_path.read_bytes() != payload:
            raise FileExistsError("bubble ID exists with different JSON; refusing overwrite")
        if markdown_path.exists():
            if markdown_path.is_symlink() or not markdown_path.is_file():
                raise ValueError("existing Markdown path is not a regular file")
            if markdown_path.read_bytes() != markdown:
                raise FileExistsError("bubble ID exists with different Markdown; refusing overwrite")
            return json_path, "idempotent-noop"
        _write_exclusive(markdown_path, markdown)
        return json_path, "repaired-markdown"

    if markdown_path.exists():
        if markdown_path.is_symlink() or not markdown_path.is_file() or markdown_path.read_bytes() != markdown:
            raise FileExistsError("orphan Markdown conflicts with the new record")
    _write_exclusive(json_path, payload)
    if not markdown_path.exists():
        _write_exclusive(markdown_path, markdown)
    elif markdown_path.read_bytes() != markdown:
        raise FileExistsError("Markdown changed during capture; validation required")
    return json_path, "created"


def command_capture(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    path, status = capture_record(data, Path(args.root))
    print(json.dumps({"json_path": str(path), "markdown_path": str(path.with_suffix(".md")), "status": status}, ensure_ascii=False))
    return 0


def command_validate(args: argparse.Namespace) -> int:
    root = Path(args.root)
    if not root.exists():
        print(json.dumps({"valid": True, "records": 0}))
        return 0
    root_resolved = root.resolve()
    count = 0
    for path in root.rglob("summary.json"):
        if path.is_symlink() or not path.resolve().is_relative_to(root_resolved):
            raise ValueError("memory record path escapes root or is a symlink: " + str(path))
        raw = path.read_bytes()
        if len(raw) > MAX_RECORD_BYTES:
            raise ValueError("record exceeds size limit: " + str(path))
        record = json.loads(raw.decode("utf-8"))
        digest = record.get("content_sha256")
        if "intent_summary" in record or "user_message_summary" in record:
            without_digest = {key: value for key, value in record.items() if key != "content_sha256"}
            validate_record(without_digest)
            # Canonical records must retain verifiable JSON digests when present.
            calculated_digest = record_digest(record) if digest is not None else None
            if digest is not None and digest != calculated_digest:
                raise ValueError(
                    "JSON digest mismatch: " + str(path)
                    + " (stored=" + str(digest)
                    + ", calculated=" + str(calculated_digest) + ")"
                )
        else:
            # Pre-v2 records used several structured summary layouts. Validate
            # their common identity, date, privacy and path constraints without
            # rewriting or flattening their historical evidence.
            validate_legacy_record(record)
        markdown_path = path.with_suffix(".md")
        if markdown_path.exists():
            if markdown_path.is_symlink() or not markdown_path.resolve().is_relative_to(root_resolved):
                raise ValueError("Markdown path escapes root or is a symlink: " + str(markdown_path))
            markdown = markdown_path.read_bytes()
            if len(markdown) > MAX_MARKDOWN_BYTES:
                raise ValueError("Markdown exceeds size limit: " + str(markdown_path))
            markdown_digest = hashlib.sha256(markdown).hexdigest()
            if "summary_md_sha256" in record and record["summary_md_sha256"] != markdown_digest:
                raise ValueError(
                    "Markdown digest mismatch: " + str(markdown_path)
                    + " (stored=" + str(record["summary_md_sha256"])
                    + ", calculated=" + markdown_digest + ")"
                )
        elif "summary_md_sha256" in record:
            raise ValueError("Markdown companion is missing: " + str(markdown_path))
        count += 1
    print(json.dumps({"valid": True, "records": count}))
    return 0


def command_expand(args: argparse.Namespace) -> int:
    record_path = Path(args.file)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.vault_file:
        vault_path = Path(args.vault_file)
        print("\n--- EXPANDED PRIVATE RECORD ---\n")
        print(vault_path.read_text(encoding="utf-8"))
    else:
        print("\nPrivate expansion pointer: " + str(record.get("private_vault_ref", "")), file=sys.stderr)
        print("Fetch the referenced private vault file through the authorized GitHub connector, then pass it with --vault-file.", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture", help="write one sanitized bubble record")
    capture.add_argument("--input", required=True, help="JSON summary, not a raw transcript")
    capture.add_argument("--root", default="memory&context", help="public memory&context root")
    capture.set_defaults(func=command_capture)
    validate = sub.add_parser("validate", help="validate summaries and JSON/Markdown integrity")
    validate.add_argument("--root", default="memory&context/chats")
    validate.set_defaults(func=command_validate)
    expand = sub.add_parser("expand", help="read a summary and optional private vault record")
    expand.add_argument("--file", required=True)
    expand.add_argument("--vault-file")
    expand.set_defaults(func=command_expand)
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print("memory-context error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
