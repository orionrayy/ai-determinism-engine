#!/usr/bin/env python3
"""Create, validate, and expand sanitized per-bubble memory records.

The agent supplies semantic summaries. This tool validates, redacts, hashes,
and stores them; it does not infer or invent missing conversation content.
"""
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
ALLOWED_TOP_LEVEL = {
    "schema_version", "conversation_id", "bubble_id", "date", "source",
    "status", "intent_summary", "user_message_summary", "assistant_digest",
    "decisions", "constraints", "tasks", "evidence", "projects",
    "private_vault_ref", "source_refs"
}
REQUIRED = {
    "schema_version", "conversation_id", "bubble_id", "date", "source", "status",
    "intent_summary", "user_message_summary", "assistant_digest", "decisions",
    "constraints", "tasks", "evidence", "private_vault_ref"
}
RAW_FIELD_NAMES = {
    "raw_message", "raw_transcript", "full_prompt", "transcript",
    "conversation_dump", "entire_chat"
}
SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|password|passwd|client[_ -]?secret)\\s*[:=]\\s*[\"']?[^\\s\"',;]+"), r"\\1=[REDACTED]"),
    (re.compile(r"\\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\\bsk-[A-Za-z0-9_-]{20,}\\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\\bBearer\\s+[^\\s,;]+"), "Bearer [REDACTED]"),
    (re.compile(r"\\bAKIA[0-9A-Z]{16}\\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\\bxox[baprs]-[A-Za-z0-9-]{10,}\\b"), "[REDACTED_SLACK_TOKEN]")
]

def slug(value: str) -> str:
    """Normalize a path component while rejecting traversal syntax."""
    if not isinstance(value, str):
        raise ValueError("path component must be a string")
    raw = value.strip()
    if not raw or raw in {".", ".."} or ".." in raw:
        raise ValueError("invalid path component")
    if "/" in raw or "\\\\" in raw or any(ord(char) < 32 for char in raw):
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
    unknown = set(record) - ALLOWED_TOP_LEVEL
    missing = REQUIRED - set(record)
    if unknown:
        raise ValueError("unsupported fields (raw transcript fields are forbidden): " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError("missing required fields: " + ", ".join(sorted(missing)))
    if RAW_FIELD_NAMES.intersection(record):
        raise ValueError("raw transcript fields are forbidden")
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
        if field in record and not isinstance(record[field], list):
            raise ValueError(field + " must be an array")
    for field in ("conversation_id", "bubble_id", "intent_summary", "user_message_summary", "assistant_digest", "private_vault_ref"):
        if not isinstance(record[field], str):
            raise ValueError(field + " must be a string")
        if field in {"conversation_id", "bubble_id", "intent_summary", "user_message_summary"} and not record[field].strip():
            raise ValueError(field + " must be non-empty")
    # Validate the path components before constructing any output path.
    slug(record["source"])
    slug(record["conversation_id"])
    slug(record["bubble_id"])

def canonical_bytes(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\\n").encode("utf-8")

def record_digest(record: dict[str, Any]) -> str:
    payload = {key: value for key, value in record.items() if key != "content_sha256"}
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()

def capture_record(record: dict[str, Any], root: Path) -> tuple[Path, str]:
    validate_record(record)
    clean = sanitize(record)
    clean["schema_version"] = SCHEMA_VERSION
    clean["content_sha256"] = record_digest(clean)
    root_resolved = root.resolve()
    output = (
        root_resolved / "chats" / slug(clean["source"]) / clean["date"]
        / slug(clean["conversation_id"]) / slug(clean["bubble_id"]) / "summary.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.resolve().is_relative_to(root_resolved):
        raise ValueError("output path escaped the configured root")
    payload = canonical_bytes(clean)
    if output.exists():
        existing = output.read_bytes()
        if existing == payload:
            return output, "idempotent-noop"
        raise FileExistsError("bubble ID already exists with different content; refusing overwrite")
    fd, temp_name = tempfile.mkstemp(prefix=".bubble-", suffix=".tmp", dir=output.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # Hard-link creation is atomic and refuses to overwrite an existing record.
            os.link(temp_path, output)
        except FileExistsError:
            if output.read_bytes() == payload:
                return output, "idempotent-noop"
            raise FileExistsError("concurrent writer created a different record; refusing overwrite")
    finally:
        temp_path.unlink(missing_ok=True)
    return output, "created"

def command_capture(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    path, status = capture_record(data, Path(args.root))
    print(json.dumps({"path": str(path), "status": status}, ensure_ascii=False))
    return 0

def command_validate(args: argparse.Namespace) -> int:
    root = Path(args.root)
    count = 0
    for path in root.rglob("summary.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        validate_record({key: value for key, value in record.items() if key != "content_sha256"})
        expected = record_digest(record)
        if record.get("content_sha256") != expected:
            raise ValueError("digest mismatch: " + str(path))
        count += 1
    print(json.dumps({"valid": True, "records": count}))
    return 0

def command_expand(args: argparse.Namespace) -> int:
    record_path = Path(args.file)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.vault_file:
        vault_path = Path(args.vault_file)
        print("\\n--- EXPANDED PRIVATE RECORD ---\\n")
        print(vault_path.read_text(encoding="utf-8"))
    else:
        print("\\nPrivate expansion pointer: " + str(record.get("private_vault_ref", "")), file=sys.stderr)
        print("Fetch the referenced private vault file through the authorized GitHub connector, then pass it with --vault-file.", file=sys.stderr)
    return 0

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture", help="write one sanitized bubble record")
    capture.add_argument("--input", required=True, help="JSON file containing a structured summary (no raw transcript)")
    capture.add_argument("--root", default="memory&context", help="public memory&context root")
    capture.set_defaults(func=command_capture)
    validate = sub.add_parser("validate", help="validate all captured summary records")
    validate.add_argument("--root", default="memory&context/chats")
    validate.set_defaults(func=command_validate)
    expand = sub.add_parser("expand", help="read a summary and optionally append an expanded private vault record")
    expand.add_argument("--file", required=True, help="sanitized summary JSON")
    expand.add_argument("--vault-file", help="private expanded record previously retrieved through an authorized connector")
    expand.set_defaults(func=command_expand)
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print("memory-context error: " + str(exc), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
