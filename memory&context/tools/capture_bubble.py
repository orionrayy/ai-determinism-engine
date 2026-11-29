#!/usr/bin/env python3
"""Create a sanitized, idempotent public memory folder for one chat bubble.

The LLM/agent supplies the semantic summary. This tool validates, redacts,
hashes, and writes the record; it does not pretend to summarize raw text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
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
    "conversation_id", "bubble_id", "date", "source", "status",
    "intent_summary", "user_message_summary", "assistant_digest",
    "decisions", "constraints", "tasks", "evidence", "private_vault_ref"
}
SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|password|passwd|client[_ -]?secret)\s*[:=]\s*[\"']?[^\s\"',;]+"), r"\1=[REDACTED]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[^\s,;]+"), "Bearer [REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]")
]

def slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    value = value.strip(".-_")
    if not value or value in {".", ".."} or ".." in value:
        raise ValueError("invalid path component")
    return value[:100]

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
    unknown = set(record) - ALLOWED_TOP_LEVEL
    missing = REQUIRED - set(record)
    if unknown:
        raise ValueError("unsupported fields (raw transcript fields are forbidden): " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError("missing required fields: " + ", ".join(sorted(missing)))
    if record.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    date.fromisoformat(str(record["date"]))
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
    if not record["conversation_id"].strip() or not record["bubble_id"].strip():
        raise ValueError("conversation_id and bubble_id must be non-empty")

def canonical_bytes(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")

def capture_record(record: dict[str, Any], root: Path) -> tuple[Path, str]:
    validate_record(record)
    clean = sanitize(record)
    clean["schema_version"] = SCHEMA_VERSION
    digest_source = canonical_bytes(clean)
    clean["content_sha256"] = hashlib.sha256(digest_source).hexdigest()
    output = (
        root / "chats" / slug(clean["source"]) / clean["date"]
        / slug(clean["conversation_id"]) / slug(clean["bubble_id"]) / "summary.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(clean)
    if output.exists():
        existing = output.read_bytes()
        if existing == payload:
            return output, "idempotent-noop"
        raise FileExistsError("bubble ID already exists with different content; refusing overwrite")
    temp = output.with_suffix(".json.tmp")
    temp.write_bytes(payload)
    temp.replace(output)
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
        expected = hashlib.sha256(canonical_bytes({key: value for key, value in record.items() if key != "content_sha256"})).hexdigest()
        if record.get("content_sha256") != expected:
            raise ValueError("digest mismatch: " + str(path))
        if any(key in record for key in ("raw_message", "raw_transcript", "full_prompt", "transcript")):
            raise ValueError("raw transcript field found: " + str(path))
        count += 1
    print(json.dumps({"valid": True, "records": count}))
    return 0

def command_expand(args: argparse.Namespace) -> int:
    path = Path(args.file)
    record = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print("\nExpansion pointer: " + str(record.get("private_vault_ref", "")), file=sys.stderr)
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
    expand = sub.add_parser("expand", help="read a structured record and show its private expansion pointer")
    expand.add_argument("--file", required=True)
    expand.set_defaults(func=command_expand)
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print("memory-context error: " + str(exc), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
