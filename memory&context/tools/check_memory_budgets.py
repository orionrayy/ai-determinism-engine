#!/usr/bin/env python3
"""Enforce bounded GitHub memory bootstrap and per-bubble record sizes."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIMITS = {
    "AGENTS.md": 8 * 1024,
    "ORCHESTRATION_MEMORY.md": 24 * 1024,
    "CHATGPT_AGENT_PROFILE.md": 8 * 1024,
    "MEMORY_CONTEXT_ARCHITECTURE.md": 6 * 1024,
    "memory&context/latest-context.json": 6 * 1024,
    "memory&context/INDEX.md": 12 * 1024,
    "memory&context/README.md": 4 * 1024,
    "memory&context/MEMORY_V2_DESIGN.md": 5 * 1024,
    "memory&context/startup/CHAT_STARTUP_CHECKLIST.md": 4 * 1024,
}
RECORD_JSON_LIMIT = 16 * 1024
RECORD_MD_LIMIT = 16 * 1024
TOTAL_RECORD_LIMIT = 4 * 1024 * 1024


def main() -> int:
    failures: list[dict] = []
    measurements: list[dict] = []

    def check(path: Path, limit: int) -> int:
        if not path.is_file() or path.is_symlink():
            failures.append({"path": str(path.relative_to(ROOT)), "reason": "missing_or_symlink"})
            return 0
        size = path.stat().st_size
        measurements.append({"path": str(path.relative_to(ROOT)), "bytes": size, "limit": limit})
        if size > limit:
            failures.append({"path": str(path.relative_to(ROOT)), "reason": "over_budget", "bytes": size, "limit": limit})
        return size

    for relative, limit in LIMITS.items():
        check(ROOT / relative, limit)

    chat_root = ROOT / "memory&context" / "chats"
    count = 0
    total_record_bytes = 0
    if chat_root.exists():
        for record in sorted(chat_root.rglob("summary.json")):
            count += 1
            total_record_bytes += check(record, RECORD_JSON_LIMIT)
            markdown = record.with_suffix(".md")
            if not markdown.is_file() or markdown.is_symlink():
                failures.append({"path": str(markdown.relative_to(ROOT)), "reason": "missing_or_symlink_markdown_companion"})
            else:
                total_record_bytes += check(markdown, RECORD_MD_LIMIT)

        for markdown in chat_root.rglob("summary.md"):
            if not markdown.with_suffix(".json").is_file():
                failures.append({"path": str(markdown.relative_to(ROOT)), "reason": "orphan_markdown_companion"})

    if total_record_bytes > TOTAL_RECORD_LIMIT:
        failures.append({"path": str(chat_root.relative_to(ROOT)), "reason": "total_archive_over_budget", "bytes": total_record_bytes, "limit": TOTAL_RECORD_LIMIT})

    result = {"valid": not failures, "bubble_records": count, "total_record_bytes": total_record_bytes, "total_record_limit": TOTAL_RECORD_LIMIT, "measurements": measurements, "failures": failures}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
