#!/usr/bin/env python3
"""Enforce bounded GitHub memory bootstrap and per-bubble record sizes."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIMITS = {
    "ORCHESTRATION_MEMORY.md": 24 * 1024,
    "memory&context/latest-context.json": 8 * 1024,
    "memory&context/INDEX.md": 12 * 1024,
    "memory&context/README.md": 8 * 1024,
}
RECORD_JSON_LIMIT = 16 * 1024
RECORD_MD_LIMIT = 16 * 1024


def main() -> int:
    failures: list[dict] = []
    measurements: list[dict] = []

    def check(path: Path, limit: int) -> None:
        if not path.is_file():
            failures.append({"path": str(path.relative_to(ROOT)), "reason": "missing"})
            return
        size = path.stat().st_size
        measurements.append({"path": str(path.relative_to(ROOT)), "bytes": size, "limit": limit})
        if size > limit:
            failures.append({"path": str(path.relative_to(ROOT)), "reason": "over_budget", "bytes": size, "limit": limit})

    for relative, limit in LIMITS.items():
        check(ROOT / relative, limit)

    chat_root = ROOT / "memory&context" / "chats"
    count = 0
    if chat_root.exists():
        for record in chat_root.rglob("summary.json"):
            count += 1
            check(record, RECORD_JSON_LIMIT)
            markdown = record.with_suffix(".md")
            if not markdown.is_file():
                failures.append({"path": str(markdown.relative_to(ROOT)), "reason": "missing_markdown_companion"})
            else:
                check(markdown, RECORD_MD_LIMIT)

    result = {"valid": not failures, "bubble_records": count, "measurements": measurements, "failures": failures}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
