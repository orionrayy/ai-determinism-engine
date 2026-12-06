#!/usr/bin/env python3
"""Validate the portfolio registry, .gitmodules, and pinned gitlink SHAs."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "portfolio" / "repositories.json"
GITMODULES = ROOT / ".gitmodules"
OWNER = "orionrayy"


def run_git(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def fail(message: str) -> None:
    print(f"PORTFOLIO_VALIDATION_FAILED: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    try:
        data = json.loads(CATALOG.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"cannot read valid catalog JSON: {exc}")

    repositories = data.get("repositories")
    if not isinstance(repositories, list) or len(repositories) != 8:
        fail("expected exactly eight repository records")

    names = [item.get("name") for item in repositories]
    if len(set(names)) != len(names) or data.get("root_repository") not in names:
        fail("repository names must be unique and include the root repository")

    totals = data.get("totals", {})
    actual_public = sum(item.get("visibility") == "public" for item in repositories)
    actual_private = sum(item.get("visibility") == "private" for item in repositories)
    if (actual_public, actual_private) != (4, 4):
        fail(f"visibility distribution drifted: public={actual_public}, private={actual_private}")
    if totals.get("repositories") != 8 or totals.get("public") != 4 or totals.get("private") != 4:
        fail("catalog summary totals do not match the repository records")

    submodules = [item for item in repositories if item.get("integration") in {"submodule", "private-submodule"}]
    if len(submodules) != 7:
        fail("expected seven external repositories mounted as submodules")

    expected_paths: dict[str, str] = {}
    for item in submodules:
        name = item.get("name")
        path = item.get("path")
        sha = item.get("main_sha")
        if not isinstance(name, str) or not isinstance(path, str) or not isinstance(sha, str) or len(sha) != 40:
            fail(f"invalid submodule metadata for {name!r}")
        if path in expected_paths:
            fail(f"duplicate submodule path: {path}")
        if item.get("visibility") == "private" and not path.startswith("portfolio/private/"):
            fail(f"private repository placed outside private path: {name}")
        if item.get("visibility") == "public" and not path.startswith("portfolio/public/"):
            fail(f"public repository placed outside public path: {name}")
        expected_paths[path] = sha

    if not GITMODULES.is_file():
        fail(".gitmodules is missing")
    config = run_git("config", "-f", ".gitmodules", "--get-regexp", r"^submodule\\..*\\.(path|url)$")
    actual_paths: dict[str, str] = {}
    actual_urls: dict[str, str] = {}
    for line in config.splitlines():
        key, value = line.split(" ", 1)
        section, prop = key.rsplit(".", 1)
        if prop == "path":
            actual_paths[value] = section
        elif prop == "url":
            actual_urls[section] = value

    if set(actual_paths) != set(expected_paths):
        fail(f".gitmodules path set mismatch: expected {sorted(expected_paths)}, got {sorted(actual_paths)}")

    for path, sha in expected_paths.items():
        section = actual_paths[path]
        expected_url = f"https://github.com/{OWNER}/{next(x['name'] for x in submodules if x['path'] == path)}.git"
        if actual_urls.get(section) != expected_url:
            fail(f"unexpected submodule URL for {path}: {actual_urls.get(section)!r}")
        entry = run_git("ls-tree", "HEAD", path).strip()
        fields = entry.split(None, 3)
        if len(fields) != 4 or fields[0] != "160000" or fields[1] != "commit" or fields[2] != sha or fields[3] != path:
            fail(f"gitlink mismatch for {path}: expected {sha}, got {entry!r}")

    print(
        "PORTFOLIO_VALIDATION_PASS "
        f"repositories={len(repositories)} "
        f"submodules={len(submodules)} "
        f"public={actual_public} private={actual_private} "
        f"pinned_gitlinks={len(expected_paths)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
