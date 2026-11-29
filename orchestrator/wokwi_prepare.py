from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

try:
    from .wokwi import (
        DEFAULT_PROJECT_PATH,
        WokwiExecutionError,
        is_wokwi_simulation_goal,
        parse_wokwi_directives,
    )
except ImportError:
    from wokwi import (
        DEFAULT_PROJECT_PATH,
        WokwiExecutionError,
        is_wokwi_simulation_goal,
        parse_wokwi_directives,
    )

WOKWI_TOKEN_RE = re.compile(r"wok_[A-Za-z0-9_-]{40}")
PLATFORMIO_CORE_VERSION = "6.2.0"


def _project_directory(root: Path, relative_value: str) -> Path:
    raw = str(relative_value or "").strip()
    candidate = Path(raw)
    if not raw or "\\" in raw or candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise WokwiExecutionError("Wokwi project_path must be a safe repository-relative path.")
    try:
        project = (root / candidate).resolve(strict=True)
        project.relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError("Wokwi project_path is missing or escapes the repository.") from exc
    if not project.is_dir():
        raise WokwiExecutionError("Wokwi project_path must identify a directory.")
    return project


def prepare_wokwi_project(
    goal: str,
    repository_root: Path,
    *,
    live: bool,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a PlatformIO firmware image only for a confirmed live simulation."""
    if not is_wokwi_simulation_goal(goal):
        return {"status": "skipped", "reason": "not_a_wokwi_simulation_goal"}
    if not live:
        return {"status": "skipped", "reason": "dry_run_does_not_build_or_consume_quota"}

    env = dict(os.environ if environ is None else environ)
    token = env.get("WOKWI_CLI_TOKEN", "")
    if not WOKWI_TOKEN_RE.fullmatch(token):
        raise WokwiExecutionError(
            "Wokwi build is blocked: configure WOKWI_CLI_TOKEN as a GitHub Actions repository secret before Live execution."
        )

    root = Path(repository_root).resolve(strict=True)
    directives = parse_wokwi_directives(goal)
    project = _project_directory(root, str(directives.get("project_path") or DEFAULT_PROJECT_PATH))
    config_path = project / "wokwi.toml"
    if not config_path.is_file():
        raise WokwiExecutionError("wokwi.toml is required before preparing Wokwi firmware.")
    try:
        with config_path.open("rb") as handle:
            config = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise WokwiExecutionError("wokwi.toml is not valid TOML.") from exc
    wokwi_config = config.get("wokwi")
    if not isinstance(wokwi_config, dict):
        raise WokwiExecutionError("wokwi.toml must contain a [wokwi] section.")
    firmware_value = str(wokwi_config.get("firmware") or "").strip()
    if not firmware_value:
        raise WokwiExecutionError("wokwi.toml must declare the firmware output path.")
    firmware_relative = Path(firmware_value)
    if firmware_relative.is_absolute() or "\\" in firmware_value or any(part == ".." for part in firmware_relative.parts):
        raise WokwiExecutionError("Wokwi firmware output path must stay inside the project.")
    firmware_path = project / firmware_relative
    try:
        firmware_resolved = firmware_path.resolve(strict=False)
        firmware_resolved.relative_to(project)
    except ValueError as exc:
        raise WokwiExecutionError("Wokwi firmware output path escapes the project.") from exc

    if firmware_resolved.is_file():
        return {
            "status": "ready",
            "build": "prebuilt",
            "project_path": project.relative_to(root).as_posix(),
            "firmware": firmware_resolved.relative_to(root).as_posix(),
        }

    platformio_config = project / "platformio.ini"
    if not platformio_config.is_file():
        raise WokwiExecutionError(
            "Compiled Wokwi firmware is missing and this project has no platformio.ini. "
            "Build it in a preceding CI step or supply the matching firmware before simulation."
        )

    build_env = dict(env)
    build_env.pop("WOKWI_CLI_TOKEN", None)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            f"platformio=={PLATFORMIO_CORE_VERSION}",
        ],
        cwd=str(root),
        env=build_env,
        check=True,
        timeout=240,
    )
    subprocess.run(
        ["pio", "run", "-d", str(project)],
        cwd=str(root),
        env=build_env,
        check=True,
        timeout=600,
    )
    if not firmware_resolved.is_file():
        raise WokwiExecutionError("PlatformIO build completed without producing the firmware declared in wokwi.toml.")
    return {
        "status": "ready",
        "build": "platformio",
        "platformio_version": PLATFORMIO_CORE_VERSION,
        "project_path": project.relative_to(root).as_posix(),
        "firmware": firmware_resolved.relative_to(root).as_posix(),
    }


def main() -> int:
    goal = os.environ.get("ORCHESTRATOR_GOAL", "")
    live = (
        os.environ.get("ORCHESTRATOR_LIVE", "false").lower() == "true"
        or os.environ.get("ORCHESTRATOR_REQUESTED_MODE", "").lower() == "live"
    )
    try:
        result = prepare_wokwi_project(goal, Path.cwd(), live=live)
    except (WokwiExecutionError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"WOKWI_PREPARE_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"WOKWI_PREPARE_{str(result.get('status') or 'unknown').upper()}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
