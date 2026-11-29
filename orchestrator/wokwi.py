from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import tomllib
from pathlib import Path
from typing import Any

MAX_SIMULATION_TIMEOUT_MS = 60_000
DEFAULT_SIMULATION_TIMEOUT_MS = 30_000
MAX_SERIAL_LOG_BYTES = 128 * 1024
MAX_PROCESS_OUTPUT_BYTES = 32 * 1024
PROCESS_TIMEOUT_SECONDS = 180
DEFAULT_PROJECT_PATH = "examples/wokwi-esp32-hello"

_DIRECTIVE_RE = re.compile(
    r"(?<!\S)(project_path|timeout_ms|expect_text|fail_text|scenario)=([^\s]+)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"wok_[A-Za-z0-9_-]{40}")


class WokwiExecutionError(RuntimeError):
    """A bounded, redacted Wokwi error with an explicit uncertain outcome flag."""

    def __init__(self, message: str, *, uncertain: bool = False) -> None:
        super().__init__(message)
        self.uncertain = bool(uncertain)
        self.idempotent = False


def is_wokwi_simulation_goal(goal: str) -> bool:
    text = str(goal or "").lower()
    return "wokwi" in text and any(
        marker in text
        for marker in (
            "simulate",
            "simulation",
            "simulasi",
            "firmware",
            "serial monitor",
            "wokwi-cli",
        )
    )


def parse_wokwi_directives(goal: str) -> dict[str, Any]:
    values: dict[str, str] = {}
    for key, value in _DIRECTIVE_RE.findall(str(goal or "")):
        values[key.lower()] = value

    raw_timeout = values.get("timeout_ms", str(DEFAULT_SIMULATION_TIMEOUT_MS))
    try:
        timeout_ms = int(raw_timeout, 10)
    except (TypeError, ValueError) as exc:
        raise WokwiExecutionError("timeout_ms must be an integer.") from exc
    if not 1_000 <= timeout_ms <= MAX_SIMULATION_TIMEOUT_MS:
        raise WokwiExecutionError(
            f"timeout_ms must be between 1000 and {MAX_SIMULATION_TIMEOUT_MS}."
        )

    project_path = values.get("project_path", DEFAULT_PROJECT_PATH)
    if not project_path or len(project_path) > 240:
        raise WokwiExecutionError("project_path is missing or too long.")

    scenario = values.get("scenario", "")
    if len(scenario) > 240:
        raise WokwiExecutionError("scenario path is too long.")

    expect_text = values.get("expect_text", "")
    fail_text = values.get("fail_text", "")
    if len(expect_text) > 300 or len(fail_text) > 300:
        raise WokwiExecutionError("Serial Monitor assertions are limited to 300 characters.")

    return {
        "project_path": project_path,
        "timeout_ms": timeout_ms,
        "expect_text": expect_text,
        "fail_text": fail_text,
        "scenario": scenario,
    }


def _safe_relative_path(value: str, *, label: str) -> Path:
    raw = str(value or "").strip()
    if not raw or "\\" in raw:
        raise WokwiExecutionError(f"{label} must be a non-empty POSIX relative path.")
    candidate = Path(raw)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise WokwiExecutionError(f"{label} must stay inside the Wokwi project.")
    return candidate


def _resolve_file(base: Path, value: str, *, label: str) -> Path:
    relative = _safe_relative_path(value, label=label)
    try:
        resolved = (base / relative).resolve(strict=True)
        resolved.relative_to(base.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError(f"{label} is missing or escapes the project directory.") from exc
    if not resolved.is_file():
        raise WokwiExecutionError(f"{label} does not point to a file.")
    return resolved


def validate_project(repository_root: Path, project_path: str, scenario: str = "") -> tuple[Path, dict[str, Any]]:
    root = Path(repository_root).resolve(strict=True)
    project_relative = _safe_relative_path(project_path, label="project_path")
    try:
        project = (root / project_relative).resolve(strict=True)
        project.relative_to(root)
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError("project_path is missing or escapes the repository.") from exc
    if not project.is_dir():
        raise WokwiExecutionError("project_path must identify a directory.")

    config_path = _resolve_file(project, "wokwi.toml", label="wokwi.toml")
    diagram_path = _resolve_file(project, "diagram.json", label="diagram.json")
    try:
        with config_path.open("rb") as handle:
            config = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise WokwiExecutionError("wokwi.toml is not valid TOML.") from exc

    wokwi_config = config.get("wokwi")
    if not isinstance(wokwi_config, dict) or wokwi_config.get("version") != 1:
        raise WokwiExecutionError("wokwi.toml must contain [wokwi] version = 1.")
    firmware = str(wokwi_config.get("firmware") or "").strip()
    if not firmware:
        raise WokwiExecutionError("wokwi.toml must declare a compiled firmware path.")
    _resolve_file(project, firmware, label="firmware")
    elf = str(wokwi_config.get("elf") or "").strip()
    if elf:
        _resolve_file(project, elf, label="elf")

    try:
        diagram = json.loads(diagram_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WokwiExecutionError("diagram.json is not valid UTF-8 JSON.") from exc
    if not isinstance(diagram, dict) or diagram.get("version") != 1:
        raise WokwiExecutionError("diagram.json must be an object with version = 1.")
    parts = diagram.get("parts")
    connections = diagram.get("connections")
    if not isinstance(parts, list) or not parts:
        raise WokwiExecutionError("diagram.json must contain at least one part.")
    if not isinstance(connections, list):
        raise WokwiExecutionError("diagram.json connections must be an array.")
    seen_ids: set[str] = set()
    for part in parts:
        if not isinstance(part, dict):
            raise WokwiExecutionError("diagram.json contains a malformed part.")
        part_id = str(part.get("id") or "").strip()
        part_type = str(part.get("type") or "").strip()
        if not part_id or not part_type or part_id in seen_ids:
            raise WokwiExecutionError("diagram.json contains a missing or duplicate part id/type.")
        seen_ids.add(part_id)

    if scenario:
        _resolve_file(project, scenario, label="scenario")
    return project, {
        "firmware": firmware,
        "elf": elf,
        "diagram_path": str(diagram_path.relative_to(root)).replace(os.sep, "/"),
        "part_count": len(parts),
        "connection_count": len(connections),
    }


def _redact_text(value: str, token: str) -> str:
    text = str(value or "")
    if token:
        text = text.replace(token, "[REDACTED_WOKWI_CLI_TOKEN]")
    text = _TOKEN_RE.sub("[REDACTED_WOKWI_CLI_TOKEN]", text)
    text = re.sub(r"(?i)Bearer\s+[^\s]+", "Bearer [REDACTED]", text)
    text = re.sub(r"(?i)(api[_-]?key|access[_-]?token|password)\s*[:=]\s*[^\s,;]+", r"\1=[REDACTED]", text)
    return text


def run_cli(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> tuple[int, str]:
    """Run the CLI without a shell and retain only a bounded output tail."""
    try:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
    except OSError as exc:
        raise WokwiExecutionError(f"Could not start Wokwi CLI: {type(exc).__name__}.") from exc

    captured = bytearray()
    lock = threading.Lock()

    def drain_output() -> None:
        stream = process.stdout
        if stream is None:
            return
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            encoded = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8", "replace")
            with lock:
                remaining = MAX_PROCESS_OUTPUT_BYTES - len(captured)
                if remaining > 0:
                    captured.extend(encoded[-remaining:])

    reader = threading.Thread(target=drain_output, name="wokwi-cli-output", daemon=True)
    reader.start()
    try:
        return_code = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.wait()
        reader.join(timeout=5)
        raise WokwiExecutionError(
            "Wokwi CLI exceeded the host process timeout; simulation outcome is uncertain and was not retried.",
            uncertain=True,
        ) from exc
    reader.join(timeout=5)
    with lock:
        output = captured.decode("utf-8", "replace")
    return int(return_code), output


def _prepare_serial_log(project: Path, relative_path: Path, token: str) -> tuple[Path, str, int]:
    artifact_dir = project / ".orchestrator-artifacts"
    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        resolved_dir = artifact_dir.resolve(strict=True)
        resolved_dir.relative_to(project.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError("Serial log directory is unsafe or unavailable.") from exc

    log_path = project / relative_path
    if log_path.is_symlink():
        raise WokwiExecutionError("Refusing a symlinked Wokwi serial evidence file.")
    try:
        resolved_log = log_path.resolve(strict=True)
        resolved_log.relative_to(project.resolve(strict=True))
        if not resolved_log.is_file():
            raise WokwiExecutionError("Wokwi Serial Monitor evidence is not a regular file.")
        file_size = resolved_log.stat().st_size
        with resolved_log.open("rb") as handle:
            if file_size > MAX_SERIAL_LOG_BYTES:
                handle.seek(file_size - MAX_SERIAL_LOG_BYTES)
            raw = handle.read(MAX_SERIAL_LOG_BYTES)
    except WokwiExecutionError:
        raise
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError(
            "Wokwi CLI did not produce a safe Serial Monitor log; simulation outcome is uncertain.",
            uncertain=True,
        ) from exc
    decoded = raw.decode("utf-8", "replace")
    sanitized = _redact_text(decoded, token)
    encoded = sanitized.encode("utf-8")
    try:
        log_path.write_bytes(encoded)
    except OSError as exc:
        raise WokwiExecutionError("Could not persist sanitized Serial Monitor evidence.", uncertain=True) from exc
    return log_path, sanitized, len(encoded)


def execute_wokwi_simulation(node: Any, repository_root: Path) -> dict[str, Any]:
    node_input = getattr(node, "input", {})
    if not isinstance(node_input, dict):
        raise WokwiExecutionError("Wokwi node input must be an object.")

    project_path = str(node_input.get("project_path") or DEFAULT_PROJECT_PATH)
    scenario = str(node_input.get("scenario") or "")
    project, project_meta = validate_project(repository_root, project_path, scenario)

    timeout_ms = node_input.get("timeout_ms", DEFAULT_SIMULATION_TIMEOUT_MS)
    if isinstance(timeout_ms, bool):
        raise WokwiExecutionError("timeout_ms must be an integer.")
    try:
        timeout_ms = int(timeout_ms)
    except (TypeError, ValueError) as exc:
        raise WokwiExecutionError("timeout_ms must be an integer.") from exc
    if not 1_000 <= timeout_ms <= MAX_SIMULATION_TIMEOUT_MS:
        raise WokwiExecutionError(
            f"timeout_ms must be between 1000 and {MAX_SIMULATION_TIMEOUT_MS}."
        )

    expect_text = str(node_input.get("expect_text") or "")
    fail_text = str(node_input.get("fail_text") or "")
    if not expect_text:
        raise WokwiExecutionError(
            "expect_text is required so a timed-out simulation cannot be reported as a pass."
        )
    if len(expect_text) > 300 or len(fail_text) > 300:
        raise WokwiExecutionError("Serial Monitor assertions are limited to 300 characters.")

    token = os.environ.get("WOKWI_CLI_TOKEN", "")
    if not re.fullmatch(r"wok_[A-Za-z0-9_-]{40}", token):
        raise WokwiExecutionError(
            "WOKWI_CLI_TOKEN is missing or invalid. Add the token as a GitHub Actions repository secret; do not paste it into a prompt."
        )

    cli = shutil.which("wokwi-cli")
    if not cli:
        raise WokwiExecutionError("Verified Wokwi CLI binary is not installed on this runner.")

    version_code, version_output = run_cli(
        [cli, "--version"],
        cwd=project,
        env=os.environ.copy(),
        timeout_seconds=10,
    )
    if version_code != 0:
        raise WokwiExecutionError(
            "Wokwi CLI version check failed: " + _redact_text(version_output, token)[-2_000:]
        )
    cli_version = _redact_text(version_output.strip(), token)[:120]

    workflow_id = str(node_input.get("workflow_id") or "workflow")
    node_id = str(getattr(node, "id", "wokwi") or "wokwi")
    identity = hashlib.sha256(f"{workflow_id}:{node_id}".encode("utf-8")).hexdigest()[:16]
    serial_relative = Path(".orchestrator-artifacts") / f"wokwi-serial-{identity}.log"
    artifact_dir = project / ".orchestrator-artifacts"
    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir.resolve(strict=True).relative_to(project.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError("Serial log directory is unsafe or unavailable.") from exc
    serial_log_path = project / serial_relative
    if os.path.lexists(str(serial_log_path)):
        raise WokwiExecutionError("Refusing to overwrite evidence from a previous Wokwi attempt.")

    command = [
        cli,
        ".",
        "--timeout",
        str(timeout_ms),
        "--timeout-exit-code",
        "1",
        "--serial-log-file",
        serial_relative.as_posix(),
    ]
    if expect_text:
        command.extend(["--expect-text", expect_text])
    if fail_text:
        command.extend(["--fail-text", fail_text])
    if scenario:
        command.extend(["--scenario", scenario])

    exit_code, cli_output = run_cli(
        command,
        cwd=project,
        env=os.environ.copy(),
        timeout_seconds=PROCESS_TIMEOUT_SECONDS,
    )
    output_excerpt = _redact_text(cli_output, token)[-4_000:]

    log_path, serial_output, serial_bytes = _prepare_serial_log(project, serial_relative, token)
    if exit_code != 0:
        raise WokwiExecutionError(
            "Wokwi simulation returned a non-zero exit code; quota consumption may have occurred and the run was not retried. "
            + output_excerpt,
            uncertain=True,
        )
    if expect_text and expect_text not in serial_output:
        raise WokwiExecutionError(
            "Wokwi simulation exited successfully but the expected Serial Monitor text was absent; result is uncertain.",
            uncertain=True,
        )
    if fail_text and fail_text in serial_output:
        raise WokwiExecutionError(
            "Wokwi Serial Monitor contained configured fail_text; result is uncertain.",
            uncertain=True,
        )

    serial_sha256 = hashlib.sha256(serial_output.encode("utf-8")).hexdigest()
    try:
        relative_log = log_path.resolve(strict=True).relative_to(Path(repository_root).resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise WokwiExecutionError("Serial evidence path escaped the repository.") from exc

    return {
        "status": "passed",
        "tool": "wokwi_cli",
        "project_path": project_path,
        "cli_version": cli_version,
        "timeout_ms": timeout_ms,
        "simulation_quota_budget_ms": timeout_ms,
        "firmware": project_meta["firmware"],
        "elf": project_meta["elf"],
        "diagram_part_count": project_meta["part_count"],
        "diagram_connection_count": project_meta["connection_count"],
        "expected_text": expect_text or None,
        "fail_text": fail_text or None,
        "serial_log_file": relative_log.as_posix(),
        "serial_log_bytes": serial_bytes,
        "serial_log_sha256": serial_sha256,
        "exit_code": exit_code,
        "evidence_mode": "sanitized_serial_monitor_artifact",
    }
