# Wokwi + AI Orchestrator Integration

## What is integrated

The orchestration worker can route an explicit Wokwi simulation goal to the built-in `wokwi_cli` adapter. The worker runs in GitHub Actions on a hosted Linux runner; the Android device is only the control surface. No Playwright, Chromium, Node, or Python installation is required on the phone.

The adapter validates the selected project directory, `wokwi.toml`, `diagram.json`, and compiled firmware paths before contacting Wokwi. It invokes the CLI without a shell, captures bounded process output, writes a sanitized Serial Monitor log, hashes the evidence, and uploads the log as a short-retention GitHub Actions artifact.

The Wokwi CLI is pinned to v0.29.1 and its Linux x64 binary is SHA-256 checked before execution. On a Live orchestration run, the preflight builds a missing PlatformIO firmware image with PlatformIO Core 6.2.0; it does not forward the Wokwi token to the build process. Other toolchains must provide the compiled firmware declared in `wokwi.toml`. The current per-run simulation cap is 60,000 simulated milliseconds. Simulation failures and timeouts are never automatically retried because provider quota may already have been consumed.

## One-time credential setup

1. Open the Wokwi CI Dashboard and obtain a Wokwi CLI token.
2. Open this repository on GitHub, then Settings → Secrets and variables → Actions.
3. Create a repository secret named `WOKWI_CLI_TOKEN`.
4. Never paste the token into a ChatGPT prompt, issue, source file, or workflow input.

The secret is injected only into the GitHub-hosted runner environment. The integration checks the documented token shape without printing the value. A missing or malformed secret blocks actual simulation; compile and diagram lint remain available.

## Run the included ESP32 smoke project from Android

Open GitHub → this repository → Actions → **Wokwi Firmware Validation** → Run workflow. The workflow compiles the example, lints the Wokwi diagram and, when the repository secret is present, starts a cloud simulation and verifies `WOKWI_SIMULATION_PASS` in Serial Monitor.

The fixture is in `examples/wokwi-esp32-hello/`. It uses PlatformIO, ESP32 DevKit C V4 and Arduino framework. The build is intentionally small and deterministic.

## Run a project through AI Orchestrator

Open GitHub → Actions → **AI Orchestrator** → Run workflow. Set **Live** to true. Use a goal such as:

```text
Run Wokwi simulation project_path=examples/wokwi-esp32-hello timeout_ms=30000 expect_text=WOKWI_SIMULATION_PASS
```

Optional directives are `fail_text=TEXT` and `scenario=relative/path.yaml`. Directive values cannot contain spaces. The project path must remain inside the checked-out repository and include a valid `wokwi.toml`, `diagram.json`, and compiled firmware. Build custom projects in an earlier GitHub Actions step or commit the corresponding firmware artifact only when it is appropriate to store it in the repository.

A successful execution returns the CLI version, bounded timeout, diagram counts, serial-log path, byte count and SHA-256. The sanitized serial log is uploaded under the workflow run's Artifacts tab for three days. The full serial transcript is not stored in the orchestrator state file.

## Cost and privacy boundary

Wokwi CI uses a plan-limited simulation-time allowance. The Free plan is not unlimited, so keep smoke tests short and use a maximum of one minute per orchestrated simulation. Wokwi CI receives the compiled firmware during a cloud simulation; do not submit proprietary firmware, embedded credentials, private keys, or user data unless that transfer is acceptable for the project.

The browser inspection workflow remains read-only and is separate from this CLI simulator. Wokwi's built-in MCP server is experimental; this integration uses the supported CLI path directly rather than claiming a ChatGPT-native MCP connection.
