from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wokwi_prepare import prepare_wokwi_project
from wokwi import WokwiExecutionError


class WokwiPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root / "examples" / "demo"
        self.project.mkdir(parents=True)
        (self.project / "platformio.ini").write_text(
            "[env:esp32dev]\nplatform = espressif32@8.0.0\nboard = esp32dev\nframework = arduino\n",
            encoding="utf-8",
        )
        (self.project / "wokwi.toml").write_text(
            "[wokwi]\nversion = 1\nfirmware = '.pio/build/esp32dev/firmware.bin'\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_dry_run_never_builds_or_requires_secret(self):
        result = prepare_wokwi_project(
            "Run Wokwi simulation",
            self.root,
            live=False,
            environ={},
        )
        self.assertEqual(result["status"], "skipped")
        self.assertEqual(result["reason"], "dry_run_does_not_build_or_consume_quota")

    def test_live_build_fails_closed_without_wokwi_secret(self):
        with self.assertRaisesRegex(WokwiExecutionError, "configure WOKWI_CLI_TOKEN"):
            prepare_wokwi_project(
                "Run Wokwi simulation",
                self.root,
                live=True,
                environ={},
            )

    def test_rejects_project_path_traversal(self):
        with self.assertRaisesRegex(WokwiExecutionError, "repository-relative"):
            prepare_wokwi_project(
                "Run Wokwi simulation project_path=../outside",
                self.root,
                live=True,
                environ={"WOKWI_CLI_TOKEN": "wok_" + "A" * 40},
            )

    def test_existing_firmware_skips_platformio_install(self):
        firmware = self.project / ".pio" / "build" / "esp32dev" / "firmware.bin"
        firmware.parent.mkdir(parents=True)
        firmware.write_bytes(b"firmware")
        result = prepare_wokwi_project(
            "Run Wokwi simulation project_path=examples/demo",
            self.root,
            live=True,
            environ={"WOKWI_CLI_TOKEN": "wok_" + "A" * 40},
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["build"], "prebuilt")

    def test_platformio_build_is_pinned_and_token_is_not_forwarded(self):
        def fake_run(command, **kwargs):
            self.assertNotIn("WOKWI_CLI_TOKEN", kwargs["env"])
            if command[0] == "pio":
                firmware = self.project / ".pio" / "build" / "esp32dev" / "firmware.bin"
                firmware.parent.mkdir(parents=True, exist_ok=True)
                firmware.write_bytes(b"built firmware")
            elif command[-1] != "platformio==6.2.0":
                raise AssertionError(f"unexpected build command: {command}")
            return None

        with patch("wokwi_prepare.subprocess.run", side_effect=fake_run) as runner:
            result = prepare_wokwi_project(
                "Run Wokwi simulation project_path=examples/demo",
                self.root,
                live=True,
                environ={"WOKWI_CLI_TOKEN": "wok_" + "B" * 40, "PATH": os.environ.get("PATH", "")},
            )
        self.assertEqual(result["build"], "platformio")
        self.assertEqual(runner.call_count, 2)


if __name__ == "__main__":
    unittest.main()
