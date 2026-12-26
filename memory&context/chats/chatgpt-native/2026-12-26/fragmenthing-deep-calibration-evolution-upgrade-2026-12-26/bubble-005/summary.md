# Fragmenthing v25.174 — source documentation reference refactor

- Date: 2026-12-26
- Bubble: bubble-005
- Status: **VERIFIED**

## Changes
- Removed all 567 lexical source comments and 131 Python docstrings from the main Fragmenthing source.
- Replaced each archived item with a deterministic VORENYX reference marker, preserving the original author watermark `by vorenyx, 2016` and the interpreter shebang.
- Created a separate standard-library Python Reference Workbench containing the exact original text, scopes, original/current line locations, content hashes, tags, lookup/search/scope/line navigation and export features.
- Added full Markdown and JSON exports plus a detailed usage/maintenance guide.
- Bumped release identity to v25.174 while retaining the OCR data fingerprint.

## Validation
- 698/698 markers present, no missing or unknown IDs, marker locations match the registry.
- 0 unarchived source comments; 0 remaining Python docstrings.
- Reference workbench tests: 6/6 PASS, including extracted-package execution.
- Core `--uji` output byte-identical to v25.173.
- `--sig` and `--periksa` report v25.174; 11 embedded assets retained, zero deviations.
- ZIP: 7 members; CRC and every internal SHA-256 entry pass.
- Reference workbench uses Python standard library only and does not import Fragmenthing.

## Limitations
- Python `__doc__` reflection metadata is intentionally removed; original documentation is available from the companion workbench.
- Static-analysis directives such as `# noqa`, `# type: ignore` and `# pragma` are archived too, as requested.
- No Dropbox upload was requested or performed in this bubble.
