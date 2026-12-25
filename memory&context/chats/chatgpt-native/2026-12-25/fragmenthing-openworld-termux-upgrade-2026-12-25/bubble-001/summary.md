# Bubble memory summary

- Date: 2026-12-25
- Source: chatgpt-native
- Conversation: `fragmenthing-openworld-termux-upgrade-2026-12-25`
- Bubble: `bubble-001`
- Status: **VERIFIED**

## Intent

Upgrade Fragmenthing from v25.167 with measured open-world class adaptation improvements and lightweight core startup suitable for testing on Android Termux.

## User request summary

User asked to continue development and upgrade, then replace the current Fragmenthing single-file Python and latest ZIP in Dropbox, deleting only the superseded releases.

## Assistant result digest

Built v25.168. Fixed delayed class-head expansion after externally labeled novel classes; added per-class support status and v1.2 state migration. Made OCR/ECCA packages optional at core startup. Verified 26/26 lifelong tests, 34/34 general controller tests, 9/9 MetaKernel tests, OCR suite PASS, exact legacy JSON parity, and 600/600 post-feedback predictions in a controlled synthetic open-world diagnostic. Python -S core tests pass at 30/30 + 72/72; host RSS 79,988 KiB. Android hardware performance and real-world general accuracy remain unverified.

## Decisions

- Promote new externally labeled classes immediately by retraining the task-local output head; do not wait for the eight-feedback batch.
- Label one-example class predictions as provisional until at least two independent labels support the class.
- Keep task models isolated and preserve v1.2/v1.1/v1.0 state migration.
- Keep NumPy/Pillow/SciPy optional for core startup; OCR and ECCA specialist operations report missing dependencies clearly.
- Do not describe the synthetic 600/600 diagnostic as general or real-world accuracy.
- Preserve older historical Dropbox archives; replace only the currently identified canonical Python file and latest v25.161 ZIP.

## Constraints

- Free-first; no new third-party runtime dependency.
- Low-resource Android Termux is a target, but physical-device test not performed in this turn.
- Core startup must work without site-packages; OCR requires NumPy/Pillow/SciPy and ECCA/lifelong requires NumPy.
- Public repo contains only sanitized project summary; detailed results remain in private vault.
- No global accuracy or AGI claims from synthetic benchmark results.

## Tasks / next steps

- Replace Dropbox /fragmenthing.py and newest v25.161 ZIP after exact mutation confirmation and successful upload verification.
- Run the v25.168 core and OCR smoke tests on the actual Android Termux device.
- Build source-held-out, temporal-held-out, task-family-held-out open-world benchmarks with noisy feedback and forced memory eviction.
- Measure Android p50/p95 latency, peak RSS, state size, cold start and energy/battery impact.

## Evidence

- Source SHA-256: d46137e6b75b43f6ac6f28c8934e78ccc4f8374c9e88855e010d22bde64a7372.
- ZIP SHA-256: 6c98883ec81dd415e47ce75b6173ca115707b0844a6d82ef2eb7d7ec0ee6f252; ZIP CRC verification passed; 9 members.
- --lifelong-uji 26/26; --ecca-general-uji 34/34; --meta-uji 9/9; --sel-uji PASS; --uji 30/30 + 72/72; exact legacy JSON parity.
- Synthetic open-world 50 seeds × 12 queries: v25.167 baseline 250/600 (41.67%); v25.168 600/600 (100%) after the new class label feedback.
- python3 -S --uji: 30/30 + 72/72; 9.66 s; max RSS 79,988 KiB on Linux/Python 3.13.5, not Android.
- Dropbox audit found /fragmenthing.py last modified 2026-12-20 and latest named ZIP v25.161 modified 2026-12-24; exact overwrite paths established.

## Projects

- Fragmenthing
- ai-determinism-engine
- project-memory-and-database

## Sources

- https://github.com/orionrayy/ai-determinism-engine
- https://github.com/orionrayy/project-memory-and-database

## Private expansion

`orionrayy/project-memory-and-database/memory&context/chats/chatgpt-native/2026-12-25/fragmenthing-openworld-termux-upgrade-2026-12-25/bubble-001/record.md`
