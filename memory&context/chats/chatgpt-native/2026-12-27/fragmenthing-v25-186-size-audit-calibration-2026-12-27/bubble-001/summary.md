# Bubble memory summary

- Date: 2026-12-27
- Source: chatgpt-native
- Conversation: `fragmenthing-v25-186-size-audit-calibration-2026-12-27`
- Bubble: `bubble-001`
- Status: **PARTIAL**

## Intent

Continue upgrading and calibrating Fragmenthing across the seven proof priorities and six cybernetic architecture directions, while auditing package size, removing avoidable duplication, strengthening integrity and preserving all historical evidence.

## User request summary

Continue upgrades, repairs, calibration and expansion across real OCR, independent evaluation, source/merchant generalization, zero-/few-shot transfer, human productivity, energy, Android/Termux and longitudinal learning; explain why v25.185 grew to 48 MB.

## Assistant result digest

Released v25.186 with Cybernetic Fabric 0.3 and a compact three-package distribution. v25.185 was 48,167,448 bytes; two already-compressed historical ZIPs occupied 27,716,313 bytes (57.54%). v25.186 separates current runtime (10,734,409 bytes), historical archives (34,945,182 bytes) and blind review pack (2,097,315 bytes); combined 47,776,906 bytes. All manifests and CRC/SHA checks pass, original historic ZIPs are byte-identical, and the main clean extraction passes 160/160 tests. The OCR cohort and real-world proof limitations remain unchanged.

## Decisions

- Keep v25.186 core as one-file Python; keep Cybernetic Fabric 0.3 companion byte-identical to its embedded payload.
- Default OCR remains Tesseract; RAVEL stays opt-in because no independent source-heldout proof justifies promotion.
- Split main runtime, history and blind reviewer artifacts into separate ZIPs; do not delete original archives or review evidence.
- Keep two old v25.182 modules only as frozen test-support files, not runtime imports.
- Treat SROIE stock split as unknown grouping, not merchant-heldout.
- No new OCR model family was run; PaddleOCR/PP-OCR candidates stay unproven until runtime and model lineage are available.

## Constraints

- P1 uses 24 cases derived from one document/source group; gold comes from PDF text layer, not human adjudication.
- Tesseract baseline and RAVEL are not source-generalization evidence; RAVEL's two views are correlated.
- RapidFuzz is a separate in-project metric implementation, not institutional independent evaluation.
- No raw SROIE images, PaddleOCR-VL or PP-OCR model weights were downloaded or executed.
- No human reviewer session completed; no calibrated Joule measurement; no physical Android/Termux test.
- Public memory excludes raw document images, OCR transcripts, gold labels, reviewer aliases and private expanded records.

## Tasks / next steps

- Run a distinct OCR engine with complete code/model/training/preprocessing lineage on the same frozen image set.
- Acquire multi-source, merchant-labelled, rights-cleared images and run source/merchant-heldout tests.
- Complete two blind human transcriptions, adjudication and active-seconds-per-correct-field study.
- Run zero-shot and bounded few-shot target-domain transfer on sealed groups.
- Measure Joules per correct field with a calibrated physical meter.
- Run physical Android/Termux restart/force-stop, p95 latency, RSS and thermal tests.
- Extend longitudinal ledger with independent real cohorts and forgetting/retention audits.

## Evidence

- v25.185 ZIP 48,167,448 bytes; nested historic ZIPs 27,716,313 bytes (57.54%).
- v25.186 compact ZIP 10,734,409 bytes; SHA-256 efb49e5c590149595da823aee54b2778fbfbb0d5c6d562a67f0e3be51eca5385.
- Historical add-on 34,945,182 bytes; SHA-256 5aad41a39d318de20feee73fcffb161e7fc80aa355a8331fff5c7930cf7b84b3.
- Blind review add-on 2,097,315 bytes; SHA-256 5ff05abf2d69917b20935654f7a35341f0b83fa207ca14e971026c936891eaa9.
- Combined three packages 47,776,906 bytes, 0.81% smaller than v25.185; main-only download is 77.71% smaller.
- Clean extraction 160/160 tests, main manifest 380/380, assets 11/11, VECIL 21/21, synthetic LongBench 27/27.
- Cybernetic demo 11 events/11 objects PASS; CIRCA page-3 smoke 284 pending observations; automation false.
- Eight-run vision ledger hash-chain PASS; physical Android, Joules, human review, independent OCR and merchant holdout remain open.

## Projects

- Fragmenthing
- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database

## Sources

- Compact v25.186 release ZIP SHA-256 efb49e5c590149595da823aee54b2778fbfbb0d5c6d562a67f0e3be51eca5385.
- Historical add-on ZIP SHA-256 5aad41a39d318de20feee73fcffb161e7fc80aa355a8331fff5c7930cf7b84b3.
- Blind adjudication ZIP SHA-256 5ff05abf2d69917b20935654f7a35341f0b83fa207ca14e971026c936891eaa9.
- Official SROIE dataset card: https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/blob/main/README.md.

## Private expansion

`memory&context/chats/chatgpt-native/2026-12-27/fragmenthing-v25-186-size-audit-calibration-2026-12-27/bubble-001/record.md`
