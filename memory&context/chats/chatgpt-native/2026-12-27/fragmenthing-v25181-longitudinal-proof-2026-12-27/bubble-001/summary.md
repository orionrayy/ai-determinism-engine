# Bubble memory summary

- Date: 2026-12-27
- Source: chatgpt-native
- Conversation: `fragmenthing-v25181-longitudinal-proof-2026-12-27`
- Bubble: `bubble-001`
- Status: **PARTIAL**

## Intent

Mendorong Fragmenthing dari benchmark sintetis menuju pembuktian pada anotasi receipt nyata, mempertahankan cohort historis lintas source release, menjaga integritas compiler, dan membedakan klaim yang terbukti dari yang masih membutuhkan data/alat eksternal.

## User request summary

Pengguna meminta peningkatan yang ambisius dan terus berkembang menuju ide Word Kompiler Koreksi & Bukti, dengan benchmark longitudinal yang semakin efisien, cerdas dan meluas; semua klaim yang belum terbukti harus dibuktikan tanpa mengorbankan integritas, kualitas atau akurasi.

## Assistant result digest

Membangun dan memvalidasi v25.181 (VECIL-1.7 / L-BENCH-1.7). Menambahkan/menutup pilot SROIE real-annotation-seeded controlled corruption pada 27 metadata rows (8 train, 19 receipt-ID-disjoint holdout internal) yang menunjukkan compiled numeric-scoped rule 19/19 exact, 0/8 synthetic text-control FP, global map 8/8 control FP, 76 representations dan 152 outputs verified, stale-plan refusal serta exact rollback pada lima run. Ledger mencatat 15 runs lintas source v25.179/v25.180/v25.181 dengan audit chain PASS. LongBench synthetic membawa 3 cohort/3 domain melewati empat source generations v25.178-v25.181: 15 runs, 900 cases, 18 audit events; v25.181 replay 3/3 dengan 100% metric pada fixture. Memperbaiki pelaporan train_exact boolean/count dan menambah train_all_exact/train_accuracy. Final ZIP 63 files, 62 SHA entries, clean extraction/replay verified.

## Decisions

- v25.181 adalah current release candidate; v25.178-v25.180 dipertahankan sebagai lineage pembanding.
- SROIE pilot adalah real-annotation-seeded controlled corruption, bukan raw OCR benchmark.
- 27 records berasal dari HF Viewer train split; hanya receipt_id dan gold_total disimpan; 8/19 split internal berdasarkan receipt ID.
- Lima run pada cohort yang sama adalah replikasi komputasi, bukan sampel independen.
- Metrik historis v25.178/v25.179 train_exact=1/40 adalah bug reporting; v25.180 memperbaiki count; v25.181 menambah train_all_exact/train_accuracy tanpa mengubah data historis.
- Zero-shot/domain generalization, human time, energy, real OCR recognition dan Android belum boleh dipromosikan.
- No source repository main branch or production deployment was modified.

## Constraints

- SROIE holdout bukan official test, bukan merchant-heldout dan bukan temporal-heldout.
- Noise 0→O / 5→S diinjeksi pada gold entity annotation, bukan raw OCR transcript/gambar.
- Negative text controls 8/8 bersifat sintetis.
- LongBench 3 domain memakai fixture sintetis satu correction family, bukan tiga real-world corpus independen.
- Human seconds and joules are null; no confidence interval for population due one convenience cohort.
- Linux Python -S measurements are not Infinix/Termux measurements.
- Earlier 51+13 grouped regression suites were executed and passed, but their full suite sources/logs are not included; bundled reproducible unit tests are 10/10 plus self-tests.

## Next steps

- Acquire rights-cleared raw SROIE image/OCR payload access and run true OCR recognition, not annotation corruption.
- Create larger receipt cohorts with merchant/source/time disjoint partitions and independent annotation/adjudication.
- Add independent baseline OCR/IE pipelines and compare at matched quality and compute budgets.
- Add a second real domain with rights-cleared forms or tables and measure zero-shot vs few-shot transfer separately.
- Run physical Infinix/Termux acceptance: RSS, p95 latency, force-stop recovery, SQLite durability, disk and energy if measurable.
- Measure actual human active time through observed review sessions before asserting productivity benefit.

## Evidence

- v25.181 source SHA-256 cd52adc4ccc5dea41c8c8702e5a025f67cedd056aac57948c3a5b1a7d4e1bad9; 3,532,442 bytes.
- Complete ZIP SHA-256 a6b9d6d392caa93c99c99e80df8dcfbf4751a4e6b3ee527def51a7ae91e02b1b; 9,619,612 bytes; 63 files; 62 SHA256SUMS entries.
- Reference archive 706 markers; SHA-256 0e1f2d12eb381f0c8a45ff2a8cccfc434ce9c4f8154150a2a4ff7f3f7857e510.
- SROIE cohort digest 8376a586c3261cdf419430478db3bdb6b4a5f756ed90303ec9f894b50fa86405; 27 minimal records, fields receipt_id/gold_total only.
- SROIE ledger 15 runs across v25.179/v25.180/v25.181; proof audit chain PASS. Per release: 5 runs, 8/8 train, 19/19 internal holdout, numeric scoped text control FP 0/8, global map control FP 8/8, exact rollback, stale-plan refusal.
- SROIE v25.181 batch median commit 8.5198 ms vs 43.9877 ms median aggregate single-document commits; 19 transactions to 1. Host local SQLite microbenchmark, not human/energy measurement.
- LongBench DB SHA 76ee6d10186a2b747be9f817b317799827987fc02b7a2bb65d5a236bbe0db373; 15 runs, 900 cases, 18 audits, 3 immutable synthetic cohorts, 4 source generations.
- LongBench v25.181: 3/3 domains replayed; exact accuracy 1.0, blast precision/recall1, FP0, critical errors0, rollback1, train40/40, train_all_exact true, train_accuracy1.0.
- Bundled tests 10/10; VECIL self-test21/21; LongBench self-test27/27; embedded assets11/11; legacy --uji byte-identical to v25.178.
- Clean extraction final ZIP: CRC PASS, manifest62/62, unit10/10, self-tests21/21 and27/27, SROIE audit PASS, LongBench replay3/3 (180 case rows) from disposable DB.

## Projects

- Fragmenthing
- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database

## Sources

- User-provided Hipotesis_Fragmenthing_Kompiler_Koreksi_dan_Bukti.docx.
- Huang et al. (2019), ICDAR2019 SROIE; Hugging Face dataset card https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE (CC BY 4.0 metadata).
- Local v25.181 source, immutable cohort, SQLite ledgers, tests and release package; exact hashes are listed in this record.

## Private expansion

`memory&context/chats/chatgpt-native/2026-12-27/fragmenthing-v25181-longitudinal-proof-2026-12-27/bubble-001/record.md`
