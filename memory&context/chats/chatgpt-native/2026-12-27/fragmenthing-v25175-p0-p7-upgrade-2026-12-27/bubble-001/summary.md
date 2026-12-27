# Bubble memory summary

- Date: 2026-12-27
- Source: chatgpt-native
- Conversation: `fragmenthing-v25175-p0-p7-upgrade-2026-12-27`
- Bubble: `bubble-001`
- Status: **PARTIAL**

## Intent

Meningkatkan Fragmenthing v25.174 melalui kalibrasi, compiler aturan, preview dampak, incremental graph, transaksi/rollback, hierarchical memory, transfer lintas domain, serta runtime low-resource sebagai satu rilis v25.175 P0–P7.

## User request summary

Pengguna meminta eksekusi peningkatan P0 hingga P7 sekaligus, secara paralel, terkendali, terukur, dan dibenchmark secara mendalam.

## Assistant result digest

Membangun v25.175 dari baseline v25.174 dengan VECIL 1.0. Menambahkan kalibrasi berbasis bukti dan drift gate, bounded typed DSL dengan train/negative/source-heldout holdout, preview impact/blast radius, DAG/cache/early cutoff yang diikat ke record source, SQLite transaction/audit/idempotency/exact rollback, hierarchical memory dengan kapasitas fail-closed, dan cross-domain transfer proposal-only. Benchmark sintetis 5 putaran lulus; 51 tes integrasi, 21 self-test, 6 reference tests, 698 marker, paket ZIP terekstrak dan terverifikasi. Physical Android/Termux dan data nyata lintas sumber masih belum diuji.

## Decisions

- v25.174 dipertahankan immutable sebagai baseline; v25.175 menjadi rilis peningkatan.
- Kualitas adalah hard gate; kandidat tanpa bukti train, negative dan source-disjoint holdout tidak dapat dipromosikan.
- VECIL core hanya menggunakan Python standard library dan default concurrency satu worker.
- Transfer lintas domain hanya menghasilkan proposal; tidak ada auto-promotion.
- Memory overflow menolak write baru tanpa menghapus data lama secara otomatis.
- Tidak mengklaim AGI, consciousness, unrestricted cognition atau superiority terhadap LLM.

## Constraints

- Satu file Python utama tetap dapat menjalankan jalur inti; companion/reference/test files disertakan dalam ZIP.
- Tidak ada dependensi pihak ketiga wajib untuk VECIL core.
- SQLite lokal bukan distributed multi-writer database.
- Approval receipt operator merupakan audit string, bukan tanda tangan kriptografis.
- Benchmark sintetis tidak setara validasi data nyata.
- Android/Termux fisik belum diuji.

## Tasks / next steps

- Jalankan runtime v25.175 pada Infinix/Termux dan ukur cold start, RSS, operasi SQLite, proses dihentikan paksa, serta recovery.
- Siapkan korpus katalog/OCR rights-cleared dengan source-heldout dan temporal-heldout dari beberapa sumber independen.
- Bandingkan compiler dengan manual/static rules dan baseline OCR normalization; lakukan independent evaluation.
- Perluas benchmark DAG branching dan ukuran payload untuk memeriksa kapan incremental lebih cepat daripada full recompute.
- Bangun benchmark longitudinal continual learning dan anti-forgetting sebelum klaim transfer umum.

## Evidence

- Source v25.175 SHA-256 2d4408a930cf13c580dbe6a9095a4a5f1ef382bcbdfd2b816acb4d4733402684; 3,278,257 bytes.
- ZIP lengkap SHA-256 92a9d8a0318ce2bb407949a2db9d3b0fc3e37b38344a18a6e72b4d26bcefa184; 4,807,123 bytes; 21 anggota ZIP; CRC dan 20 manifest entries cocok.
- 51/51 integration tests PASS; VECIL self-test 21/21; reference workbench 6/6; original 698/698 markers exact.
- Core --uji v25.175 identik byte-for-byte terhadap v25.174; stdout SHA-256 1ba79d58b642c4d353e062819cad5b7daaba8c46eae197f75f57131277381ee0.
- Benchmark lima putaran pada Linux x86_64/Python 3.13.5: whitespace median 8.823ms, Unicode NFKC 22.315ms, zero-width 8.562ms; masing-masing 30/30 train, 0/30 negative false positive, 15/15 holdout.
- Unsafe O→0 rule produced 4/30 negative false positives and was blocked.
- DAG 128 nodes: 1 computed, 1 early cutoff, 126 cache hits; incremental/full recompute parity 5/5; median cold 7.139ms and incremental 6.543ms; p95 incremental slightly higher.
- 120-record transaction: apply median 57.078ms, rollback median 6.011ms; exact value/digest restoration 5/5; rollback retry ALREADY_ROLLED_BACK; audit chain PASS.
- Isolated VECIL self-test Linux host: 53,788 KiB peak RSS, 0.75s; not physical Android performance.
- Package extracted in fresh directory; SHA manifest, package checker, 51 tests, 21 self-test, 6 reference tests and core parity verified.

## Projects

- Fragmenthing
- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database

## Sources

- User-provided Fragmenthing v25.174 source and complete package.
- User-provided Hipotesis Fragmenthing Kompiler Koreksi dan Bukti Word document.
- Locally generated v25.175 source, ZIP, benchmark JSON and release-validation report (SHA values are listed in this record).

## Private expansion

`memory&context/chats/chatgpt-native/2026-12-27/fragmenthing-v25175-p0-p7-upgrade-2026-12-27/bubble-001/record.md`
