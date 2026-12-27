# Bubble memory summary

- Date: 2026-12-27
- Source: chatgpt-native
- Conversation: `fragmenthing-v25176-longbench-20261227`
- Bubble: `bubble-001`
- Status: **PARTIAL**

## Intent

Mencapai ide inti Word Kompiler Koreksi & Bukti melalui peningkatan VECIL serta benchmark longitudinal adaptif yang dapat diputar ulang, makin luas, menjaga kualitas lama, dan menghitung adaptasi, forgetting, transfer, dampak, dan biaya.

## User request summary

Pengguna meminta fokus mencapai ide-ide pada dokumen Word sebelumnya, disertai benchmarking longitudinal yang ikut meningkat, efisien, cerdas, dan meluas seiring perkembangan sistem.

## Assistant result digest

Membangun v25.176 dengan VECIL 1.1 dan L-BENCH 1.1. Benchmark kini menyimpan cohort lokal immutable, memisahkan source/author/collection/time, mereplay cohort historis, mengukur adaptasi, forgetting dan backward transfer, menggunakan paired cluster bootstrap, memilih cohort gagal untuk evaluasi ulang, dan menjaga challenge baru sebagai proposal-only. Memperluas M6-M10 untuk konsistensi lintas representasi dan source withdrawal, adapter deklaratif, uncertainty witness, routing komputasi heuristik dan intervensi teks/gambar. Synthetic demo mencakup katalog, formulir administrasi dan tabel teknis. Transfer zero-shot lintas domain gagal dengan benar, sementara adapter spesifik target lulus fixture. OCR dose-response menggunakan Tesseract pada tiga formulir sintetis.

## Decisions

- v25.174 dan v25.175 dipertahankan sebagai baseline; v25.176 adalah rilis eksperimen terbaru.
- Benchmark cohort harus immutable dan replayable; tidak boleh berubah atau ditambah otomatis ke sealed test.
- Setiap tahap baru wajib mengulang task lama dan menghitung forgetting/backward transfer.
- Transfer lintas-domain tidak diaktifkan hanya dari kemiripan nama atau DSL; target holdout harus lulus.
- Data publik hanya boleh masuk setelah rights/license/provenance diperiksa; private/sensitive corpora tetap lokal.
- M9 saat ini heuristik; M10 mengukur efek pada intervensi terkontrol dan bukan bukti mekanisme kausal universal.
- Tidak mengklaim AGI, kesadaran, zero-shot generality, superiority LLM, atau peningkatan data nyata tanpa evaluasi independen.

## Constraints

- Semua hasil LongBench dalam paket adalah synthetic; real-world generalization belum diuji.
- OCR benchmark memakai tiga form yang digambar secara programatis, bukan scan, foto, handwriting, atau data lapangan.
- Android/Termux fisik belum diuji. python -S measurements berasal dari Linux x86_64.
- Energy joules dan human review seconds tidak diukur; nilai tidak tersedia/null.
- Cluster bootstrap di demo menggunakan 10 author clusters per partition; ini masih lemah untuk klaim populasi luas.
- FUNSD licence belum dipastikan dari halaman resmi yang dibaca; XFUND repo CC BY-NC-SA 4.0; MIT code licence PubTables tidak otomatis mencakup dataset artikel.
- Approval receipt dan reviewer attestation saat ini adalah audit record, bukan signature kriptografis.

## Tasks / next steps

- Daftarkan korpus forms nyata yang rights-cleared (target awal 100–500 pages per family) dan lakukan double annotation pada subset.
- Tambah cohort formulir Bahasa Indonesia karena XFUND tidak menyertakan Indonesian.
- Bandingkan manual correction, static rules/OCR dan VECIL pada dataset identik serta kualitas setara.
- Jalankan replay semua cohort pada setiap source release; tambahkan temporal holdout baru dan independent evaluator.
- Uji zero-shot dan few-shot transfer dengan source/author/collection/domain heldout.
- Jalankan v25.176 pada Infinix/Termux: cold start, p95 latency, RSS, disk, SQLite recovery setelah force-stop dan energy bila alat ukur tersedia.

## Evidence

- Source v25.176 SHA-256: f7bfc8cd9144727409cba0b02347236981a251e2a4ffdcd8e5eb8dc0a6aa5218; 3,388,562 bytes.
- Complete package ZIP SHA-256: 075ff9f8dca9a212593f4215d691f3f82fc1f703fe55cfb752ab996f00c49ba0; 7,415,978 bytes; 39 members; 38 SHA256SUMS entries.
- 51/51 integration tests PASS; LongBench 23/23; VECIL 21/21; reference workbench 6/6; 705/705 original comment/docstring refs.
- Fresh-extraction package checker PASS; all manifest hashes match; 3/3 bundled historical cohorts replay; core v25.174/v25.176 --uji output byte-identical with stdout SHA-256 1ba79d58b642c4d353e062819cad5b7daaba8c46eae197f75f57131277381ee0.
- LongBench 1.1: three synthetic domains, three cohorts, 18 runs, 1,620 case results, 35 audit events, three immutable cohort manifests.
- Synthetic adapted trajectory: latest exact accuracy 1.0, mean/max forgetting 0, backward transfer 0; no-adapter average accuracy 0.366667; per-domain target adapter gain +0.633333. This is synthetic only.
- Cross-domain transfer was correctly blocked; target-specific adapters achieved 100% heldout exact accuracy in synthetic fixtures.
- Tesseract 5.5.0 ind+eng: 3 generated forms, 54 perturbations, mean baseline CER 0.01382. Strong dilation/erosion and salt-pepper perturbations greatly worsened CER; rotations sometimes improved it.
- Linux python -S resource: VECIL selftest peak RSS 59,956 KiB / 1.50s; LongBench selftest 64,776 KiB / 0.93s; three-domain demo 64,200 KiB / 0.98s; replay 63,820 KiB / 0.42s. Not Android measurements.
- External dataset candidates and rights gates recorded for FUNSD, XFUND and PubTables-1M; no third-party dataset content was ingested.

## Projects

- Fragmenthing
- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database

## Sources

- User-provided Hipotesis Fragmenthing Kompiler Koreksi dan Bukti.docx.
- Locally generated v25.176 source, package, reports, benchmark DB and cohort manifests (hashes in this record).
- FUNSD official project page: https://guillaumejaume.github.io/FUNSD/index.html
- XFUND Microsoft Research paper/project: https://www.microsoft.com/en-us/research/publication/xfund-a-benchmark-dataset-for-multilingual-visually-rich-form-understanding/ and https://github.com/doc-analysis/XFUND
- PubTables-1M official repository/paper: https://github.com/microsoft/table-transformer and https://arxiv.org/abs/2110.00061

## Private expansion

`memory&context/chats/chatgpt-native/2026-12-27/fragmenthing-v25176-longbench-20261227/bubble-001/record.md`
