# Bubble memory summary

- Date: 2026-12-27
- Source: chatgpt-native
- Conversation: `fragmenthing-v25178-longitudinal-impact-2026-12-27`
- Bubble: `bubble-001`
- Status: **PARTIAL**

## Intent

Melanjutkan gagasan Word Kompiler Koreksi & Bukti: satu koreksi manusia menjadi aturan minimal yang diverifikasi, diterapkan lintas dokumen dan representasi, dengan blast-radius preview, pembaruan batch inkremental, exact rollback, dan benchmark longitudinal.

## User request summary

Pengguna meminta kelanjutan peningkatan Fragmenthing dengan tetap fokus pada ide Word sebelumnya dan benchmark longitudinal yang semakin meningkat, efisien, cerdas, serta meluas seiring perkembangan.

## Assistant result digest

Membangun v25.178 VECIL 1.4 / L-BENCH 1.4. Compiler menyintesis guarded rule dari contoh, multi-document correction engine memperbarui OCR/tabel/normalized/metadata dan downstream index/answer dalam satu batch atomik, stale preview ditolak, rollback exact/idempotent, semantic consensus dibedakan dari konflik, source withdrawal menginvalidasi output turunan, human-review timer tidak menebak durasi setelah crash, dan impact scaling mengukur blast radius tetap pada arsip membesar. Validasi akhir: 64/64 regresi, VECIL 21/21, LongBench 27/27, references 706/706, clean ZIP extraction dan historical replay PASS.

## Decisions

- v25.174 dipertahankan sebagai baseline historis; v25.178 menjadi rilis saat ini.
- Compiler hanya boleh menghasilkan bounded DSL dari contoh positif/negatif/holdout.
- Guarded normalization mengganti seluruh identifier yang cocok, bukan substring.
- Correction batch harus commit/rollback semua representasi dan output turunan secara atomik.
- Preview terikat ke digest dan versi; perubahan sesudah preview menghasilkan STALE_PLAN tanpa partial write.
- Durasi review hanya dihitung dari monotonic worklog yang selesai; sesi terputus tetap unknown/null.
- Sealed cohorts tidak boleh diubah; cohort baru membutuhkan provenance, rights, labels dan review independen.
- Tidak mengklaim human productivity, energy savings, zero-shot generality atau Android performance tanpa pengukuran langsung.

## Constraints

- Tiga task setting pada productivity benchmark bersifat sintetis dan memakai satu keluarga koreksi identifier terkontrol.
- Human seconds dan joules belum diukur; action reduction hanya proxy hitungan operasi.
- Benchmark Linux Python -S; perangkat Android/Termux belum diuji.
- p95 sub-millisecond sensitif terhadap noise host; tidak membuktikan kompleksitas asimtotik.
- Approval receipt adalah audit string, bukan signature kriptografis.
- Transfer semantik umum lintas-domain belum terbukti.

## Tasks / next steps

- Siapkan corpus Indonesia rights-cleared 100–500 dokumen per keluarga.
- Lakukan double annotation dan source/author/collection/time holdout.
- Bandingkan manual, static OCR/rules, VECIL dan baseline model pada kualitas yang sama.
- Ukur human active seconds, joules, p95 latency dan RSS di perangkat Infinix/Termux.
- Tambahkan fault injection untuk source withdrawal, crash pada tiap boundary transaksi, multi-process contention dan graph fan-out besar.
- Replay cohort lama pada setiap source SHA baru dan tambahkan cohort baru hanya melalui rights/provenance gate.

## Evidence

- Final source v25.178 SHA-256: 7c0c71aabfc5010f70ed662c81c51610c7ba7db0b6078a9412de0e9966721e90; 3,494,476 bytes.
- Complete ZIP SHA-256: d8cb3dbd71704556eaa086db71733f3b690919479af379a9cfde4f7f87dc9069; 2,742,144 bytes; 33 members; 32 SHA manifest entries.
- Regression: VecilTests 51/51 + CorrectionImpactTests 13/13 = 64/64 PASS from clean extraction.
- Self-tests: VECIL 21/21, LongBench 27/27, reference archive 706/706 PASS.
- Core legacy --uji SHA-256: 1ba79d58b642c4d353e062819cad5b7daaba8c46eae197f75f57131277381ee0, identical to v25.174.
- Per synthetic setting: 35 documents, 420/420 target nodes, zero false propagation, precision/recall 1.0, five exact batches, negative abstention 1.0 and rollback exact 1.0.
- Compiled guarded rule: holdout 40/40; negative false positives 0/40; source partitions verified.
- Initial three cohorts plus v25.178 replay: packaged DB has six runs; a fresh extracted copy replayed 3/3 again and reached nine trajectory runs.
- Impact scaling: fixed 24 target nodes at 10/100/1,000 unrelated docs; selective index, unaffected output digests and exact rollback all passed.
- Linux Python -S: VECIL self-test 1.08s / 65,212 KiB; LongBench 2.11s / 70,144 KiB; productivity demo 18.19s / 70,256 KiB.

## Projects

- Fragmenthing
- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database

## Sources

- User-provided Hipotesis Fragmenthing Kompiler Koreksi dan Bukti.docx.
- Locally generated Fragmenthing v25.178 source, reference archive, tests, cohort manifests and benchmark reports.
- Fragmenthing v25.178 complete release ZIP SHA-256 d8cb3dbd71704556eaa086db71733f3b690919479af379a9cfde4f7f87dc9069.

## Private expansion

`memory&context/chats/chatgpt-native/2026-12-27/fragmenthing-v25178-longitudinal-impact-2026-12-27/bubble-001/record.md`
