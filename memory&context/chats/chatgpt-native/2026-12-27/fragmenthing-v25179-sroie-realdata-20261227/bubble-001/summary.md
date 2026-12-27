# Bubble memory summary

- Date: 2026-12-27
- Source: chatgpt-native
- Conversation: fragmenthing-v25179-sroie-realdata-20261227
- Bubble: bubble-001
- Status: PARTIAL

## Intent

Membuktikan sebagian gagasan Word Kompiler Koreksi & Bukti melalui korpus eksternal berizin, dengan benchmark longitudinal dan batas klaim yang ketat.

## User request summary

Pengguna meminta peningkatan Fragmenthing berlanjut dan hal yang belum terbukti diuji hingga memiliki bukti yang dapat diverifikasi.

## Assistant result digest

v25.179 VECIL 1.5 / L-BENCH 1.5 menambahkan pilot real-data-seeded controlled dari 35 anotasi total SROIE train split tanpa gambar atau OCR transcript. Compiler menyintesis numeric-only mapping O→0/S→5 dari 14 positives, menjaga 3 negatives dan memperbaiki 18/18 holdout controlled examples. Static numeric-span baseline juga 18/18, jadi tidak ada accuracy win atas static rule. Numeric scope merusak 0 label non-numerik dibanding global map yang merusak 12. Batch heterogen mengurangi transaksi 12 menjadi 1 dengan exact rollback. 69 regression tests, VECIL 21/21, LongBench 27/27, references 707/707 dan clean-extraction replay lulus.

## Decisions

- v25.178 dipertahankan sebagai baseline; v25.179 menjadi checkpoint terbaru.
- Hanya metadata minimal dari SROIE train split yang digunakan; tidak menyimpan gambar, OCR transcript, bbox atau field identitas lain.
- partition_group dibuat lokal dan bukan merchant identity; tidak mengklaim merchant-heldout atau independent-source generalization.
- O/0 dan S/5 diinjeksikan ke gold totals; uji ini controlled corruption, bukan akurasi OCR gambar.
- Static numeric-span baseline juga 18/18; tidak ada klaim akurasi lebih tinggi atas static rule.
- Human seconds, energy, Android/Termux dan calibration quality tetap belum terbukti.

## Constraints

- 35 records dari train split saja; 347 official test rows tidak dipakai.
- English Malaysia receipt sample, bukan Indonesian corpus.
- Tidak ada gambar diproses; tidak ada OCR inference pada pixel.
- Local partition groups bukan merchant IDs.
- Human productivity time, joules, real Android performance dan independent annotators belum tersedia.

## Tasks / next steps

- Jalankan OCR pada gambar SROIE berizin dan ukur CER serta exact field accuracy dari pixel.
- Perbesar sampel train dengan partisi terkunci dan official test tetap untouched.
- Tambahkan corpus Indonesia berizin dengan split source/author/collection/time.
- Bandingkan manual correction, static rule, VECIL dan OCR/KIE baseline pada kualitas setara.
- Ukur active human seconds dan joules per correct field pada perangkat fisik.
- Perbaiki calibration menggunakan cohort eksternal berlabel.

## Evidence

- Source SHA-256 1f6b2acb9f0cef016f6b189e38583487a95a2052f26b9f87da3a29994bf270e3.
- Complete ZIP SHA-256 b1e67546ce057fb981e74949d72996c99165f383c220046051047de9c5901927.
- Fixture SHA-256 3c0139a5c3f1da7d6a147e517fc02328fc2c7896f07b28e7a2ed510ac35d6a21.
- Pilot JSON SHA-256 74e13856a2577bf1ab6d9becd50c4780eef940ecea1ce62cf1b923cf4e1919ee; 23/23 checks PASS.
- Train 14/14; negative FP 0/3; holdout 18/18; global map label damage 12; numeric-span damage 0.
- Static numeric-span baseline exact 18/18; candidate ties on accuracy.
- 12 per-document transactions vs one heterogeneous transaction, 91.67% fewer; exact rollback both.
- Five process same-fixture median candidate commit 11.923ms vs baseline per-document commits 76.472ms.
- Regression 69/69; VECIL 21/21; LongBench 27/27; references 707/707; assets 11/11.
- Clean extraction manifest/CRC and replay pass; SQLite baseline/candidate records match source and fixture hashes.
- Core parity stdout SHA-256 1ba79d58b642c4d353e062819cad5b7daaba8c46eae197f75f57131277381ee0.
- Linux Python -S process 2.51s / 70,664 KiB RSS; not Android.

## Projects

- Fragmenthing
- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database

## Sources

- https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE
- https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/blob/main/README.md
- https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/blob/main/LICENSE
- https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/blob/main/NOTICE

## Private expansion

memory&context/chats/chatgpt-native/2026-12-27/fragmenthing-v25179-sroie-realdata-20261227/bubble-001/record.md
