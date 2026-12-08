# PKL Rheva V9 rebuild request — screenshot audit and binary blocker

- Date: 2026-12-08
- Bubble: bubble-004
- Status: REBUILD_BLOCKED_BY_MISSING_V9_BYTES
- User instruction: use V9 as the rebuild baseline; V17 recovery is no longer required for this request.

## Screenshot review
- Screenshot shows Widaningsih / PT Satya Utama Boga, BAB II, section 2.1 and 2.2.
- Table 2.1 splits the 'Tanggal pendirian' row across pages; the continued page begins with a repeated table header and a fragment ('Oktober 2026') detached from its first-page context.
- Large unused space and continuation placement make the pagination visually weak.
- Report body contains internal/editorial working language: 'Dalam pesan awal', 'pesan siswa', 'status dalam laporan', 'belum tersedia', 'perlu konfirmasi HRD', and instructions/placeholders such as '[Salin persis dari sumber resmi perusahaan]' and '[Nama dokumen/tanggal/HRD]'. These must not remain in the submitted narrative.
- Distinguish the final report narrative from a private evidence-gap/verification ledger. Unverified dates, history, vision/mission, certification and company facts must not be invented while removing editorial text.

## Retrieval checks
- Targeted Library searches for V9 package name and report identity did not surface the report DOCX/PDF/ZIP source bytes.
- Targeted Dropbox searches for Paket_Laporan_PKL_RhevaStyle_V9_2026-12-08, Widaningsih/PT Satya Utama Boga, Tyaz/PLN and Rheva returned no results.
- /mnt/data contains only the user screenshot; V9 DOCX and package are not mounted.
- Earlier repository checks found PKL history records but not V9 binaries in the relevant GitHub repositories.

## Rebuild disposition
- V9 remains the authorized starting baseline per the user's latest instruction.
- No report was rebuilt or edited because its DOCX/ZIP bytes cannot be accessed. Creating a full report from screenshot fragments or memory summaries would fabricate absent content and is not a valid V9 rebuild.
- The user needs to re-upload the V9 ZIP or the two V9 DOCX files. The Rheva reference file is also needed for accurate style matching if it is not inside the ZIP.

## Planned QA once source files are available
1. Preserve V9 content and establish hashes before editing.
2. Remove or rewrite editorial/meta text in report body only where supported by source evidence; move unresolved factual verification items to a private checklist, not the deliverable.
3. Prevent table rows from splitting across pages; keep captions and table headers with their content; manage repeated headers and paragraph/table pagination.
4. Match Rheva typography, headings, color/bold hierarchy, margins, spacing, captions, tables, page numbering, and front matter.
5. Audit duplicate endorsement pages semantically; preserve distinct authentic sign-off roles and remove only true duplicates.
6. Re-render all DOCX pages, inspect every page, reconcile TOC/lists and page numbers, export PDFs from the exact final DOCX, and verify package integrity.

## Current state
V9_BASELINE_AUTHORIZED / SOURCE_BYTES_NOT_FOUND / REBUILD_NOT_EXECUTED