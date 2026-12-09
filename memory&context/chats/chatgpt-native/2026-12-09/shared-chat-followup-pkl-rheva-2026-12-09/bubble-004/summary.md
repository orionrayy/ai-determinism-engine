# PKL RhevaSchool V21 — layout remediation and release

- Date: 2026-12-09
- Conversation: shared-chat-followup-pkl-rheva-2026-12-09
- Bubble: bubble-004
- Status: DELIVERABLE_READY_FOR_USER_REVIEW / INSTITUTIONAL_EVIDENCE_OPEN

## Source lineage
- V21 continues the uploaded V18 → V19 → V20 chain.
- It is not a reconstruction from V9 binaries; V9 source files were unavailable.

## V21 corrections
- Removed direct `w:pageBreakBefore` from both Table 4.1 captions.
- Widaningsih: grouped subsection 4.3.6, its paragraph, caption and full Table 4.1 on printed page 12; page 11 now ends after 4.3.5. Fixed the printer-error paragraph split and updated the table-list page reference to 12.
- Tyaz: rebuilt Table 2.2 with an adequately wide description column; all 23 data rows match V20 exactly, with only header `No.` simplified to `No`.
- Tyaz: reconstructed the organization chart at high resolution using the existing source names/hierarchy and added descriptive alt text.
- Tyaz: structured Table 2.1 with grid/column widths and standardized BAB IV Tables 4.1–4.2.
- Tyaz: corrected spreadsheet/printer paragraph breaks at sentence boundaries and synchronized the static table-list pages.

## Deliverables
- Widaningsih DOCX/PDF: 22 pages.
- Tyaz DOCX/PDF: 24 pages.
- Release ZIP: `Paket_Laporan_PKL_RhevaSchool_V21_2026-12-09.zip`.
- ZIP SHA-256: `f47a4bfd81d1889bfde45a94b120fb7abc330c14d10bc306e70fd0bfbdf5d4d9`.

## Page-by-page review evidence
- All 46 PDF pages are accounted for in `PAGE_BY_PAGE_DIAGNOSTIC_V21.csv`.
- Raster comparison against V20: 14 changed pages were re-opened and manually inspected individually; 32 pages are pixel-identical to previously inspected V20 pages.
- Widaningsih changed physical pages: 10, 16, 17, 18, 19.
- Tyaz changed physical pages: 7, 11, 12, 13, 15, 16, 17, 20, 21.

## Technical validation
- Both DOCX packages passed ZIP integrity; 23 XML/relationship parts each parsed; zero malformed XML and zero broken internal relationships.
- No tracked revisions, comment references, hidden text runs, or external hyperlink relationships.
- Both Table 4.1 captions have no active direct page-break-before property.
- Every table row is marked not to split and each table's first row is marked repeat-header.
- Tyaz Table 2.2 matches V20's source data cell-by-cell except its header label punctuation.
- Targeted scan found no matches for the known drafting/editorial phrases checked.
- PDFs: A4 portrait, searchable/extractable, unencrypted, zero blank pages; preflight warnings: none; fonts embedded.
- ZIP round-trip and all 8 SHA-256 manifest entries passed; ZIP PDFs are byte-identical to their loose copies.

## Caveats and remaining gates
- DOCX specifies Times New Roman; LibreOffice embeds Liberation Serif as the PDF font substitution.
- Original Rheva master DOCX/PDF was not included; direct pixel-perfect comparison is unavailable.
- Academic-year/PKL date mismatches, Widaningsih competency/placement alignment, authorized signatories/signatures and authentic PKL evidence still require school/company confirmation.
- Unverified company history remains omitted rather than invented.
- Outputs are editable review drafts, not institutionally signed/accepted reports.

Disposition: `V21_DELIVERED / READY_FOR_USER_REVIEW / INSTITUTIONAL_EVIDENCE_OPEN`.