# PKL report rebuild V19 — release and QA checkpoint

- Date: 2026-12-09
- Conversation: shared-chat-followup-pkl-rheva-2026-12-09
- Bubble: bubble-001
- Status: DELIVERABLE_READY_FOR_USER_REVIEW

## Source and version decision
- User uploaded `Paket_Laporan_PKL_RhevaSchool_V18_2026-12-08.zip` (source archive SHA-256 `7bc965893891e1674361d9c3230397af583eef8062b8ded745f3a68eb8ef3c56`).
- V19 was built from the editable DOCX files in that V18 archive.
- V9 was not used: the uploaded file was V18, and V9 source binaries were unavailable. Output is V19 from V18, not a V9 reconstruction.

## Output
- Two editable DOCX files, two rendered PDFs, QA README and SHA-256 manifest.
- Case A PDF: 24 A4 portrait pages.
- Case B PDF: 27 A4 portrait pages.
- Final archive: `Paket_Laporan_PKL_RhevaSchool_V19_2026-12-09.zip`.
- Archive SHA-256: `f182b1b360a36dd786ccb2b9403964327c769b1d987c977cff9c18a2535c25d9`.

## Changes
- Removed/rephrased targeted drafting or process-framing language in the report narratives without inventing missing facts.
- Updated figure captions/flow diagrams and applied table pagination protection (rows kept intact; repeated header rows for multi-page tables).
- Repaired a missing visible item number 3 in Case B's BAB I objectives.
- Updated Case B's static TOC, figure list and table list after page flow changed.
- Preserved three distinct approval sheets in each report: school, industry and sidang, each occurring once. They have different sign-off purposes and are not duplicate sheets.
- Preserved student-specific programme/competency differences.

## QA evidence
- Source ZIP extraction integrity passed; all five source manifest hashes matched.
- DOCX OOXML ZIP integrity passed for both final DOCX files; no tracked changes or comment references found in main document XML.
- PDF preflight: both PDFs openable, extractable, A4 portrait, unencrypted; 24 + 27 pages; no blank pages; fonts embedded.
- All 51 rendered pages were visually reviewed in contact sheets; high-risk pages were also inspected individually at full resolution, including the post-fix Case B objectives page.
- Targeted editorial/placeholder scan found no matches for the known drafting strings checked.
- Normal style in both DOCX files: Times New Roman 12 pt, 1.5 line spacing, 36 pt first-line indent, 5 pt after-spacing; A4 margins top/bottom 3 cm, left 4 cm, right 3 cm.
- Metadata author/last-modified-by values are blank.
- Accessibility audit was not run; no accessibility score is claimed.

## Style-reference caveat
The uploaded V18 ZIP did not include the original Rheva reference DOCX/PDF. Layout was aligned to the documented Rheva/V9 style profile (A4, Times New Roman, hierarchy, spacing and margins), but no direct file-to-file or pixel comparison against the original Rheva master was possible in this build.

## Remaining institutional/evidence gates
- Case A academic year `2026–2027` versus PKL period `12 May–12 August 2026` requires confirmation.
- Case B academic year `2025–2026` versus PKL period `13 April–12 October 2026` requires confirmation.
- Current authorized school/company signatory names and signatures remain unfilled where source data was absent.
- Authentic daily journals, attendance, activity photos, assessments/certificates and institutional records remain required as applicable.
- Conflicting incorporation-date/company-history claims remain omitted rather than fabricated.
- V19 is an editable review draft, not an institutionally signed or accepted final.

## Disposition
`V19_DELIVERED / READY_FOR_USER_REVIEW / INSTITUTIONAL_EVIDENCE_OPEN`.