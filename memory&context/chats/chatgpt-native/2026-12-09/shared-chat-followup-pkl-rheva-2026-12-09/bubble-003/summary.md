# PKL RhevaSchool V20 — XML/OOXML and manual page audit

- Date: 2026-12-09
- Bubble: bubble-003
- Status: DIAGNOSIS_COMPLETE / REVISIONS_REQUIRED

## Scope
- Both V20 editable DOCX files and PDFs were inspected.
- All 46 PDF pages were reviewed one-by-one; high-risk pages were inspected at full resolution.
- OOXML parts and relationships were parsed; TOC, figure/table lists and page references were cross-checked.

## Structural result
- Both DOCX packages are structurally well formed; 23 XML/.rels parts parsed per file and zero broken internal relationships.
- No tracked changes, comment references, hidden/vanish runs or external hyperlink relationships were found in the main document package.
- Both PDFs open, extract as text, are A4 portrait, unencrypted, have no blank pages and have no PDF preflight warnings.
- Table rows have cantSplit and header rows are marked repeatHeader.

## Confirmed high-priority findings
1. Case A / printed pages 11–12: Table 4.1 caption has active w:pageBreakBefore, forcing the table onto the next page and leaving large unused space.
2. Case B / printed pages 13–14: Table 4.1 caption has the same active page-break property and causes the same defect.
3. Case B / printed page 6: Table 2.2 uses four equal-width columns, making the description column too narrow and awkwardly wrapped; font is 9 pt and no explicit table grid is present.
4. Case B / printed page 4: organization-chart raster graphic has labels too small to read comfortably at normal printed-page size.
5. Case B Tables 4.1 and 4.2 use visibly inconsistent styling: first is unruled/8.5 pt, second ruled.

## Other findings
- Short paragraph continuations occur at page starts in both reports.
- The suggestions section in each report creates a sparse final chapter page.
- Case A bibliography contains an EMIS entry without an identifiable [1] in-text citation.
- TOC, figure list and table list page references match the rendered page positions.
- School-year/PKL-date ranges and competency/placement alignment require evidence-based confirmation, not guessing.

## Deliverables
- Crosscheck report: DIAGNOSTIC_CROSSCHECK_V20.md (SHA-256 2ca4f455144cc1218566ad4519db771d6e5ee2f38fd045a9148ea649d2a76728).
- Page ledger CSV: PAGE_BY_PAGE_DIAGNOSTIC_V20.csv (SHA-256 7d1f4b392a2f2bfc79f6201ff06553bf94b691d38f82ad97712dc4a16d9c4531).

## Disposition
`V20_STRUCTURAL_PASS / VISUAL_QA_FAIL_WITH_ACTIONABLE_FINDINGS / NOT_FINAL`.
