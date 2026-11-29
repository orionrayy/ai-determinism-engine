# Document Production Standard v1.0

**Status:** reusable operating standard, draft for review  
**Control plane:** `orionrayy/ai-determinism-engine`  
**Skill:** `.agents/skills/document-craft/SKILL.md`  
**Academic/document engine:** `orionrayy/project-SKRIPSI`

## Purpose

This standard governs creation, editing, formatting, conversion and audit of all paginated documents. It turns the source-first and screenshot review lessons into a repeatable process. It is not a universal visual template: the exact client/institution/template profile determines style.

## Precedence

1. Explicit user brief and rubric.
2. Exact client/institution template, current editable source and supplied evidence.
3. Versioned institution/document-family profile confirmed by the user/client or clearly evidenced by the template.
4. Project-SKRIPSI generic engineering defaults.
5. General design knowledge.

Lower levels may not override a higher level. If sources conflict, report the conflict; do not silently reconcile it.

## Evidence classes

- **Verified:** directly inspected source, rendered artifact, measured geometry or validated primary evidence.
- **Reported:** client/user states it, not independently validated.
- **Inferred:** cautious interpretation derived from evidence; label it.
- **Unknown:** unreadable, missing or unresolved; preserve as blank/unknown.
- **Deprecated:** prior version superseded by an identified later artifact.

Do not turn reported or inferred detail into a verified fact. Never invent signatures, names, ranks, dates, attendance, journal entries, work events, procedures, approvals or citations.

## Document profile

Before building, pin:
- source file/ref and version/hash;
- document family and required section order;
- page size, orientation per section, margins, gutter;
- typeface, body size, line spacing, paragraph first-line/hanging indents;
- title/heading levels and exact bold/italic roles;
- paragraph spacing, list positions, table geometry and header rows;
- image/crop/scale/alt-text policy;
- header/footer, Roman/Arabic numbering, restarts and section linkage;
- caption/TOC/list-of-figures/list-of-tables rules;
- permitted logo/color/decoration, based only on supplied or verified identity sources.

A requested A4 portrait profile is a document-wide invariant unless an explicit, justified and approved exception is recorded. Do not let an inserted landscape section silently change later pagination or footer numbering.

## Structure and fidelity

Build a semantic outline first. Preserve every required heading, section, table, image, organization-chart node and relationship. Do not replace a supplied detailed org chart with a three-box summary. Do not redraw relationships based on guessed hierarchy. Preserve connector topology; annotate unreadable labels instead of inventing names/roles. Keep each caption with its figure. Tables must have intentional widths, stable number columns, repeating header rows where split, sensible row breaks and paragraph alignment suited to cell width. Long text in narrow cells should not be fully justified when that creates large gaps.

Signature blocks must match actual roles and column count, maintain equal column widths where the source calls for symmetry, include real signing space and remain clearly above the footer/page number. Do not vertically center signatures when the source layout places them low on the page.

## OOXML + rendered layout integrity

Inspect the actual DOCX package and section structure, not only visible paragraph alignment. At minimum audit:
- `sectPr`: page width/height, orientation, margins, section type;
- headers/footers and `w:pgNumType`, linked/unlinked footer state;
- page breaks, keep-with-next, keep-lines-together, widow/orphan behavior;
- paragraph styles and direct run formatting (font family, size, bold, italic);
- inherited indentation/tabs in paragraphs, image paragraphs and table cells;
- tables: grid widths, cell widths/margins, header row semantics, row split rules;
- image aspect ratio, anchoring, crop, alt text and caption association;
- heading hierarchy, list numbering, fields and hyperlinks.

A paragraph marked center is not proof of visual centering: inherited first-line indents, cell widths, table offsets or image paragraph layout can move its content.

## Screenshot QA protocol

The following multi-step method is required whenever rendering and image inspection tools are available:

1. **Baseline:** render the original template and current editable source. Capture renderer/version, file hashes, page count and page dimensions.
2. **All-page overview:** render every page to image; create contact sheets with page labels and consistent scale. Inspect all pages for density rhythm, section changes, blank/sparse pages, mixed page size/orientation, repeated elements and unexpected content movement.
3. **Full-resolution inspection:** open every changed page and at least its previous/next page. Also inspect all high-risk pages: cover, approvals, signatures, front matter, TOC/lists, chapter starts/ends, table/figure splits, bibliography, appendices and section transitions.
4. **Defect log:** record page, element, defect type, evidence, severity, proposed local correction and risk of collateral pagination change.
5. **Controlled edit:** change only the relevant paragraph/section/table/image/style. Never apply broad formatting to a whole document to fix one page unless the profile requires it.
6. **Full re-render:** after any content, style, image, break, table, field or section change, render the complete document again. Previous screenshots and page maps are stale.
7. **Before/after diff:** compare affected page images and, where feasible, all pages pixelwise. Classify page changes as expected, collateral-but-acceptable or regression. Investigate unplanned reflow.
8. **Synchronization:** rebuild/verify TOC and figure/table lists against the final rendered PDF. Separate physical PDF page index from displayed page number; test cover suppression, Roman front matter, Arabic body sequence and section restarts.
9. **Final exact-build check:** confirm the PDF came from the exact DOCX being delivered. Validate DOCX ZIP/OOXML, PDF preflight, page count/size, encryption and image/table accessibility. Record hashes and renderer version.

Contact sheets are for navigation, not final proof. A thumbnail cannot certify small text, clipping, optical centering, line breaks or readability. Any meaningful edit invalidates the previous visual review.

## Four independent acceptance gates

| Gate | Required evidence |
|---|---|
| Content integrity | requirement coverage, source tracing, fact/unknown separation, citation parity |
| Layout integrity | OOXML section/style checks, page geometry, pagination, fields, tables and figures |
| Visual composition | full-resolution screenshot review, symmetry/alignment, spacing, hierarchy, density, image scale and page rhythm |
| Reader usability/accessibility | find-and-understand tasks if needed, semantic table headers, alt text, readable typography |

A mechanical PASS is not aesthetic acceptance, comprehension, user approval or institutional signature. Eye-tracking stays NOT_MEASURED unless an instrument/protocol was actually used.

## Release states

`SOURCE_REVIEWED → DRAFT_BUILT → RENDERED → STRUCTURE_VERIFIED → VISUAL_QA_COMPLETE → READY_FOR_USER_REVIEW → USER_ACCEPTED`

Institutional signature is a separate status: `INSTITUTIONAL_SIGNOFF_PENDING` or `INSTITUTIONAL_SIGNED`. Keep unresolved warnings and evidence scope explicit.

## Case-derived defects that must become regression tests

Use sanitized/synthetic fixtures for:
- stray front-matter pages and orphaned author/signature blocks;
- misaligned/asymmetric approval columns and insufficient footer clearance;
- mixed portrait/landscape sections where portrait is required;
- page number reset after section breaks;
- stale TOC/list-of-figures/list-of-tables after page reflow;
- all-bold drift, inconsistent heading sizes and excessive title spacing;
- centered image paragraphs with inherited first-line indentation;
- org-chart simplification, missing nodes or incorrect connectors;
- narrow table columns that wrap identifiers/numbers;
- justified text inside narrow cells producing excessive word spacing;
- tables with no repeated header or split critical rows;
- figure title/caption separated from image;
- image distortion and inconsistent appendix scaling;
- journal transcription mismatch against source page/image;
- accidental sparse pages, clipping, overlap, widows and orphans.

Never include client names, student numbers, institution-specific identifiers, private manuscript paragraphs, document binaries or private hashes in public regression fixtures.
