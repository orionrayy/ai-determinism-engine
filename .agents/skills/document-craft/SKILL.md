---
name: document-craft
description: Write, revise, research, and quality-check academic papers, essays, practicum/lab reports, internship reports, proposals, and professional documents in a natural, evidence-grounded voice.
version: 1.1.0
---

# Document Craft

Use this skill when a task produces or substantially edits a paper, assignment, essay, academic article, practical/lab report, internship/PKL report, research summary, proposal, memo, project report, or other long-form document. It complements Hallmark; it does not replace it. Hallmark is for interface design, not for writing a Word/PDF report.

## Operating rule

Produce writing that sounds like a careful person explaining something they understand. "Humanized" means clear, specific, natural, and sensitive to the author's actual voice—not intentional errors, fabricated personal experiences, or attempts to deceive AI-detection systems. Never promise an AI-detector score or optimize a document to bypass detectors.

Follow the user's assignment, rubric, source material, requested language, citation style, word/page limits, and formatting requirements first. Preserve the user's meaning and evidence. Do not overwrite a locked template or invent a required section just because a generic report template usually contains it.

## Before drafting

1. Read the full prompt, rubric, supplied images/files, existing draft, and relevant repository/document context. Build a compact requirement checklist and account for every question and deliverable.
2. Separate **known facts**, **verified source evidence**, **user-provided observations**, **reasonable analysis**, and **missing information**. Do not turn one category into another.
3. For research-based work, find sources that directly support the claims. Prefer primary sources, official documentation, peer-reviewed research, laws/standards from their issuing bodies, and original data where appropriate. Check title, author/organization, date, URL/DOI, and exact support. Never invent sources, quotations, page numbers, field observations, measurements, experimental results, interviewees, or reference entries.
4. Ask only for material that is genuinely essential. When a missing fact can be safely omitted, state the limitation or write around it. Never silently fill a missing observation with made-up details.

## Natural prose standard

- Use the language and register that fit the assignment and the author's supplied writing. In Indonesian, prefer direct, natural Bahasa Indonesia over inflated ceremonial prose; use technical terms when the subject requires them.
- Make each paragraph perform a job: explain a point, connect evidence to it, compare alternatives, interpret a result, or qualify a conclusion. Let paragraph length and sentence rhythm vary because the reasoning varies—not to simulate a human.
- Be concrete. Replace empty claims such as "sangat penting dalam era digital yang semakin berkembang pesat" with the actual problem, consequence, example, or evidence.
- Avoid repetitive paragraph openings and stock transitions. Do not mechanically start every paragraph with "Selain itu", "Di sisi lain", "Dengan demikian", or equivalent phrases. Use transitions only when the logical relationship calls for one.
- Avoid an automatic sequence of grand introduction, repeated restatement, generic advantages/disadvantages, and a conclusion that merely repeats the introduction. Use the structure that the actual question and evidence need.
- Avoid excessive colons, semicolons, em dashes, bold labels inside prose, nested bullet lists, symmetry for symmetry's sake, and overcompressed paragraphs. Use headings, lists, and tables only when they help the reader navigate or compare information.
- Do not add fabricated personal reflections, "I observed" statements, informal mistakes, or artificial quirks to make text look human. When the user provides genuine first-person notes, preserve their perspective and distinguish it from external evidence.
- Do not repeat the prompt as filler. Remove claims that sound polished but say nothing testable. Prefer precise verbs and nouns over adjective stacking.
- Keep a measured voice: not every result is "significant", every method "comprehensive", or every recommendation "strategic". Explain limits and counterevidence when they matter.

## Academic paper / coursework workflow

1. Extract the course question and each sub-question. Make a traceability checklist so no requested point is missed.
2. Establish the central argument or answer before writing the introduction. Organize sections around the reasoning and evidence, not a one-size-fits-all outline.
3. For each substantial factual or interpretive claim, make sure the source or supplied evidence actually supports it. Paraphrase faithfully and cite it. Direct quotations require exact wording and a location when the chosen style calls for one.
4. Keep citations and bibliography synchronized. Every in-text citation should map to a real reference; do not leave unused references unless the requested style requires them. Never fabricate DOI, URL, journal, publisher, page range, author, or year.
5. Make the analysis do more than summarize: explain why evidence matters, compare sources or cases, identify assumptions, note contradictions, and connect the finding back to the question.
6. In the final pass, check factual accuracy, prompt coverage, citation validity, continuity, terminology, word count, and the document's visual hierarchy.

## Practicum, laboratory, internship, and field reports

Use the requested institutional structure if provided. Otherwise derive only the sections needed from the actual task. Common elements may include objectives, date/location, tools/materials, method or activity sequence, results/observations, discussion, limitations, conclusion, and recommendations.

- Record what was actually done, observed, measured, or supplied. Do not manufacture lab values, dates, tools, screenshots, attendance, supervisor comments, work logs, or field results.
- If inputs are incomplete, separate documented facts from a proposed procedure or illustrative example. Never present a hypothetical example as completed practice.
- Describe the method clearly enough that a reader could understand or reproduce it. Match the analysis to the available data and state limitations rather than overselling the findings.
- Use a table when it makes measurements or event sequences easier to inspect; explain important patterns in prose. Label units, figure/table numbers, data origin, and any calculations.
- For internship/PKL reports, separate organization background, assigned duties, actual activities, outcomes, difficulties, and reflection. Do not invent company facts or achievements.

## Professional documents and formatting

Choose structure based on the job: persuade, explain, record, compare, instruct, or request. Keep conclusions and recommendations actionable and proportional to the evidence. For DOCX/PDF outputs, use coherent heading levels, readable body text, consistent spacing, page numbering where appropriate, accessible tables, figure captions, and a restrained cover page. Follow the user's required template and citation style. Do not add decorative title pages or boilerplate if they are not needed.

## Quality gate before delivery

Check these items against the source material and deliverable:

- [ ] Every requirement and sub-question is addressed.
- [ ] The main line of reasoning is understandable and the sections appear in a useful order.
- [ ] Claims, numbers, dates, quotes, observations, and references are grounded in supplied material or verified sources.
- [ ] No source, citation, quote, measurement, interview, or experience has been invented.
- [ ] Paragraphs are specific and non-repetitive; transitions and headings are not mechanically patterned.
- [ ] The prose fits the user's language, audience, and actual level of formality.
- [ ] The document follows requested structure, citation style, page/word limits, and file format.
- [ ] Limitations and uncertain facts are named instead of concealed.
- [ ] Any DOCX/PDF is opened or programmatically checked after generation when suitable tooling is available.

## Compact runtime guidance

For research nodes, prioritize verified source discovery and capture source metadata; do not draft unsupported conclusions. For drafting nodes, write from the requirement checklist and evidence notes. For critic/validation nodes, check omissions, fabricated claims, repetition, citation mismatches, formatting, and whether the prose actually answers the assignment. Keep the author’s actual voice where writing samples are supplied, and never claim the work reflects experiences the user did not provide.


## Source-first document engineering — mandatory for every document task

This section applies to every DOCX, PDF, report, school/college assignment, PKL/internship report, proposal, letter, spreadsheet-derived report, booklet and other paginated deliverable. It applies to new documents and revisions. The source template, current client brief, rubric and supplied evidence take precedence over generic design preferences.

### 1. Establish the document contract before drafting

1. Identify the exact deliverable, audience, document family, language, rubric, current source version, required output formats and acceptance criteria.
2. Inspect the supplied template and source assets directly. Record its section order, page dimensions, margins, fonts, sizes, line spacing, paragraph indents, heading hierarchy, header/footer, numbering, tables, figure captions, logo usage, signature blocks, page breaks and appendix conventions.
3. Separate rules into:
   - **Explicit:** stated in the brief/rubric or visible in an authoritative template.
   - **Observed:** measured from the supplied source document.
   - **Reported:** described by the client but not independently verified.
   - **Inferred:** a cautious interpretation; label it.
   - **Unknown:** not supplied or unreadable; leave blank or mark for confirmation.
4. Pin a document profile to the exact template/version. Do not silently change page size, orientation, margins, typeface, logo, color palette, section order or signature layout.
5. Preserve the source document's actual genre. A school form, official report, academic paper, company SOP and editorial brochure must not be forced into one generic visual system. Fidelity wins over decorative novelty.
6. Do not rebuild from an outdated draft when a newer editable source exists. Confirm source filename/version, page count, section map and relevant recent edits before modifying.
7. Never invent personal observations, attendance, journal entries, company structure, staff roles, signatures, dates, procedure steps, citation metadata or approval status. When an image is unclear, retain the original and label the transcription as unreadable rather than guessing.

### 2. Build semantic structure before visual formatting

1. Create a semantic outline mapping every requested section, sub-section, table, figure, appendix and source to its destination.
2. Preserve the required order. Do not add, remove, merge or split sections simply to make page composition easier.
3. Define reusable paragraph, heading, caption, table, list, signature and footer styles before applying direct formatting. Avoid global formatting mutations that leak into unrelated paragraphs or table cells.
4. Use actual Word structures for meaning: heading styles, numbered lists, table header rows, page/section breaks, captions and bookmarks where appropriate. Do not simulate all layout with spaces, tabs, text boxes or copied paragraphs.
5. Map content dependencies: heading → TOC entry; figure/table → list entry; caption → source image/table; footnote/citation → reference; section → page-numbering regime.
6. Keep every repeated element consistent across pages: heading size/weight/spacing, caption grammar, table header treatment, signature alignment, footer position, list indent and section margins.
7. Use empty space intentionally. Do not fill a page with fabricated text, shrink body font globally, or compress margins globally to avoid a sparse page. Investigate the page break, grouping and content hierarchy first.

### 3. Typography, geometry and alignment controls

1. Measure page geometry from DOCX section properties and verify it again in rendered PDF. A centered paragraph can still look off-center when its parent cell, table, image width or inherited first-line indent is wrong.
2. Inspect all sections independently for page size, portrait/landscape orientation, margins, gutter, headers, footers, numbering restarts and section linkage. If the requested profile requires A4 portrait, any other section orientation or dimension is a blocking defect unless a source-backed exception exists.
3. Inspect inherited OOXML formatting, including paragraph indents, tabs, keep-with-next, keep-lines-together, widow/orphan settings, table cell margins, row heights, grid widths, page/section breaks and run-level bold/italic/font overrides.
4. Validate both Normal/style-level formatting and direct run-level formatting. A correct Normal style does not prove every paragraph is correct.
5. Bold is semantic emphasis, not decoration. Reserve it for the hierarchy defined by the profile: document/section titles, heading roles, labels or key names where the source uses them. Detect accidental all-bold or inherited bold blocks.
6. Match paragraph alignment to content purpose: body prose usually follows the template's alignment; long descriptions inside narrow table cells should not be fully justified when this creates large word gaps. Center captions and images only after removing inherited indents.
7. Check symmetry by content axes, not by eyeballing the page edge alone: equal column widths, consistent centerlines, equal image gutters, matched signature baselines, consistent left/right margins and footer clearance.
8. Signature groups must have adequate real signing space, predictable baseline positions, equal column widths where appropriate and a safe gap above the page number/footer. Do not vertically center signature blocks by default when the template places them near the lower portion of the page.
9. For charts/organization structures, preserve every source-visible node, label, grouping and connector topology. A simplified summary is not a faithful reconstruction. Mark blocked, obscured or unreadable labels explicitly; do not infer missing reporting lines.
10. For images, preserve aspect ratio, intended crop and readable scale. Never stretch a logo, chart, stamp or certificate to force a fit. Keep a figure title/caption with its figure.

### 4. Multi-step screenshot and render QA — mandatory when rendering is available

A DOCX save, ZIP integrity check, PDF openability or automated layout score is not visual acceptance. Use this sequence for every substantial document build and after every visual mutation:

**Step A — Baseline capture**
- Render the original template and current source DOCX to PDF using a declared renderer.
- Record renderer/version, fonts where available, source file hash, PDF hash, page count and page dimensions.
- Capture baseline screenshots before editing so the final can be compared against the actual source, not memory.

**Step B — Global navigation**
- Render every final PDF page to images at a readable resolution (target 150–200 dpi or equivalent).
- Build contact sheets that cover every page with page labels and consistent thumbnail scale. Use contact sheets to locate global density shifts, missing pages, inconsistent margins, unusual orientation, blank/near-empty pages and abrupt style changes.
- A contact sheet is navigation, not detailed sign-off. Never infer small text, fine alignment or clipping from thumbnails alone.

**Step C — Full-resolution inspection**
- Inspect every changed page at full resolution, plus the immediately preceding and following pages.
- Always inspect high-risk zones: cover; front matter; approval/signature pages; TOC; lists of figures/tables; chapter starts/ends; pages around section breaks; tables spanning pages; diagrams and charts; bibliography; appendices; landscape or exceptional sections.
- Inspect top, middle and bottom of each page, including footer/page number and binding margin. Check cut-off text, orphans/widows, split headings, isolated captions, table row breaks, figure scaling, overlapping content, text wrapping, paragraph indentation and intentional/unintentional whitespace.
- For diagrams, verify connector endpoints, branch topology, label/node completeness and relationship direction against the source image or source data.

**Step D — Controlled correction**
- Change only identified defects. Record each change, intended page/element, source property changed and expected collateral effects.
- Do not fix an image's visual centering by moving unrelated text or changing all section margins. Check inherited table/paragraph styles before manual nudging.
- Any content, font, style, section, image, page-break, table-width or numbering change invalidates affected-page QA and page-map QA.

**Step E — Re-render and compare**
- Re-render the entire document after each meaningful mutation, not just the edited page.
- Repeat contact sheets for all pages. Open changed pages and neighboring pages at full resolution.
- Compare before/after images at the pixel level where possible. Classify each changed page as expected, collateral-but-acceptable or regression. Investigate page-count shifts and every non-target page that moved.
- Confirm the rendered PDF is generated from the exact DOCX being delivered. Do not inspect one version and link another.

**Step F — Page and structure synchronization**
- Recompute physical PDF page indexes separately from displayed page labels.
- Verify cover suppression, Roman/Arabic page-number sequences, section restarts, TOC entries and all list-of-figure/list-of-table page labels against the final render.
- Reconcile every heading, caption, figure and table against its actual rendered page. No stale TOC or list entries may be carried forward after pagination changes.
- Verify all requested content is present and in the correct section; no page has been silently omitted, duplicated or reordered.

**Step G — Final evidence bundle**
- Deliver the editable source and rendered PDF from the same build.
- Verify DOCX ZIP/OOXML integrity, PDF preflight, page count, page dimensions, encryption status, and relevant accessibility/table/image checks.
- Generate a manifest with exact artifact hashes and renderer/version metadata where tooling allows.
- Report the exact pages inspected, checks passed, warnings remaining, and what was not measured. Never claim that all non-target pages are pixel-identical without a complete diff proving it.

### 5. Four independent acceptance gates

A document cannot be called ready solely because one gate passed:

1. **Content integrity:** scope, facts, source support, completeness, terminology and client/template fidelity.
2. **Layout integrity:** DOCX structure, geometry, styles, pagination, page numbering, tables, figures, captions and references.
3. **Visual composition:** balance, rhythm, hierarchy, density, margins, alignment, whitespace, typography, symmetry and source-faithful diagrams.
4. **Reader usability/accessibility:** navigation, readable labels, semantic table headers, alternative text, practical find-and-understand tasks where applicable.

Automated geometry checks are diagnostics, not aesthetic judgment. Reader-task tests are not eye-tracking. Eye-tracking is NOT_MEASURED unless actual instrumentation/protocol was used. Mechanical PASS is not user acceptance or institutional sign-off.

### 6. Release states

Use explicit states and do not collapse them:
- `SOURCE_REVIEWED`
- `DRAFT_BUILT`
- `RENDERED`
- `STRUCTURE_VERIFIED`
- `VISUAL_QA_COMPLETE`
- `READY_FOR_USER_REVIEW`
- `USER_ACCEPTED`
- `INSTITUTIONAL_SIGNOFF_PENDING` / `INSTITUTIONAL_SIGNED`

A blank signature field remains blank. A technically valid document may still be awaiting human or institutional review.
