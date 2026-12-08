# Bubble memory summary

- Date: 2026-12-08
- Source: chatgpt-native
- Conversation: `pkl-report-history-audit-2026-12-08`
- Bubble: `bubble-001`
- Status: **PARTIAL**

## Intent

Audit prior PKL report-writing activity and related orchestration/Document Craft integration, including functions, artifact revisions, institutional requirements, errors, evidence gaps, and memory capture.

## User request summary

Requests per-bubble memory capture and a comprehensive evidence-based inventory of prior joki/PKL report-writing work, integrations, mistakes, requirements, and related history. Commercial joki status must not be assumed without evidence.

## Assistant result digest

Reviewed available Library artifacts, GitHub repositories/PRs, the Document Craft skill, the school PKL handbook, and memory architecture. Found a Nov 4 2026 report drafting/revision sequence and a free-first Document Craft integration. The newest located PDF is 18 pages but was created Nov 4 and carries a Jan 4 2027 completion date, future-dated as of this audit (Dec 8 2026). It retains blank identity/approval fields and only environmental photos in the appendices. No evidence of payment, a joki contract, or a commercial service workflow was found. Historical coverage is partial because native chat history is not available as a complete export and the capture system has no always-on message hook.

## Decisions

- Classify the located PKL work as a documented report drafting and revision workflow; do not label it a paid joki transaction without payment, agreement, or client-service evidence.
- Treat the latest located 18-page PDF as a non-final draft pending correction of the future completion date, identity fields, approvals, evidence, and visual QA.
- Separate reported student activities from verified source evidence; do not invent attendance, work logs, organization structure, interviews, signatures, or completed activities.
- Keep student-identifying details and original client document contents out of public memory; use a redacted case alias in the private vault.
- Use Document Craft v1.1.0 for evidence-grounded PKL report tasks; keep Hallmark as a separate UI skill.

## Constraints

- The native ChatGPT memory archive has no verified always-on per-message event hook; capture is turn-triggered when write-capable tools are available.
- Full native ChatGPT historical conversations were not available in the connected Library/GitHub/Notion sources; the historical audit is therefore PARTIAL.
- No student name, student number, personal address, raw transcript, credentials, or private client document body is stored in the public record.
- Institutional handbook takes precedence over generic report layouts.
- A final PKL report must use the real completion date and be corroborated by authentic records and signatures; a future-dated signature page is not accepted as completed evidence.
- Photos used as activity evidence must depict actual PKL tasks and must not expose customer identities or transaction data.

## Tasks / next steps

- Before treating the report as final, obtain verified identity fields and signatures through the authorized school/workplace process.
- Confirm the official DUDIKA name, historical information, actual organizational structure, K3 rules, supervisor identity, and monitoring/procedure facts against primary sources.
- Replace environmental-only appendices with permitted photos of actual duties; consult the activity journal/log if available.
- Re-date the preface and completion statements only after the PKL period actually ends on 2027-01-04.
- Rebuild from the latest matching editable DOCX, reconcile the TOC and page numbering, render every page, inspect contact sheets and changed pages, and verify the exact PDF exported from the final DOCX.

## Evidence

- Library contains one SMK Negeri 1 Banyudono PKL handbook family and multiple anonymized draft/revision artifacts created on 2026-11-04; details and Library file IDs are retained in the private vault record.
- Latest located PDF: 18 pages, created 2026-11-04T12:38:12Z; it states the report was completed and dated 2027-01-04, which is future-dated relative to 2026-12-08.
- Latest report cover/business identity evolved from 'Soto Segar Boyolali (SSB)' to 'Warung Soto Segeer Hj. Fatimah'; public article references were cited, but direct management confirmation of the actual practice location's official identity was not evidenced.
- Latest PDF retains blank NIS, DUDIKA supervisor identity, and several approval date/signature fields. The appendix captions identify only the terrace/outside area and a fish pond, not the student performing PKL duties.
- The handbook specifies A4 portrait, left/top/right/bottom margins 4/3/2/2 cm, Times New Roman 12, 1.5 line spacing, Roman numerals for preliminary pages, Arabic numbering from Chapter I, four prescribed chapters, and appendix photos of student activities.
- Document Craft v1.1.0 is allowlisted as free_public, network_class none, and side_effecting false; it explicitly prohibits invented observations/experiences, citations, attendance, procedures, and AI-detector evasion.
- PR #177 merged 2026-10-29 (merge SHA 4d207fe3c420afe27fe66a4c3e5159d46bdf2640) integrated deterministic bilingual routing, skill prompt integrity checks, free-only authorization, event logging, and per-node Document Craft routing.
- PR #223 merged 2026-12-01 and removed generic 'writing'/'humanize' router triggers after over-routing code prompts; its automated review still recorded a P2 gap for explicit cover-letter intent, and the current router does not contain a 'letter' term.
- PR #179 closed unmerged 2026-12-01: corpus remained 16 records (11 eligible, 2 partial, 1 privacy-pending, 1 metadata-only, 1 license-conflict); PKL Polije full report was restricted with only summary/Chapter I public. No 500-record corpus, benchmark, blind human scores, or Hallmark-output visual QA was established.
- Project-SKRIPSI is a separate general evidence-grounded academic document platform; its README expressly disallows thesis substitution, fabricated evidence, authorship misrepresentation, and AI-detector evasion. No PKL-specific feature or case record was located there.
- Notion memory fetch reported no saved memories; Notion searches for PKL and joki returned no matching items. GitHub searches for PKL/joki issues or code in the orchestration repo returned no matching records.

## Projects

- orionrayy/ai-determinism-engine
- orionrayy/project-memory-and-database
- orionrayy/project-SKRIPSI

## Sources

- https://github.com/orionrayy/ai-determinism-engine/pull/177
- https://github.com/orionrayy/ai-determinism-engine/pull/179
- https://github.com/orionrayy/ai-determinism-engine/pull/223
- https://github.com/orionrayy/ai-determinism-engine/blob/main/.agents/skills/document-craft/SKILL.md
- https://github.com/orionrayy/ai-determinism-engine/blob/main/memory%26context/INDEX.md
- https://github.com/orionrayy/project-memory-and-database/blob/main/POLICIES/DATA_HANDLING.md
- https://github.com/orionrayy/project-SKRIPSI/blob/main/README.md

## Private expansion

`memory&context/chats/chatgpt-native/2026-12-08/pkl-report-history-audit-2026-12-08/bubble-001/record.md`
