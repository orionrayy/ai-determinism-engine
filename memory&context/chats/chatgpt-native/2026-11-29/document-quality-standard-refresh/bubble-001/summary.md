# bubble-001 — Document Production Quality Standard

- Date: 2026-11-29
- Status: VERIFIED by GitHub read-back after write
- Source: ChatGPT native conversation
- Private expansion: [project-memory-and-database PR #11](https://github.com/orionrayy/project-memory-and-database/pull/11)

## Intent
Create a persistent source-first standard for document writing, structure, formatting and visual QA across future tasks and sessions.

## Decisions
- User/client template and latest source outrank generic formatting defaults.
- Separate Verified, Reported, Inferred, Unknown and Deprecated.
- Inspect OOXML section geometry, inherited indents, run-level typography, tables, images, page fields and numbering.
- Require the full screenshot sequence: baseline render, all-page contact sheets, full-resolution modified pages plus neighbors, before/after diff, full rerender and TOC/page-map synchronization.
- Keep content, layout, visual composition and reader usability as separate acceptance gates.
- Keep case documents and personal data in the private workspace; public memory contains only generalized learning.

## Repository handoffs
- [ai-determinism-engine PR #206](https://github.com/orionrayy/ai-determinism-engine/pull/206)
- [project-SKRIPSI PR #6](https://github.com/orionrayy/project-SKRIPSI/pull/6)
- [private memory PR #11](https://github.com/orionrayy/project-memory-and-database/pull/11)

All three PRs are open and unmerged. CI/review state must be checked before describing the standards as merged/released.

## Persistence boundary
The GitHub files and private archive provide durable repository context after their writes are read back and reviewed/merged. Native ChatGPT Memory and product Settings are separate and are not directly writable by this tool. Native chat history has no verified always-on per-bubble webhook in this setup.
