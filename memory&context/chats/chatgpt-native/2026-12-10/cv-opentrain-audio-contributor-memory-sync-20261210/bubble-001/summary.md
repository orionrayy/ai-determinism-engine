# Bubble memory summary

- Date: 2026-12-10
- Source: chatgpt-native
- Conversation: `cv-opentrain-audio-contributor-memory-sync-20261210`
- Bubble: `bubble-001`
- Status: **VERIFIED**

## Intent

Tailor the CV to the OpenTrain AI Bilingual Audio Contributor role while preserving the original CV, and investigate the GitHub memory-sync complaint.

## User request summary

User reported the prior English CV lost the original profile photo and removed source sections. User confirmed a two-month paid Project Aether engagement through Outlier: AI data annotation and checking English-Indonesian voice recordings so outputs were accurate and high quality. User says weekly payment records exist; they were not uploaded here.

## Assistant result digest

Rebuilt a one-page English CV from the original PDF, restored the embedded portrait, retained the source contact block, summary, education, both original experience entries and all listed hard/soft skills, then added Project Aether as the first experience. DOCX and PDF were rendered and visually checked. GitHub audit found capture tooling and prior bubble records, but the latest-context, index and canonical memory checkpoints were stale/inconsistent. Current bubble capture and checkpoint repair are being committed and read back.

## Decisions

- Original CV remains the source of truth; preserve portrait and every original section/skill.
- List Project Aether via Outlier first, with the user-reported two-month paid duration and English-Indonesian audio review / AI annotation tasks.
- Do not claim voice-over recording or an English proficiency level not established by the source.
- Use sanitized public summaries and private expanded records; verify each write by remote read-back.

## Constraints

- Project Aether dates and weekly payment records are user-reported; payment records were not uploaded or independently verified.
- Do not publish the CV photo, address, phone, email or payment evidence in the public orchestration repo.
- The deployed memory system has no verified always-on native ChatGPT event hook; capture is turn-triggered when write tools are available.

## Tasks / next steps

- Commit and read back the public JSON/Markdown bubble and update the public index/checkpoint.
- Commit and read back the sanitized private expanded record and private index.
- Run memory validation and exact-head CI; merge only after verifying the results.

## Evidence

- Original CV PDF page 1 visually contains the portrait, contact block, summary, education, director role, visual-division role and two-column hard/soft skills.
- Corrected DOCX render is one A4 page and visually shows the restored portrait and all source sections plus Project Aether.
- Verified ai-determinism-engine main HEAD 49b1ae217cf61d5eafbdebd6928c3499c63db9a9; compare against L0 ae6e03cfea4bd3092df15ba44b868617359ccd1d reports the latter is 45 commits behind.
- memory&context/tools/capture_bubble.py is present and implements deterministic JSON/Markdown pairs, hashes, atomic idempotent writes and conflicting-overwrite refusal.
- latest-context was dated 2026-12-09 but pointed to a 45-commit-old SHA; INDEX was dated 2026-12-08; canonical memory and architecture were dated 2026-12-02.

## Projects

- OpenTrain AI Bilingual Audio Contributor CV
- Project Aether via Outlier
- orionrayy/ai-determinism-engine memory&context

## Sources

- https://github.com/orionrayy/ai-determinism-engine/blob/main/memory%26context/tools/capture_bubble.py
- https://github.com/orionrayy/ai-determinism-engine/blob/main/memory%26context/latest-context.json
- https://github.com/orionrayy/ai-determinism-engine/commit/49b1ae217cf61d5eafbdebd6928c3499c63db9a9

## Private expansion

`orionrayy/project-memory-and-database:memory&context/chats/chatgpt-native/2026-12-10/cv-opentrain-audio-contributor-memory-sync-20261210/bubble-001/record.md`
