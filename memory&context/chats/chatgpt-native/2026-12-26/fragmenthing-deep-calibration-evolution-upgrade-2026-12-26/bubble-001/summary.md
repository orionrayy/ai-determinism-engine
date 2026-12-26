# Fragmenthing v25.169 — sanitized bubble summary

- Date: 2026-12-26
- Source: chatgpt-native
- Conversation: `fragmenthing-deep-calibration-evolution-upgrade-2026-12-26`
- Bubble: `bubble-001`
- Status: VERIFIED for source-level tests and release-package integrity; NOT VERIFIED for Android hardware or broad real-world generalization.

## Intent

Deepen Fragmenthing after v25.168 with adaptive calibration, continual memory retention, and task-memory evolution before replacing the canonical Dropbox Python source and release ZIP.

## Implementation

- Added family-local prequential temporal kernel calibration (`hierarchical_temporal_kernel_v1`) with confidence-neighbourhood weighting, recency decay, sparse-evidence shrinkage, approximate effective-N, event ordering, and separate raw/adjusted scores and metrics.
- Bound adjusted confidence to the raw source confidence; this layer only reduces or preserves confidence.
- Advanced lifelong state to `LIFELONG-CROSSMODAL/1.4`; added class-balanced bounded replay, latest-example retention, cumulative caller-supplied per-class support counters, and explicit replay-derived lower-bound migration for older states.
- Replaced FIFO task eviction with recency/engagement/observed-transfer-utility heuristic, pending/pinned protection, and transactional task admission. Separate `meta_memory` remains FIFO.
- No new third-party runtime dependency; Python standard-library core preserved.

## Verified evidence

- Source SHA-256: `bc7b7e2cb01cc24d58af19388bad431d746780a942b2101d2994b7a970a77b52`.
- ZIP SHA-256: `aff8d5122ffdbad98613c39a49945104b602cd25e4f1ce148894474498d699db`; 10 members, ZIP CRC and internal SHA manifest PASS.
- Core: 30/30 + 72/72; Python `-S` same.
- MetaKernel: 19/19; `python -S` same.
- Lifelong: 40/40.
- Lifelong memory stress: 12/12 seeds; minority class and latest feedback retained; replay size bounded.
- ECCA general controller: 34/34.
- Selective/epistemic: PASS; research self-test 19/19; embedded resources 11/11 with 0 deviations; legacy JSON parity v25.168 exact.
- Synthetic drift diagnostic: after 120 stable predictions at 90% simulated accuracy followed by 120 drift predictions at 0%, adjusted confidence fell from 0.90 to 0.26599.
- Synthetic open-world: 600/600 after one novel-class feedback in one numeric geometry; task-local heads expanded immediately in 50/50 runs.

## Limitations and open gates

- The larger `--ecca-general-benchmark` timed out; it is NOT a pass.
- No physical Android/Termux/Infinix Hot 10s run was performed. Phone latency, RSS, thermal behavior, and battery remain unknown.
- Calibration and Wilson/effective-N summaries are heuristic approximations, not formal calibration or coverage guarantees.
- Drift, open-world and memory stress are synthetic diagnostics, not evidence of broad real-world OOD, semantic multimodal understanding, or AGI.
- Caller-supplied class support counts do not authenticate label provenance. Old migrated states only carry replay-derived lower-bound counts.
- Task eviction score is heuristic; `meta_memory` remains FIFO.

## Dropbox

Replacement not yet executed. Exact intended targets: `/fragmenthing.py` and `/fragmenthing_v25161_serah_terima...upgraded_by_vorenyx.zip`. Proposed new ZIP destination: `/fragmenthing_v25169_serah_terima...upgraded_by_vorenyx.zip`. Historical archives and `/fragmenthing_satu.py` are to remain untouched. Deletion requires an explicit confirmation and is recoverable through Dropbox Deleted files.
