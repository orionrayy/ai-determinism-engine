# Fragmenthing v25.173 — semantic bridge and causal hypothesis workbench

- Date: 2026-12-26
- Bubble: bubble-004
- Status: **PARTIAL / VERIFIED COMPONENTS**
- Release: Fragmenthing v25.173

## Implemented
- SEM-BRIDGE-1: bounded cross-modal behavioral correspondence discovery, disjoint train/validation cases, explicit semantic alias grounding, provenance-aware evidence fusion and duplicate-source suppression.
- HYP-CAUSAL-1: preregistered randomized paired-intervention hypothesis lifecycle, immutable design/hypothesis hashes, exact pair-ID reveal, one-shot outcome reveal, paired sign-flip inference and audit state.
- Lazy SHA-256-verified compressed extension loading; core path leaves semantic, HYP, ECCA, meta and cognition extensions unloaded.
- Runtime remains one Python file; optional extension source is only a build/audit reference.

## Verified evidence
- 47/47 full unit tests passed from extracted release ZIP.
- Legacy core: 30/30 + 72/72, stdout remains byte-identical to v25.171 baseline.
- SEM/causal self-test: 12/12.
- HYP-1 self-test: 8/8; 2,048/2,048 synthetic known-grammar cases correct; 512/512 held-out three-channel parity cases abstained with zero false answers.
- Legacy specialist suites: ECCA 31/31, general cognition 34/34, lifelong 40/40, deep reliability 4/4, meta-ledger stress 9/9, lifelong meta-memory stress 8/8, research 19/19; selective and affect checks pass.
- Core cold Linux `python -S --uji` RSS: 51,716 KiB (<60 MiB threshold), not representative of site-enabled Python, specialist workloads or Android.
- ZIP CRC and all 51 internal SHA-256 manifest entries pass; bundled runtime matches standalone source.

## Limits
The semantic bridge is built over typed descriptors supplied by modality adapters, not raw image/audio/video encoders. Behavioral co-variation is not semantic identity. Alias grounding remains explicit. Causal randomization receipt is an operator-supplied provenance pointer, not independently verified. Synthetic benchmarks do not establish external multimodal generalization, AGI, consciousness or superiority over foundation models. No physical Android/Termux test was performed.

## Artifact digests
- Source SHA-256: `4a289d492f5964d64d21d8bd7bd128cbb702bf58c3ccc25cd33a896a2f4c0eda`
- ZIP SHA-256: `6d749c1536caea90ce8e4920119c276e57f9a6924d9bac5be31f50c9a5f8d679`
- ZIP: 51 members, 2,329,066 bytes.

## Dropbox status
- Source uploaded and metadata read-back verified at `/fragmenthing_v25173.py`.
- ZIP upload did not complete: the connected Library staging route returned `library_storage_limit_exceeded`; no unsupported file path or fabricated download URL was passed to Dropbox.
- Existing v25.170 canonical files remain unchanged.
