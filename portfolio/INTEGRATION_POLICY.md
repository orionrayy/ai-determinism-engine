# Portfolio Integration and Data Boundary

## Scope

The portfolio index includes all eight repositories visible through the active GitHub connection on 2026-12-06. The index is exhaustive for that connection snapshot, not a claim about every repository that may exist elsewhere in the GitHub account.

## Copying policy

The orchestration repository is public. Therefore, the integration uses Git submodules as the lossless, non-duplicating way to include every external repository while preserving source history and repository ACLs.

- Public repositories may be cloned by users who can access the public origins.
- Private repositories remain private; their submodule pointers do not grant read access to their contents.
- The private memory vault is never vendored or copied as public files.
- The submodule commit SHA pins the source snapshot; it does not copy or transfer its blobs into the public root repository.
- Any future conversion to a true monorepo requires a deliberate visibility and data-classification review. Never make the public root private or publish private source as an implicit side effect.

## Included repositories

See `repositories.json` for all repository names, visibility, source role, default-branch SHA and local mount path.

## Operational guardrails

1. Treat each origin repository as authoritative for its own source.
2. Keep secrets out of all Git trees, submodule metadata, issues, pull requests and logs.
3. Never include raw chat transcripts, sensitive personal information, private client documents or private vault contents in this public repository.
4. Update submodule pins only after checking the origin main SHA, tests, PR state and license/security boundaries.
5. Revalidate every private submodule using an appropriately authorized account. A public GitHub Actions runner may not have permission to fetch private submodules.
6. Keep repository-specific CI in the source repository; the root's CI may verify submodule pointer integrity and catalog consistency only.

## Initial snapshot

- Public root + 7 submodules.
- 4 public origins and 4 private origins total, counting the root.
- 1,224 files / 315 directories / 30,317,487 bytes across the eight pinned trees at snapshot time.
- 313 branches and 277 pull requests across the portfolio snapshot.
