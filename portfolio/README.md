# Portfolio Repository Federation

This directory integrates every repository visible in the connected GitHub portfolio without collapsing their source-of-truth boundaries.

## Integration model

- The control-plane root remains `orionrayy/ai-determinism-engine`.
- Seven external repositories are attached as Git submodules under `portfolio/public/` and `portfolio/private/`.
- Every submodule is pinned to the exact default-branch commit recorded in `repositories.json`.
- Each source repository retains its own Git history, issues, pull requests, access controls, and release lifecycle.
- Private submodules remain private. Cloning them requires the caller to have access to the private repository.
- The empty game repository was initialized with a README placeholder so it can be represented by a real submodule commit; it still has no application source.

## Checkout

```bash
git clone --recurse-submodules https://github.com/orionrayy/ai-determinism-engine.git
```

For private submodules, authenticate with GitHub using an account that has access to all four private repositories. Public users can clone only the root and public submodules they can access.

## Repository registry

See [repositories.json](repositories.json) for the full 8-repository catalog, visibility, exact pinned commit SHAs, tree sizes, branch counts, PR statistics, roles, and integration paths.

## Synchronization

Submodules are immutable commit references, not automatic mirrors. To update one, fetch and review the source repository first, then update the gitlink on a dedicated integration branch and validate the resulting root commit. Do not update all submodules blindly.

## Security

The root repository is public. Do not copy private vault records, raw conversations, secrets, client documents, private keys, credentials, session data, or unnecessary personal information into it. Private source is included by reference only, preserving the upstream access boundary.

## Audit snapshot

Generated 2026-12-06. Exact counts are a dated snapshot and must be refreshed by the audit workflow before being presented as live statistics.
