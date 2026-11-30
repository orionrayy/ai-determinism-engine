# bubble-015 — Orchestration continuation: worker lease hardening

- Date: 2026-11-30
- Status: verified summary and private record
- P0 candidate: [PR #217](https://github.com/orionrayy/ai-determinism-engine/pull/217), draft
- P1 reference-runtime hardening: [PR #219](https://github.com/orionrayy/ai-determinism-engine/pull/219), draft

## Progress

P0 remains unactivated. PR #217 has exact-head CI evidence, but the owner-managed Actions encryption secret and hosted restore/persist canary are still missing. Main therefore remains on the existing plaintext state-write path; do not send sensitive/private goal payloads through it.

P1 worker visibility lease hardening is implemented in PR #219. The TaskQueue protocol and SQLite/PostgreSQL adapters expose lease renewal; ACK/NACK reject expired claims; LongLivedWorker renews while work is running and discards the result when lease ownership becomes uncertain.

## Validation

- Orchestrator Tests #46378730560: SUCCESS — 504 orchestrator tests, 90 auxiliary tests, 9/9 evaluation cases.
- The log explicitly records the new active-lease renewal, long-running worker vs competing worker, and renewal-failure regression tests as passing.
- Readiness Audit #46378730736: SUCCESS — 10/10 readiness/adapter-contract tests.
- Tested code head: `76fec6d6f7cda7698335e1b4a345d42db0e5c0cb`.
- PR tip `2bf330aa08cb324333ce6f0ea99785b8d5a9d26b` adds only the remediation documentation checkpoint.

## Scope boundary

This proves reference queue/worker behavior under the CI environment. It does not wire the production scheduler to the queue, prove live PostgreSQL behavior, or establish distributed-worker/remote-broker guarantees. No Cloudflare, DNS, secret, paid service, production deployment, or external effect was changed.
