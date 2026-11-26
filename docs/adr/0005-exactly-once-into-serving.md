# 5. Exactly-once effects from at-least-once micro-batches

**Status:** accepted

## Context

`foreachBatch` gives at-least-once delivery: after a crash, Spark replays the last micro-batch.
A naive sink would duplicate risk scores, alerts and failures, and corrupt the metrics built on them.

## Decision

- **Delta writes** in `foreachBatch` use `txnAppId` + `txnVersion = batch_id`: Delta ignores a
  batch it has already committed.
- **Postgres writes** for a micro-batch happen in one transaction that first inserts
  `(query, batch_id)` into `stream_batches`. A replayed batch finds its row and is skipped.
- **Alerts** are published to Kafka only after that transaction commits.
- **Machine state** upserts only move forward (`WHERE machine_state.cycle <= EXCLUDED.cycle`), so a
  late event can't overwrite a newer state.

## Consequences

- Dashboards and the API never double count, even across restarts.
- In-memory scoring state (trend windows, open alerts) is rebuilt after a restart: trends need 10
  cycles to warm up, and alerts open at the moment of a crash are not graded. Documented, accepted.
