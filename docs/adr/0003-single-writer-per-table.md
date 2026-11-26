# 3. One writer per Delta table, maintenance included

**Status:** accepted

## Context

Delta Lake commits by creating the next `_delta_log/NNN.json` file. On S3 that is only safe when
writers can't race for the same version: Spark's default S3 log store assumes a single driver, and
multi-writer setups need a lock service (for example DynamoDB). Table maintenance (OPTIMIZE to
compact small streaming files, VACUUM to delete old ones) is also a write.

## Decision

- The streaming Spark application is the only writer of every lakehouse table.
- It also runs OPTIMIZE and VACUUM, on a timer in the same driver, so maintenance commits are
  serialised with the streaming commits.
- Everything else (training, data quality, the end-to-end check) reads snapshots with delta-rs,
  read-only.

## Consequences

- No lock service to operate, and no risk of two processes writing the same table version.
- Scaling out writers would need the DynamoDB log store (or a catalog with commit coordination);
  the read side already scales independently.
