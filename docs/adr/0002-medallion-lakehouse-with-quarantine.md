# 2. Medallion lakehouse on S3 with a quarantine table

**Status:** accepted

## Context

Sensor streams contain duplicates, late events and malformed payloads. The 2023 version wrote raw
consumer output straight into MongoDB, so bad records reached analytics and nothing could be replayed.

## Decision

Delta Lake tables on S3-compatible storage (SeaweedFS), written by Spark Structured Streaming:

| Table | Content |
| --- | --- |
| `bronze/telemetry` | every Kafka record as received, with topic, partition, offset; append-only |
| `silver/telemetry` | parsed and validated against the data contract, deduplicated by `event_id` within a 2-minute watermark |
| `silver/quarantine` | each rejected record with the list of rules it broke (`malformed_json`, `air_temperature_k_out_of_range`, ...) |
| `gold/machine_minute` | 1-minute aggregates per machine, MERGEd so late data updates its window |
| `gold/predictions` | every scored cycle with its risk and model version |

Validation rules come from the same constants as the pydantic contract (`predmaint.contract`), and a
test fails if the Spark schema misses a contract field.

## Consequences

- Bronze can be replayed into Silver after a rule change: nothing is lost.
- Bad data is visible and countable (a data quality check alerts above 1 %), never silently dropped.
- SeaweedFS replaces MinIO, whose community images are no longer published.
