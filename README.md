# Predictive Maintenance: real-time streaming and MLOps platform

A fleet of 20 milling machines streams telemetry. The platform validates every event against a
data contract, keeps a Delta Lake lakehouse, scores failure risk on every production cycle and
raises an alert *before* a machine fails, with the reason in numbers. It then grades its own alerts
against what actually happened, and retrains itself when a better model exists.

**Stack:** Kafka 4.4 (KRaft) · Spark 4.2 Structured Streaming · Delta Lake 4.4 on S3 (SeaweedFS) ·
MLflow 3.18 (registry, champion/challenger) · LightGBM · Airflow 3.4 · PostgreSQL 17 · FastAPI ·
Grafana 13 · Docker Compose · GitHub Actions

![Grafana fleet dashboard](docs/images/grafana-fleet.png)

## Architecture

```mermaid
flowchart LR
  subgraph sources[Sources]
    sim["Fleet simulator<br/>20 machines, AI4I 2020 physics<br/>+ duplicates, late, malformed"]
  end
  subgraph ingest[Ingest]
    kafka[("Kafka<br/>machine.telemetry<br/>6 partitions")]
  end
  subgraph lake["Lakehouse: Delta Lake on S3 (SeaweedFS)"]
    bronze[bronze/telemetry<br/>raw, replayable]
    silver[silver/telemetry<br/>contract-valid, deduplicated]
    quarantine[silver/quarantine<br/>rejected + reasons]
    minute[gold/machine_minute<br/>1-min aggregates, MERGE]
    preds[gold/predictions<br/>every scored cycle]
  end
  subgraph ml[MLOps]
    mlflow[("MLflow registry<br/>champion / challenger")]
    airflow["Airflow 3<br/>retrain hourly · data quality every 15 min"]
  end
  subgraph serve[Serve]
    pg[("PostgreSQL<br/>machine_state · alerts · failures")]
    api[FastAPI + SSE alert stream]
    grafana[Grafana live dashboard]
    alerts[("Kafka<br/>maintenance.alerts")]
  end
  sim --> kafka --> bronze --> silver --> minute
  bronze --> quarantine
  silver -->|"foreachBatch scoring<br/>(features, champion model, alert policy)"| preds
  preds --> pg
  minute --> pg
  silver -.->|labels + features| airflow
  airflow -->|promote if better| mlflow
  mlflow -.->|hot reload every 30 s| preds
  preds --> alerts
  pg --> api & grafana
```

Everything runs with one `make up`. Spark is the only writer of the lake and runs its own compaction
and vacuum ([ADR 3](docs/adr/0003-single-writer-per-table.md)).

## What it does

1. **Simulates a realistic fleet.** The [AI4I 2020](https://archive.ics.uci.edu/dataset/601) dataset is
   a table of independent products. The simulator turns its documented physics into machines with a
   history: tool wear accumulates, torque and temperatures drift, and degradation episodes (cooling
   fault, bearing wear, spindle slip) lead to heat-dissipation, overstrain and power failures over tens
   of cycles. It reproduces the dataset's statistics (air 300 ± 2 K, ΔT 10 ± 1 K, speed–torque
   r ≈ −0.9) and injects 1 % duplicates, 1 % late events and 0.3 % malformed payloads
   ([ADR 1](docs/adr/0001-simulate-the-fleet-from-ai4i-physics.md)).
2. **Enforces a data contract.** One pydantic model defines `machine.telemetry` v1. The JSON Schema in
   [`contracts/`](contracts/telemetry.v1.schema.json) and Spark's validation rules both come from it, and
   CI fails if they drift. Invalid records go to `silver/quarantine` with every rule they broke
   (`malformed_json`, `air_temperature_k_out_of_range`, `bad_machine_type`…); nothing is silently dropped.
3. **Medallion lakehouse.** Bronze keeps raw Kafka records. Silver parses, validates and removes
   duplicates within a 2-minute watermark. Gold holds per-minute aggregates (MERGEd as late data
   arrives) and every prediction ([ADR 2](docs/adr/0002-medallion-lakehouse-with-quarantine.md)).
4. **Scores every cycle and explains every alert.** Physics features (power, strain, distance to each
   failure rule) and 10-cycle trends feed a LightGBM model. The same feature code runs in training
   and in the stream, and a test proves batch and streaming values are identical. An alert needs two
   consecutive high-risk cycles, then cools down. It carries the closest failure rule *with numbers*,
   e.g. `overstrain 10,440 of 11,000 min·Nm (180 min wear × 58.0 Nm)`.
5. **Grades itself.** Every alert is graded against what happened next:
   - *confirmed* when a failure follows, with the warning lead time;
   - *false alarm* when nothing happens within 40 cycles;
   - *preempted* when planned maintenance comes first, because whether the part would have failed is unknowable.

   A failure without an earlier alert is recorded as *missed*. Precision, recall and warning time are
   live in Grafana and at `GET /summary`.
6. **Retrains and promotes safely.** At start-up, a baseline trained on the original AI4I table is the
   champion. Every hour, Airflow labels recent Silver data in SQL ("does this tool run fail within
   10 cycles?"), trains a challenger and compares both models on the same most recent time slice. The
   challenger is promoted only if its PR-AUC is better by 0.01. The stream hot-swaps the new champion
   within 30 s ([ADR 4](docs/adr/0004-champion-challenger-promotion.md)).
7. **Exactly-once effects.** Micro-batches are retried at least once. Delta writes use
   `txnAppId`/`txnVersion`, and Postgres records a batch ledger in the same transaction, so nothing is
   ever counted twice ([ADR 5](docs/adr/0005-exactly-once-into-serving.md)).
8. **Data quality as a job.** Every 15 minutes, Airflow checks freshness, fleet completeness,
   duplicates, value ranges, quarantine rate, scoring latency and coverage. Results feed Grafana, and a
   failing `error` check fails the task.

## Results from a run

Measured on a laptop over about 1.5 hours of streaming: 20 machines, one production cycle per
second, about 100,000 events.

| What | Result |
| --- | --- |
| Throughput | ~22 events/s through every stage (Bronze, Silver, scoring), keeping up with the fleet: 101k Bronze rows, 99k Silver rows |
| Data quality | 0 duplicate event ids in Silver after watermark deduplication; 278 malformed or impossible events quarantined, each with its reasons |
| Latency | 20 s median, 28 s p95 from the end of a production cycle to its risk score (three Delta hops on S3) |
| Baseline (AI4I table) | PR-AUC 0.89 on the AI4I holdout, yet **0 %** of fleet failures caught in advance: it only knows "is this cycle failing?" |
| Fleet-trained champions | promoted automatically v2 → v5; **67–76 % recall** on predictable failures per champion, with **98 % precision** (207 confirmed alerts, 4 false alarms; 112 alerts preempted by planned maintenance) |
| Warning time | median 8 cycles before the failure |
| By failure mode (v4) | tool wear 94 %, overstrain 91 %, power 48 %, heat dissipation 32 %, random 5 % (unpredictable by design) |

Two retrains after the run, v6 and v7, did not beat v5, so they stayed challengers: promotion is
a measured decision, not a schedule.

The machine running the stack was rebooted mid-run. The next `data_quality` run failed on Silver
freshness (15,354 s) and on fleet completeness, so the outage was detected by the platform itself.

| MLflow registry: every version, champion and challenger | Airflow: hourly retraining |
| --- | --- |
| ![MLflow registry](docs/images/mlflow-registry.png) | ![Airflow retraining DAG](docs/images/airflow-retrain.png) |

## Run it

Requirements: Docker with Compose v2 and about 8 GB of free memory.

```bash
make up          # build and start everything (first build takes ~10 min)
make e2e         # waits until every layer has proven itself, then prints the measurements
make down        # stop (keeps data)    ·    make clean   # stop and delete all data
```

| Service | URL |
| --- | --- |
| Grafana (live dashboard, no login) | http://localhost:3000 |
| API (OpenAPI docs, `/alerts/stream` SSE) | http://localhost:8000/docs |
| MLflow (runs, registry, aliases) | http://localhost:5000 |
| Airflow (DAGs `retrain_failure_model`, `data_quality`) | http://localhost:8080 |
| Spark UI | http://localhost:4040 |
| Kafka UI (`docker compose --profile tools up -d kafka-ui`) | http://localhost:8081 |

Retraining runs hourly. To see a promotion sooner, trigger `retrain_failure_model` in Airflow after
about 10 minutes of data.

## Repository

```
src/predmaint/   physics (AI4I rules) · contract · simulator · features · labels (SQL) · scoring
                 train (MLflow) · quality · api · cli
spark/stream.py  the streaming job (bronze, silver, quarantine, gold, scoring)
airflow/dags/    retrain_failure_model · data_quality
sql/             serving schema, alert_performance view, NOTIFY trigger
grafana/         provisioned datasource and dashboard
docker/          app, Spark (Delta + Kafka + S3A baked in), MLflow and Airflow images
tests/           unit tests + Spark tests on a real SparkSession
docs/adr/        architecture decisions
scripts/         end-to-end check
```

## Tests and CI

- **Unit tests** (`make test`): physics rules, contract, simulator statistics, batch/stream feature
  parity, SQL labels, alert grading and training.
- **Spark tests** (`make test-spark`): the Silver/Gold transformations on a local SparkSession.
- **GitHub Actions**: lint, both test suites and the image builds on every push; the whole platform
  end to end every week and on demand.
- **Supply chain**: actions are pinned to commit SHAs and base images to digests, and Python
  dependencies resolve only releases at least two weeks old (`exclude-newer` in `pyproject.toml`).

## History

Version 1 (2023, Master's coursework) replayed the AI4I CSV through Kafka into MongoDB Atlas and
explored it with Spark in notebooks. It is preserved in this repository's git history. This
version rebuilds it as an end-to-end platform.

Data: AI4I 2020 Predictive Maintenance Dataset, S. Matzka, UCI Machine Learning Repository,
CC BY 4.0. Code: MIT.
