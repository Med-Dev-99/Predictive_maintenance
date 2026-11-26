"""Spark Structured Streaming job: Kafka -> Bronze -> Silver -> Gold, plus live failure-risk scoring.

    bronze/telemetry      raw Kafka records, append-only, replayable
    silver/telemetry      parsed, validated against the data contract, deduplicated (watermark)
    silver/quarantine     every rejected record with the reasons it failed
    gold/machine_minute   1-minute aggregates per machine (MERGE, late data updates its window)
    gold/predictions      every scored cycle with risk and model version

Scoring runs in foreachBatch on the Silver stream (predmaint.scoring), hot-reloads the champion
from the MLflow registry, publishes alerts to Kafka and keeps the Postgres serving tables current.
Writes to Delta and Postgres are idempotent per micro-batch (txnAppId/txnVersion and a batch
ledger), so a retried batch never duplicates data. This process is the only writer of every table
and also runs their maintenance (OPTIMIZE/VACUUM): see docs/adr/0003-single-writer.md.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timezone

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.streaming import StreamingQueryListener

from predmaint.contract import RANGES, SCHEMA_VERSION, STATUSES, TOPIC_ALERTS, TOPIC_TELEMETRY

log = logging.getLogger("predmaint.stream")

TELEMETRY_SCHEMA = T.StructType(
    [
        T.StructField("schema_version", T.IntegerType()),
        T.StructField("event_id", T.StringType()),
        T.StructField("machine_id", T.StringType()),
        T.StructField("machine_type", T.StringType()),
        T.StructField("event_time", T.TimestampType()),
        T.StructField("cycle", T.LongType()),
        T.StructField("air_temperature_k", T.DoubleType()),
        T.StructField("process_temperature_k", T.DoubleType()),
        T.StructField("rotational_speed_rpm", T.DoubleType()),
        T.StructField("torque_nm", T.DoubleType()),
        T.StructField("tool_wear_min", T.DoubleType()),
        T.StructField("status", T.StringType()),
        T.StructField("failure_mode", T.StringType()),
    ]
)
_PARSE_SCHEMA = T.StructType([*TELEMETRY_SCHEMA.fields, T.StructField("_corrupt_record", T.StringType())])
FIELDS = [f.name for f in TELEMETRY_SCHEMA.fields]


# ---------------------------------------------------------------- transformations (unit-tested)


def parse(bronze: DataFrame) -> DataFrame:
    """Bronze rows -> one struct `t` per record plus the list of contract violations."""
    parsed = bronze.withColumn(
        "t", F.from_json("payload", _PARSE_SCHEMA, {"mode": "PERMISSIVE", "columnNameOfCorruptRecord": "_corrupt_record"})
    )
    t = lambda c: F.col(f"t.{c}")  # noqa: E731
    checks = [
        (t("schema_version") != SCHEMA_VERSION, "unsupported_schema_version"),
        (t("event_id").isNull() | (F.length(t("event_id")) < 8), "missing_event_id"),
        (t("machine_id").isNull() | ~t("machine_id").rlike(r"^M-\d{2,4}$"), "bad_machine_id"),
        (t("machine_type").isNull() | ~t("machine_type").isin("L", "M", "H"), "bad_machine_type"),
        (t("event_time").isNull(), "missing_event_time"),
        (t("cycle").isNull() | (t("cycle") < 0), "bad_cycle"),
        *[(t(c).isNull() | ~t(c).between(lo, hi), f"{c}_out_of_range") for c, (lo, hi) in RANGES.items()],
        (t("status").isNull() | ~t("status").isin(*STATUSES), "bad_status"),
        ((t("status") == "failure") != t("failure_mode").isNotNull(), "failure_mode_mismatch"),
    ]
    reasons = F.array_compact(F.array(*[F.when(cond, F.lit(name)) for cond, name in checks]))
    malformed = F.col("t").isNull() | t("_corrupt_record").isNotNull()
    return parsed.withColumn("reasons", F.when(malformed, F.array(F.lit("malformed_json"))).otherwise(reasons))


def valid_rows(parsed: DataFrame) -> DataFrame:
    return (
        parsed.filter(F.size("reasons") == 0)
        .select(*[F.col(f"t.{c}").alias(c) for c in FIELDS], "kafka_timestamp", "ingested_at")
        .withColumn("event_date", F.to_date("event_time"))
    )


def rejected_rows(parsed: DataFrame) -> DataFrame:
    return parsed.filter(F.size("reasons") > 0).select(
        "payload",
        "reasons",
        "kafka_key",
        "partition",
        "offset",
        "kafka_timestamp",
        "ingested_at",
        F.to_date("ingested_at").alias("event_date"),
    )


def minute_aggregates(silver: DataFrame) -> DataFrame:
    """1-minute physics aggregates per machine (running cycles only for the sensor averages)."""
    running = F.col("status") == "running"
    power = F.col("torque_nm") * F.col("rotational_speed_rpm") * 2 * math.pi / 60
    diff = F.col("process_temperature_k") - F.col("air_temperature_k")
    return (
        silver.groupBy(F.window("event_time", "1 minute").alias("w"), "machine_id", "machine_type")
        .agg(
            F.count("*").alias("readings"),
            F.sum(F.when(F.col("status") == "failure", 1).otherwise(0)).alias("failures"),
            F.sum(F.when(F.col("status") == "maintenance", 1).otherwise(0)).alias("maintenance_cycles"),
            F.avg(F.when(running, diff)).alias("avg_temp_diff_k"),
            F.avg(F.when(running, power)).alias("avg_power_w"),
            F.avg(F.when(running, F.col("torque_nm"))).alias("avg_torque_nm"),
            F.avg(F.when(running, F.col("rotational_speed_rpm"))).alias("avg_speed_rpm"),
            F.max("tool_wear_min").alias("max_tool_wear_min"),
        )
        .select(F.col("w.start").alias("window_start"), "*")
        .drop("w")
    )


# ---------------------------------------------------------------- runtime


def build_spark() -> SparkSession:
    s3 = os.environ.get("S3_ENDPOINT", "http://seaweedfs:8333")
    return (
        SparkSession.builder.appName("predmaint-streaming")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.endpoint", s3)
        .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
        .config("spark.hadoop.fs.s3a.access.key", os.environ.get("S3_ACCESS_KEY", "lakehouse"))
        .config("spark.hadoop.fs.s3a.secret.key", os.environ.get("S3_SECRET_KEY", "lakehouse-secret"))
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .config("spark.hadoop.fs.s3a.change.detection.version.required", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config(
            "spark.sql.streaming.stateStore.providerClass",
            "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
        )
        .config("spark.databricks.delta.retentionDurationCheck.enabled", "false")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )


class Lake:
    def __init__(self) -> None:
        root = os.environ.get("LAKE_ROOT", "s3://lakehouse").replace("s3://", "s3a://")
        self.bronze = f"{root}/bronze/telemetry"
        self.silver = f"{root}/silver/telemetry"
        self.quarantine = f"{root}/silver/quarantine"
        self.minute = f"{root}/gold/machine_minute"
        self.predictions = f"{root}/gold/predictions"
        self.checkpoints = f"{root}/_checkpoints"

    def checkpoint(self, name: str) -> str:
        return f"{self.checkpoints}/{name}"

    def tables(self) -> list[str]:
        return [self.bronze, self.silver, self.quarantine, self.minute, self.predictions]


class Champion:
    """The MLflow 'champion' model, reloaded when the alias moves to a new version."""

    def __init__(self, scorer) -> None:
        self.scorer = scorer
        self.version: str | None = None
        self._checked = 0.0

    def refresh(self) -> None:
        if time.monotonic() - self._checked < 30:
            return
        self._checked = time.monotonic()
        import mlflow.pyfunc
        from mlflow import MlflowClient

        name = os.environ.get("MODEL_NAME", "predmaint-failure-risk")
        try:
            mv = MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")).get_model_version_by_alias(
                name, "champion"
            )
        except Exception as error:  # registry not ready or no model yet: keep scoring with what we have
            log.warning("no champion model yet: %s", error)
            return
        if str(mv.version) == self.version:
            return
        model = mlflow.pyfunc.load_model(f"models:/{name}/{mv.version}")
        threshold = model.unwrap_python_model().threshold
        self.scorer.swap_model(model, str(mv.version), threshold)
        log.info("champion is now version %s (alert threshold %.3f)", mv.version, threshold)
        self.version = str(mv.version)


class Serving:
    """Postgres writes for one micro-batch, in one transaction, skipped if the batch was already applied."""

    def __init__(self, dsn: str) -> None:
        import psycopg

        self.psycopg = psycopg
        self.dsn = dsn

    def apply(self, query: str, batch_id: int, writes) -> bool:
        with self.psycopg.connect(self.dsn) as con, con.transaction():
            done = con.execute(
                "INSERT INTO stream_batches (query, batch_id) VALUES (%s, %s) ON CONFLICT DO NOTHING RETURNING 1",
                (query, batch_id),
            ).fetchone()
            if not done:
                return False  # replayed batch: already applied
            writes(con)
        return True


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso")) if not df.empty else []


def make_scoring_sink(spark: SparkSession, lake: Lake, serving: Serving):
    from confluent_kafka import Producer

    from predmaint import physics
    from predmaint.scoring import AlertPolicy, Scorer

    scorer = Scorer(None, "none", AlertPolicy(threshold=0.5))
    champion = Champion(scorer)
    producer = Producer({"bootstrap.servers": os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"), "acks": "all"})
    columns = [
        "event_id",
        "machine_id",
        "machine_type",
        "event_time",
        "cycle",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "status",
        "failure_mode",
    ]

    def sink(batch: DataFrame, batch_id: int) -> None:
        champion.refresh()
        rows = batch.select(*columns).toPandas()
        if rows.empty:
            return
        now = datetime.now(timezone.utc)
        result = scorer.score(rows, now=now)
        predictions = result.predictions
        predictions["event_time"] = pd.to_datetime(predictions["event_time"], utc=True)
        predictions["latency_ms"] = ((now - predictions["event_time"]).dt.total_seconds() * 1000).round().astype("int64")

        delta = predictions.assign(event_date=predictions["event_time"].dt.date.astype(str))
        (
            spark.createDataFrame(delta.astype({"risk": "float64"}))
            .withColumn("event_date", F.to_date("event_date"))
            .write.format("delta")
            .mode("append")
            .partitionBy("event_date")
            .option("txnAppId", "scoring")
            .option("txnVersion", batch_id)
            .save(lake.predictions)
        )

        latest = (
            rows.sort_values("cycle")
            .groupby("machine_id")
            .tail(1)
            .merge(predictions[["event_id", "risk", "power_w", "model_version", "scored_at", "latency_ms"]], on="event_id")
        )

        def explain(r) -> tuple[str | None, str | None]:
            if r.status != "running":
                return None, None
            mode, reason = physics.explain(
                physics.Conditions(
                    r.machine_type,
                    r.air_temperature_k,
                    r.process_temperature_k,
                    r.rotational_speed_rpm,
                    r.torque_nm,
                    r.tool_wear_min,
                )
            )
            return mode, reason

        def writes(con) -> None:
            cur = con.cursor()
            cur.executemany(
                """INSERT INTO machine_state (machine_id, machine_type, event_time, cycle, status, air_temperature_k,
                       process_temperature_k, rotational_speed_rpm, torque_nm, tool_wear_min, power_w, risk,
                       predicted_mode, reason, model_version, scored_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (machine_id) DO UPDATE SET machine_type = EXCLUDED.machine_type,
                       event_time = EXCLUDED.event_time, cycle = EXCLUDED.cycle, status = EXCLUDED.status,
                       air_temperature_k = EXCLUDED.air_temperature_k, process_temperature_k = EXCLUDED.process_temperature_k,
                       rotational_speed_rpm = EXCLUDED.rotational_speed_rpm, torque_nm = EXCLUDED.torque_nm,
                       tool_wear_min = EXCLUDED.tool_wear_min, power_w = EXCLUDED.power_w, risk = EXCLUDED.risk,
                       predicted_mode = EXCLUDED.predicted_mode, reason = EXCLUDED.reason,
                       model_version = EXCLUDED.model_version, scored_at = EXCLUDED.scored_at
                   WHERE machine_state.cycle <= EXCLUDED.cycle""",
                [
                    (
                        r.machine_id,
                        r.machine_type,
                        r.event_time,
                        int(r.cycle),
                        r.status,
                        r.air_temperature_k,
                        r.process_temperature_k,
                        r.rotational_speed_rpm,
                        r.torque_nm,
                        r.tool_wear_min,
                        None if pd.isna(r.power_w) else r.power_w,
                        None if pd.isna(r.risk) else r.risk,
                        *explain(r),
                        r.model_version,
                        r.scored_at,
                    )
                    for r in latest.itertuples(index=False)
                ],
            )
            columns = "machine_id, event_time, cycle, status, late, risk, model_version, scored_at, latency_ms"
            with cur.copy(f"COPY risk_scores ({columns}) FROM STDIN") as copy:
                for r in predictions.itertuples(index=False):
                    copy.write_row(
                        (
                            r.machine_id,
                            r.event_time,
                            int(r.cycle),
                            r.status,
                            bool(r.late),
                            None if pd.isna(r.risk) else r.risk,
                            r.model_version,
                            r.scored_at,
                            int(r.latency_ms),
                        )
                    )
            cur.executemany(
                """INSERT INTO alerts (alert_id, machine_id, machine_type, cycle, event_time, raised_at, risk,
                       predicted_mode, reason, model_version, status)
                   VALUES (%(alert_id)s, %(machine_id)s, %(machine_type)s, %(cycle)s, %(event_time)s, %(raised_at)s,
                       %(risk)s, %(predicted_mode)s, %(reason)s, %(model_version)s, %(status)s)""",
                result.alerts,
            )
            cur.executemany(
                "UPDATE alerts SET status = %(status)s, failure_cycle = %(failure_cycle)s, lead_cycles = %(lead_cycles)s, "
                "closed_at = now() WHERE alert_id = %(alert_id)s",
                [{"failure_cycle": None, "lead_cycles": None, **u} for u in result.alert_updates],
            )
            cur.executemany(
                """INSERT INTO failures (machine_id, cycle, event_time, failure_mode, alert_id, lead_cycles, caught)
                   VALUES (%(machine_id)s, %(cycle)s, %(event_time)s, %(failure_mode)s, %(alert_id)s,
                           %(lead_cycles)s, %(caught)s)""",
                result.failures,
            )

        if serving.apply("scoring", batch_id, writes):
            for alert in result.alerts:
                producer.produce(TOPIC_ALERTS, key=alert["machine_id"].encode(), value=json.dumps(alert, default=str).encode())
            producer.flush(10)
        if batch_id % 300 == 0:  # keep the serving table small; the lake keeps everything
            with serving.psycopg.connect(serving.dsn) as con:
                con.execute("DELETE FROM risk_scores WHERE scored_at < now() - interval '6 hours'")

    return sink


def make_minute_sink(spark: SparkSession, lake: Lake, serving: Serving):
    from delta.tables import DeltaTable

    def sink(batch: DataFrame, batch_id: int) -> None:
        if batch.isEmpty():
            return
        if not DeltaTable.isDeltaTable(spark, lake.minute):
            batch.limit(0).write.format("delta").save(lake.minute)
        (
            DeltaTable.forPath(spark, lake.minute)
            .alias("t")
            .merge(batch.alias("s"), "t.machine_id = s.machine_id AND t.window_start = s.window_start")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
        rows = batch.toPandas()

        def writes(con) -> None:
            con.cursor().executemany(
                """INSERT INTO machine_minute (window_start, machine_id, machine_type, readings, failures, maintenance_cycles,
                       avg_temp_diff_k, avg_power_w, avg_torque_nm, avg_speed_rpm, max_tool_wear_min)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (machine_id, window_start) DO UPDATE SET readings = EXCLUDED.readings,
                       failures = EXCLUDED.failures, maintenance_cycles = EXCLUDED.maintenance_cycles,
                       avg_temp_diff_k = EXCLUDED.avg_temp_diff_k, avg_power_w = EXCLUDED.avg_power_w,
                       avg_torque_nm = EXCLUDED.avg_torque_nm, avg_speed_rpm = EXCLUDED.avg_speed_rpm,
                       max_tool_wear_min = EXCLUDED.max_tool_wear_min""",
                [
                    tuple(None if pd.isna(v) else v for v in r)
                    for r in rows[
                        [
                            "window_start",
                            "machine_id",
                            "machine_type",
                            "readings",
                            "failures",
                            "maintenance_cycles",
                            "avg_temp_diff_k",
                            "avg_power_w",
                            "avg_torque_nm",
                            "avg_speed_rpm",
                            "max_tool_wear_min",
                        ]
                    ].itertuples(index=False, name=None)
                ],
            )

        serving.apply("machine_minute", batch_id, writes)

    return sink


class ProgressToPostgres(StreamingQueryListener):
    """Every micro-batch's throughput and duration, for the pipeline-health dashboard."""

    def __init__(self, serving: Serving) -> None:
        self.serving = serving

    def onQueryStarted(self, event) -> None:
        log.info("query started: %s", event.name)

    def onQueryProgress(self, event) -> None:
        p = event.progress
        try:
            with self.serving.psycopg.connect(self.serving.dsn) as con:
                con.execute(
                    "INSERT INTO pipeline_metrics (query, batch_id, input_rows, input_rows_per_second, "
                    "processed_rows_per_second, duration_ms) VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        p.name,
                        p.batchId,
                        p.numInputRows,
                        p.inputRowsPerSecond,
                        p.processedRowsPerSecond,
                        p.durationMs.get("triggerExecution"),
                    ),
                )
        except Exception as error:  # metrics must never stop the pipeline
            log.warning("could not record progress: %s", error)

    def onQueryIdle(self, event) -> None:
        pass

    def onQueryTerminated(self, event) -> None:
        log.error("query terminated: %s %s", event.id, event.exception)


def maintain(spark: SparkSession, lake: Lake, every_minutes: float) -> None:
    """Compact small files and remove old ones, in the writer process (no concurrent commits)."""
    while True:
        time.sleep(every_minutes * 60)
        for path in lake.tables():
            try:
                spark.sql(f"OPTIMIZE delta.`{path}`")
                spark.sql(f"VACUUM delta.`{path}` RETAIN 24 HOURS")
                log.info("maintained %s", path)
            except Exception as error:
                log.warning("maintenance of %s failed: %s", path, error)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")
    lake = Lake()
    serving = Serving(os.environ.get("POSTGRES_DSN", "postgresql://predmaint:predmaint@postgres:5432/predmaint"))
    spark.streams.addListener(ProgressToPostgres(serving))
    trigger = os.environ.get("TRIGGER_INTERVAL", "2 seconds")

    bronze = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092"))
        .option("subscribe", TOPIC_TELEMETRY)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", 20000)
        .load()
        .select(
            F.col("key").cast("string").alias("kafka_key"),
            F.col("value").cast("string").alias("payload"),
            "partition",
            "offset",
            F.col("timestamp").alias("kafka_timestamp"),
            F.current_timestamp().alias("ingested_at"),
        )
        .withColumn("ingest_date", F.to_date("ingested_at"))
    )
    (
        bronze.writeStream.queryName("bronze")
        .format("delta")
        .outputMode("append")
        .partitionBy("ingest_date")
        .option("checkpointLocation", lake.checkpoint("bronze"))
        .trigger(processingTime=trigger)
        .start(lake.bronze)
    )

    _wait_for_table(spark, lake.bronze)
    parsed = parse(spark.readStream.format("delta").load(lake.bronze))
    (
        valid_rows(parsed)
        .withWatermark("event_time", "2 minutes")
        .dropDuplicatesWithinWatermark(["event_id"])
        .writeStream.queryName("silver")
        .format("delta")
        .outputMode("append")
        .partitionBy("event_date")
        .option("checkpointLocation", lake.checkpoint("silver"))
        .trigger(processingTime=trigger)
        .start(lake.silver)
    )
    (
        rejected_rows(parsed)
        .writeStream.queryName("quarantine")
        .format("delta")
        .outputMode("append")
        .partitionBy("event_date")
        .option("checkpointLocation", lake.checkpoint("quarantine"))
        .trigger(processingTime=trigger)
        .start(lake.quarantine)
    )

    _wait_for_table(spark, lake.silver)
    silver = spark.readStream.format("delta").load(lake.silver)
    (
        minute_aggregates(silver.withWatermark("event_time", "1 minute"))
        .writeStream.queryName("machine_minute")
        .outputMode("update")
        .foreachBatch(make_minute_sink(spark, lake, serving))
        .option("checkpointLocation", lake.checkpoint("machine_minute"))
        .trigger(processingTime="10 seconds")
        .start()
    )
    (
        silver.writeStream.queryName("scoring")
        .foreachBatch(make_scoring_sink(spark, lake, serving))
        .option("checkpointLocation", lake.checkpoint("scoring"))
        .trigger(processingTime=trigger)
        .start()
    )

    threading.Thread(target=maintain, args=(spark, lake, float(os.environ.get("MAINTENANCE_MINUTES", "60"))), daemon=True).start()
    spark.streams.awaitAnyTermination()


def _wait_for_table(spark: SparkSession, path: str, timeout_s: int = 600) -> None:
    """Downstream streams start once the upstream table has its first commit."""
    from delta.tables import DeltaTable

    deadline = time.monotonic() + timeout_s
    while not DeltaTable.isDeltaTable(spark, path):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} was not created within {timeout_s}s")
        time.sleep(3)


if __name__ == "__main__":
    main()
