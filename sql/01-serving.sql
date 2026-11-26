-- Serving layer fed by the streaming job, read by the API and Grafana.
\connect predmaint

-- Micro-batch ledger: a retried Spark batch is applied once (exactly-once into Postgres).
CREATE TABLE stream_batches (
    query      text        NOT NULL,
    batch_id   bigint      NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (query, batch_id)
);

-- Latest reading, risk and explanation per machine.
CREATE TABLE machine_state (
    machine_id            text PRIMARY KEY,
    machine_type          text NOT NULL,
    event_time            timestamptz NOT NULL,
    cycle                 bigint NOT NULL,
    status                text NOT NULL,
    air_temperature_k     double precision,
    process_temperature_k double precision,
    rotational_speed_rpm  double precision,
    torque_nm             double precision,
    tool_wear_min         double precision,
    power_w               double precision,
    risk                  double precision,
    predicted_mode        text,
    reason                text,
    model_version         text,
    scored_at             timestamptz
);

-- Every scored cycle (last 6 hours; the lakehouse keeps the full history).
CREATE TABLE risk_scores (
    machine_id    text        NOT NULL,
    event_time    timestamptz NOT NULL,
    cycle         bigint      NOT NULL,
    status        text        NOT NULL,
    late          boolean     NOT NULL DEFAULT false,
    risk          double precision,
    model_version text,
    scored_at     timestamptz NOT NULL,
    latency_ms    integer
);
CREATE INDEX risk_scores_machine_cycle ON risk_scores (machine_id, cycle DESC);
CREATE INDEX risk_scores_scored_at ON risk_scores USING brin (scored_at);

CREATE TABLE alerts (
    alert_id       text PRIMARY KEY,
    machine_id     text        NOT NULL,
    machine_type   text        NOT NULL,
    cycle          bigint      NOT NULL,
    event_time     timestamptz NOT NULL,
    raised_at      timestamptz NOT NULL,
    risk           double precision NOT NULL,
    predicted_mode text,
    reason         text,
    model_version  text,
    status         text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'confirmed', 'false_alarm', 'preempted')),
    failure_cycle  bigint,
    lead_cycles    integer,
    closed_at      timestamptz
);
CREATE INDEX alerts_raised_at ON alerts (raised_at DESC);

CREATE TABLE failures (
    id           bigserial PRIMARY KEY,
    machine_id   text        NOT NULL,
    cycle        bigint      NOT NULL,
    event_time   timestamptz NOT NULL,
    failure_mode text        NOT NULL,
    alert_id     text REFERENCES alerts (alert_id),
    lead_cycles  integer,
    caught       boolean     NOT NULL
);
CREATE INDEX failures_event_time ON failures (event_time DESC);

CREATE TABLE machine_minute (
    window_start       timestamptz NOT NULL,
    machine_id         text        NOT NULL,
    machine_type       text        NOT NULL,
    readings           integer     NOT NULL,
    failures           integer     NOT NULL,
    maintenance_cycles integer     NOT NULL,
    avg_temp_diff_k    double precision,
    avg_power_w        double precision,
    avg_torque_nm      double precision,
    avg_speed_rpm      double precision,
    max_tool_wear_min  double precision,
    PRIMARY KEY (machine_id, window_start)
);

CREATE TABLE pipeline_metrics (
    id                        bigserial PRIMARY KEY,
    recorded_at               timestamptz NOT NULL DEFAULT now(),
    query                     text,
    batch_id                  bigint,
    input_rows                bigint,
    input_rows_per_second     double precision,
    processed_rows_per_second double precision,
    duration_ms               bigint
);

CREATE TABLE dq_results (
    id         bigserial PRIMARY KEY,
    run_id     text        NOT NULL,
    check_name text        NOT NULL,
    severity   text        NOT NULL,
    passed     boolean     NOT NULL,
    observed   double precision,
    expected   text,
    details    text,
    checked_at timestamptz NOT NULL DEFAULT now()
);

-- New alerts are pushed to listeners (the API's /alerts/stream) by the database itself.
CREATE FUNCTION notify_alert() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_notify('alerts', row_to_json(NEW)::text);
    RETURN NEW;
END $$;
CREATE TRIGGER alerts_notify AFTER INSERT ON alerts FOR EACH ROW EXECUTE FUNCTION notify_alert();

-- How well the system predicts. RNF is random by design (0.1 % per cycle), so recall excludes it.
-- Precision = confirmed / (confirmed + false alarms); alerts preempted by planned maintenance are
-- reported separately (whether the part would have failed is unknowable).
CREATE VIEW alert_performance AS
WITH f AS (
    SELECT count(*) AS failures,
           count(*) FILTER (WHERE caught) AS caught,
           count(*) FILTER (WHERE failure_mode <> 'RNF') AS predictable,
           count(*) FILTER (WHERE caught AND failure_mode <> 'RNF') AS predictable_caught,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY lead_cycles) FILTER (WHERE caught) AS median_lead_cycles
    FROM failures
), a AS (
    SELECT count(*) FILTER (WHERE status = 'confirmed') AS confirmed,
           count(*) FILTER (WHERE status = 'false_alarm') AS false_alarms,
           count(*) FILTER (WHERE status = 'preempted') AS preempted,
           count(*) FILTER (WHERE status = 'open') AS open_alerts
    FROM alerts
)
SELECT f.failures, f.caught, f.predictable, f.predictable_caught,
       round((f.predictable_caught::numeric / NULLIF(f.predictable, 0)), 3) AS recall,
       a.confirmed, a.false_alarms, a.preempted, a.open_alerts,
       round((a.confirmed::numeric / NULLIF(a.confirmed + a.false_alarms, 0)), 3) AS precision,
       f.median_lead_cycles
FROM f, a;
