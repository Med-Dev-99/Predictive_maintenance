"""Data quality checks on the lakehouse and the serving database, every 15 minutes.

Results land in `dq_results` (shown in Grafana). Any failing `error` check fails the task, so a
broken feed is visible in Airflow and alerting can hook into task failures.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="data_quality",
    schedule="*/15 * * * *",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    tags=["data-quality", "predictive-maintenance"],
    doc_md=__doc__,
)
def data_quality():
    @task.bash(execution_timeout=timedelta(minutes=5))
    def checks() -> str:
        return "/opt/predmaint/bin/predmaint quality"

    checks()


data_quality()
