"""Retrain the failure-risk model on recent fleet telemetry and promote it only if it is better.

The task runs the project's own CLI in its isolated virtualenv; the decision (promoted or kept)
and both models' metrics are printed as JSON and recorded in MLflow.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import dag, task

PREDMAINT = "/opt/predmaint/bin/predmaint"


@dag(
    dag_id="retrain_failure_model",
    schedule="0 * * * *",  # hourly: the fleet produces ~72k labelled cycles per hour
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["mlops", "predictive-maintenance"],
    doc_md=__doc__,
)
def retrain_failure_model():
    @task.bash(execution_timeout=timedelta(minutes=20))
    def retrain() -> str:
        return f"{PREDMAINT} retrain --hours 6"

    retrain()


retrain_failure_model()
