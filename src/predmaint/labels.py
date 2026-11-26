"""Training labels from telemetry history, in SQL (DuckDB).

For every running cycle: does the same tool run end in a failure within `HORIZON_CYCLES` cycles?

* runs are split at every non-running cycle, so a failure after a repair never labels the cycles
  of the previous tool;
* the last cycles of a run that was still going when the data ends are *censored*: we don't know
  their future yet, so they are dropped instead of being labelled "no failure".
"""

from __future__ import annotations

import duckdb
import pandas as pd

from predmaint.features import HORIZON_CYCLES

LABEL_SQL = """
WITH runs AS (
    SELECT *,
        COALESCE(SUM(CASE WHEN status <> 'running' THEN 1 ELSE 0 END) OVER (
            PARTITION BY machine_id ORDER BY cycle
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS run_id
    FROM telemetry
),
ends AS (
    SELECT *,
        MIN(CASE WHEN status = 'failure' THEN cycle END) OVER (PARTITION BY machine_id, run_id) AS failure_cycle,
        MAX(CASE WHEN status = 'failure' THEN failure_mode END) OVER (PARTITION BY machine_id, run_id) AS run_failure_mode,
        MAX(cycle) OVER (PARTITION BY machine_id, run_id) AS run_last_cycle,
        MAX(cycle) OVER (PARTITION BY machine_id) AS machine_last_cycle
    FROM runs
)
SELECT * EXCLUDE (machine_last_cycle),
    failure_cycle - cycle AS cycles_to_failure,
    CASE WHEN failure_cycle IS NOT NULL AND failure_cycle - cycle BETWEEN 1 AND $horizon THEN 1 ELSE 0 END AS label
FROM ends
WHERE status = 'running'
  -- censored: the run is still open at the end of the data and we can't see $horizon cycles ahead
  AND NOT (failure_cycle IS NULL AND run_last_cycle = machine_last_cycle AND machine_last_cycle - cycle < $horizon)
ORDER BY machine_id, cycle
"""


def label(telemetry: pd.DataFrame, horizon: int = HORIZON_CYCLES) -> pd.DataFrame:
    """Labelled running cycles (column `label`), sorted by machine_id, cycle."""
    with duckdb.connect() as con:
        con.register("telemetry", telemetry)
        return con.execute(LABEL_SQL, {"horizon": horizon}).df()
