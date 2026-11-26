"""Read-only access to the Delta lakehouse from Python (delta-rs), without Spark.

Spark is the only writer of every table (see docs/adr/0003-single-writer.md); training and data
quality read snapshots here.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pyarrow.compute as pc
from deltalake import DeltaTable

from predmaint.settings import Settings, settings


def read_silver(hours: float, cfg: Settings = settings) -> pd.DataFrame:
    """Validated telemetry of the last `hours`, sorted by machine and cycle."""
    table = DeltaTable(cfg.table("silver", "telemetry"), storage_options=cfg.storage_options())
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    dates = [(since + timedelta(days=d)).date().isoformat() for d in range((datetime.now(timezone.utc) - since).days + 2)]
    data = table.to_pyarrow_dataset().to_table(filter=pc.field("event_date").isin(dates))
    df = data.to_pandas()
    if df.empty:
        return df
    df = df[pd.to_datetime(df["event_time"], utc=True) >= since]
    return df.sort_values(["machine_id", "cycle"]).reset_index(drop=True)


def table_version(layer: str, name: str, cfg: Settings = settings) -> int:
    return DeltaTable(cfg.table(layer, name), storage_options=cfg.storage_options()).version()
