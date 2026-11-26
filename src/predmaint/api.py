"""Read API over the serving database, with a live alert stream (Server-Sent Events).

New alerts are pushed by PostgreSQL itself: an insert trigger calls pg_notify('alerts', ...), and
/alerts/stream relays those notifications, so no extra broker consumer is needed for the web.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from predmaint.settings import settings

pool = AsyncConnectionPool(settings.postgres_dsn, min_size=1, max_size=5, open=False, kwargs={"row_factory": dict_row})


@asynccontextmanager
async def lifespan(_: FastAPI):
    await pool.open()
    yield
    await pool.close()


app = FastAPI(
    title="Predictive maintenance API",
    version="2.0.0",
    description="Fleet state, failure risk and maintenance alerts, served from the streaming pipeline.",
    lifespan=lifespan,
)


async def fetch(sql: str, *params) -> list[dict]:
    async with pool.connection() as con:
        cur = await con.execute(sql, params)
        return await cur.fetchall()


@app.get("/health")
async def health() -> dict:
    rows = await fetch("SELECT max(scored_at) AS last_scored, count(*) AS machines FROM machine_state")
    return {"status": "ok", **rows[0]}


@app.get("/machines")
async def machines() -> list[dict]:
    return await fetch("SELECT * FROM machine_state ORDER BY risk DESC NULLS LAST, machine_id")


@app.get("/machines/{machine_id}")
async def machine(machine_id: str, cycles: int = Query(60, ge=1, le=1000)) -> dict:
    state = await fetch("SELECT * FROM machine_state WHERE machine_id = %s", machine_id)
    if not state:
        raise HTTPException(404, f"unknown machine {machine_id}")
    history = await fetch(
        "SELECT cycle, event_time, risk, status FROM risk_scores WHERE machine_id = %s ORDER BY cycle DESC LIMIT %s",
        machine_id,
        cycles,
    )
    return {"state": state[0], "risk_history": history[::-1]}


@app.get("/alerts")
async def alerts(limit: int = Query(50, ge=1, le=500), status: str | None = None) -> list[dict]:
    if status:
        return await fetch("SELECT * FROM alerts WHERE status = %s ORDER BY raised_at DESC LIMIT %s", status, limit)
    return await fetch("SELECT * FROM alerts ORDER BY raised_at DESC LIMIT %s", limit)


@app.get("/summary")
async def summary() -> dict:
    """How well the system predicts: caught vs missed failures, precision of alerts, lead time."""
    rows = await fetch("SELECT * FROM alert_performance")
    return rows[0] if rows else {}


async def _alert_events() -> AsyncIterator[str]:
    async with await psycopg.AsyncConnection.connect(settings.postgres_dsn, autocommit=True) as con:
        await con.execute("LISTEN alerts")
        yield "retry: 3000\n\n"
        while True:  # notifies(timeout=…) ends quietly after 15 s without events: send a keep-alive then
            async for notice in con.notifies(timeout=15):
                yield f"event: alert\ndata: {notice.payload}\n\n"
            yield ": keep-alive\n\n"


@app.get("/alerts/stream")
async def alert_stream() -> StreamingResponse:
    return StreamingResponse(_alert_events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


def run() -> None:
    import uvicorn

    uvicorn.run("predmaint.api:app", host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    run()
