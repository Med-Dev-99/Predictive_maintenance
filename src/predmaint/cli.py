"""Command line entry point: `predmaint <command>` (used by containers and Airflow tasks)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _simulate(args: argparse.Namespace) -> int:
    import random

    from confluent_kafka import Producer

    from predmaint.contract import TOPIC_TELEMETRY
    from predmaint.settings import settings
    from predmaint.simulator import FaultInjector, build_fleet, run

    producer = Producer(
        {
            "bootstrap.servers": settings.kafka_bootstrap,
            "enable.idempotence": True,
            "acks": "all",
            "linger.ms": 20,
            "compression.type": "zstd",
            "client.id": "fleet-simulator",
        }
    )

    def send(key: str, payload: bytes) -> None:
        producer.produce(TOPIC_TELEMETRY, key=key.encode(), value=payload)
        producer.poll(0)

    faults = FaultInjector(
        random.Random(args.seed + 1),
        duplicate_rate=args.duplicate_rate,
        late_rate=args.late_rate,
        malformed_rate=args.malformed_rate,
    )
    logging.info(
        "simulating %d machines, one cycle every %.2fs, to %s", args.machines, args.cycle_seconds, settings.kafka_bootstrap
    )
    import time

    start_cycle = int(time.time() / args.cycle_seconds)  # counters keep increasing across restarts
    fleet = build_fleet(args.machines, args.seed, start_cycle)
    run(send, fleet, faults, args.cycle_seconds, args.max_cycles, flush=lambda: producer.flush(5))
    return 0


def _train_baseline(args: argparse.Namespace) -> int:
    from predmaint.train import train_baseline

    print(json.dumps(train_baseline(Path(args.csv)), default=str))
    return 0


def _retrain(args: argparse.Namespace) -> int:
    from predmaint.lake import read_silver
    from predmaint.train import retrain

    telemetry = read_silver(args.hours)
    logging.info("training window: %d readings over %.1f h", len(telemetry), args.hours)
    print(json.dumps(retrain(telemetry), default=str))
    return 0


def _quality(_: argparse.Namespace) -> int:
    from predmaint.quality import main

    return main()


def _contract(args: argparse.Namespace) -> int:
    from predmaint.contract import write_json_schema

    write_json_schema(Path(args.out))
    return 0


def _api(_: argparse.Namespace) -> int:
    from predmaint.api import run

    run()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(prog="predmaint", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="stream fleet telemetry to Kafka")
    s.add_argument("--machines", type=int, default=20)
    s.add_argument("--cycle-seconds", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--max-cycles", type=int, default=None)
    s.add_argument("--duplicate-rate", type=float, default=0.01)
    s.add_argument("--late-rate", type=float, default=0.01)
    s.add_argument("--malformed-rate", type=float, default=0.003)
    s.set_defaults(func=_simulate)

    b = sub.add_parser("train-baseline", help="train on AI4I 2020; champion if none exists")
    b.add_argument("--csv", default="data/ai4i2020.csv")
    b.set_defaults(func=_train_baseline)

    r = sub.add_parser("retrain", help="train a challenger on fleet telemetry; promote if better")
    r.add_argument("--hours", type=float, default=6.0)
    r.set_defaults(func=_retrain)

    sub.add_parser("quality", help="run data quality checks").set_defaults(func=_quality)

    c = sub.add_parser("contract", help="write the telemetry JSON Schema")
    c.add_argument("--out", default="contracts/telemetry.v1.schema.json")
    c.set_defaults(func=_contract)

    sub.add_parser("api", help="serve the REST API").set_defaults(func=_api)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
