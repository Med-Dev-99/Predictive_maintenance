"""Machine fleet simulator: AI4I 2020 physics as a continuous stream of telemetry.

The published dataset is a table of independent products. A real plant is a fleet of machines whose
tool wears down cycle after cycle and whose condition drifts before it fails. Each simulated machine
therefore keeps state between cycles:

* temperatures and torque are mean-reverting random walks with the dataset's statistics,
  speed follows torque the way it does in the data (rpm ~ 2168 - 15.74 x torque, r = -0.88);
* tool wear grows by 2/3/5 min per cycle (L/M/H); 75 % of machines change tools preventively;
* degradation episodes create the warning signs a model can learn:
  cooling fault -> heat dissipation failure, bearing wear -> overstrain, spindle slip -> power failure;
* the AI4I rules in `physics` decide when a failure actually happens, then the machine is repaired.

`FaultInjector` adds what real streams contain: duplicates, late events and malformed payloads.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from predmaint import physics
from predmaint.physics import Conditions

log = logging.getLogger(__name__)
UTC = timezone.utc  # Python 3.10 compatible (the Spark image runs 3.10)

EPISODE_RATE = 0.006  # chance per cycle that a healthy machine starts degrading
EPISODE_KINDS = ("cooling", "bearing", "slip")
TORQUE_STD = 6.0  # per-machine steady state; episodes add the large deviations seen fleet-wide
# Speed noise shrinks with torque spread so speed/torque keep the dataset correlation (r = -0.875).
SPEED_NOISE = physics.SPEED_NOISE_RPM * TORQUE_STD / physics.TORQUE_STD_NM
TORQUE_REVERSION = 0.3
TEMP_REVERSION = 0.05
DIFF_REVERSION = 0.15


@dataclass
class Episode:
    kind: str
    length: int
    step: int = 0

    @property
    def progress(self) -> float:
        return min(self.step / self.length, 1.0)


@dataclass
class Machine:
    machine_id: str
    machine_type: str
    rng: random.Random
    preventive_tool_change: bool
    cycle: int = 0
    air: float = physics.AIR_TEMP_MEAN_K
    diff: float = physics.TEMP_DIFF_MEAN_K
    torque: float = physics.TORQUE_MEAN_NM
    tool_wear: float = 0.0
    tool_failure_wear: float = 220.0
    tool_change_wear: float = math.inf
    episode: Episode | None = None
    maintenance_left: int = 0
    _pending_tool_change: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        r = self.rng
        self.air = r.gauss(physics.AIR_TEMP_MEAN_K, physics.AIR_TEMP_STD_K)
        self.diff = r.gauss(physics.TEMP_DIFF_MEAN_K, 0.4)
        self.torque = r.gauss(physics.TORQUE_MEAN_NM, TORQUE_STD)
        self.tool_wear = float(r.randint(0, 150))  # machines start at different points of the tool life
        self._new_tool()

    def _new_tool(self) -> None:
        self.tool_failure_wear = self.rng.uniform(*physics.TWF_WEAR_WINDOW_MIN)
        self.tool_change_wear = self.rng.uniform(170, 200) if self.preventive_tool_change else math.inf

    def _repair(self) -> None:
        self.tool_wear = 0.0
        self.episode = None
        self.diff = physics.TEMP_DIFF_MEAN_K
        self.torque = physics.TORQUE_MEAN_NM
        self._new_tool()

    def step(self, now: datetime) -> dict:
        """Advance one production cycle and return the telemetry it produced."""
        r = self.rng
        self.cycle += 1

        if self.maintenance_left > 0:
            self.maintenance_left -= 1
            if self.maintenance_left == 0:
                self._repair()
            self.air += TEMP_REVERSION * (physics.AIR_TEMP_MEAN_K - self.air) + r.gauss(0, 0.6)
            return self._reading(now, "maintenance", None, self.air, self.air + 2.0, 0.0, 0.0)

        if self._pending_tool_change:
            self._pending_tool_change = False
            self.maintenance_left = 2
            return self._reading(now, "maintenance", None, self.air, self.air + 5.0, 0.0, 0.0)

        if self.episode is None and r.random() < EPISODE_RATE:
            self.episode = Episode(kind=r.choice(EPISODE_KINDS), length=r.randint(40, 90))

        p = self.episode.progress if self.episode else 0.0
        kind = self.episode.kind if self.episode else None
        diff_target = physics.TEMP_DIFF_MEAN_K - (2.4 * p if kind == "cooling" else 0.0)
        torque_target = physics.TORQUE_MEAN_NM + {"cooling": 8.0, "bearing": 30.0, "slip": -27.0}.get(kind, 0.0) * p

        self.air += TEMP_REVERSION * (physics.AIR_TEMP_MEAN_K - self.air) + r.gauss(0, 0.6)
        self.diff += DIFF_REVERSION * (diff_target - self.diff) + r.gauss(0, 0.25)
        innovation = TORQUE_STD * math.sqrt(1 - (1 - TORQUE_REVERSION) ** 2)
        self.torque += TORQUE_REVERSION * (torque_target - self.torque) + r.gauss(0, innovation)
        torque = max(self.torque, 3.0)
        speed = max(physics.SPEED_INTERCEPT_RPM + physics.SPEED_PER_NM * torque + r.gauss(0, SPEED_NOISE), 300.0)
        self.tool_wear += physics.TOOL_WEAR_PER_CYCLE[self.machine_type]

        c = Conditions(self.machine_type, self.air, self.air + self.diff, speed, torque, self.tool_wear)  # type: ignore[arg-type]
        mode = physics.deterministic_failure(c, self.tool_failure_wear)
        if mode is None and r.random() < physics.RNF_PROBABILITY:
            mode = "RNF"

        if self.episode:
            self.episode.step += 1
            if self.episode.step > self.episode.length * 1.3:
                self.episode = None  # the condition recovered by itself: a near miss

        if mode:
            self.maintenance_left = r.randint(5, 15)
            return self._reading(now, "failure", mode, c.air_temperature_k, c.process_temperature_k, speed, torque)
        if self.tool_wear >= self.tool_change_wear:
            self._pending_tool_change = True  # planned tool change after this cycle
        return self._reading(now, "running", None, c.air_temperature_k, c.process_temperature_k, speed, torque)

    def _reading(
        self, now: datetime, status: str, mode: str | None, air: float, process: float, speed: float, torque: float
    ) -> dict:
        return {
            "schema_version": 1,
            # One event per machine and cycle: unique across restarts, and a resent duplicate keeps its id.
            "event_id": f"{self.machine_id}-{self.cycle:010d}",
            "machine_id": self.machine_id,
            "machine_type": self.machine_type,
            "event_time": now.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "cycle": self.cycle,
            "air_temperature_k": round(air, 2),
            "process_temperature_k": round(process, 2),
            "rotational_speed_rpm": round(speed, 1),
            "torque_nm": round(torque, 2),
            "tool_wear_min": round(self.tool_wear, 1),
            "status": status,
            "failure_mode": mode,
        }


def build_fleet(size: int, seed: int, start_cycle: int = 0) -> list[Machine]:
    """A fleet with the dataset's quality mix (60 % L, 30 % M, 10 % H).

    `start_cycle` lets cycle counters continue across simulator restarts, like real machine counters
    (the CLI derives it from the clock), so event ids never repeat.
    """
    rng = random.Random(seed)
    fleet = []
    for i in range(size):
        machine_type = rng.choices(["L", "M", "H"], weights=[6, 3, 1])[0]
        fleet.append(
            Machine(
                machine_id=f"M-{i + 1:02d}",
                machine_type=machine_type,
                rng=random.Random(rng.getrandbits(64)),
                preventive_tool_change=rng.random() < 0.75,
                cycle=start_cycle,
            )
        )
    return fleet


def simulate_history(fleet: list[Machine], cycles: int, start: datetime, cycle_seconds: float = 1.0) -> Iterator[dict]:
    """Run the fleet offline (tests, training warm-up): `cycles` cycles per machine."""
    for n in range(cycles):
        now = start + timedelta(seconds=n * cycle_seconds)
        for machine in fleet:
            yield machine.step(now)


@dataclass
class FaultInjector:
    """Turns clean readings into what a real broker delivers."""

    rng: random.Random
    duplicate_rate: float = 0.01
    late_rate: float = 0.01
    malformed_rate: float = 0.003
    max_delay_s: float = 30.0
    stats: dict[str, int] = field(default_factory=lambda: {"duplicate": 0, "late": 0, "malformed": 0})

    def corrupt(self, event: dict) -> bytes:
        self.stats["malformed"] += 1
        broken = dict(event)
        kind = self.rng.choice(["truncated", "negative_torque", "unknown_type", "missing_time", "wrong_units"])
        if kind == "truncated":
            return json.dumps(event).encode()[: self.rng.randint(10, 60)]
        if kind == "negative_torque":
            broken["torque_nm"] = -abs(broken["torque_nm"]) - 1
        elif kind == "unknown_type":
            broken["machine_type"] = "X"
        elif kind == "missing_time":
            broken.pop("event_time")
        else:
            broken["air_temperature_k"] = round(broken["air_temperature_k"] - 273.15, 2)  # Celsius sent as Kelvin
        return json.dumps(broken).encode()

    def plan(self, event: dict, now: float) -> list[tuple[float, bytes]]:
        """When (epoch seconds) and what to send for one event."""
        payload = json.dumps(event).encode()
        if self.rng.random() < self.malformed_rate:
            return [(now, self.corrupt(event))]
        sends = [(now, payload)]
        if self.rng.random() < self.late_rate:
            self.stats["late"] += 1
            sends = [(now + self.rng.uniform(5, self.max_delay_s), payload)]
        if self.rng.random() < self.duplicate_rate:
            self.stats["duplicate"] += 1
            sends.append((sends[0][0] + self.rng.uniform(0, 2), payload))
        return sends


def run(
    send: Callable[[str, bytes], None],
    fleet: list[Machine],
    faults: FaultInjector,
    cycle_seconds: float = 1.0,
    max_cycles: int | None = None,
    flush: Callable[[], None] | None = None,
) -> None:
    """Produce telemetry forever (or `max_cycles` per machine), one cycle per `cycle_seconds`."""
    queue: list[tuple[float, int, str, bytes]] = []
    seq = 0
    sent = 0
    started = last_report = time.monotonic()
    n = 0
    while max_cycles is None or n < max_cycles:
        tick = time.time()
        now = datetime.now(UTC)
        for machine in fleet:
            for at, payload in faults.plan(machine.step(now), tick):
                heapq.heappush(queue, (at, seq, machine.machine_id, payload))
                seq += 1
        while queue and queue[0][0] <= time.time():
            _, _, key, payload = heapq.heappop(queue)
            send(key, payload)
            sent += 1
        if flush:
            flush()
        n += 1
        if time.monotonic() - last_report >= 30:
            last_report = time.monotonic()
            log.info("sent %d events in %.0fs; injected %s", sent, last_report - started, faults.stats)
        time.sleep(max(0.0, cycle_seconds - (time.time() - tick)))
    while queue:  # deliver the late ones before stopping
        _, _, key, payload = heapq.heappop(queue)
        send(key, payload)
    if flush:
        flush()
