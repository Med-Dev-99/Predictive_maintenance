# 1. Simulate a machine fleet from the AI4I 2020 physics

**Status:** accepted

## Context

The 2023 version of this project replayed the AI4I 2020 CSV row by row into Kafka. Each row of that
dataset is a different product with an independent tool, so the replay had no time dimension: nothing
degrades, no machine has a history, and "predictive" maintenance reduces to classifying one row.

AI4I 2020 is itself synthetic, generated from documented rules (tool wear window, heat dissipation,
power and overstrain thresholds, random failures).

## Decision

Generate the stream with a fleet simulator that keeps per-machine state and applies the same rules:

- temperatures and torque are mean-reverting random walks with the dataset's statistics; speed follows
  torque with the dataset's slope (r = -0.88 in the data, -0.90 in the simulation);
- tool wear accumulates per cycle by quality variant;
- degradation episodes (cooling fault, bearing wear, spindle slip) push a machine towards a failure
  rule over tens of cycles, sometimes recovering by themselves (near misses);
- `predmaint.physics` is the single source of truth for the rules, shared by the simulator, the
  training labels and the alert explanations.

The original CSV is still used: it trains the baseline model that scores from minute one.

## Consequences

- Failures have precursors, so a model can warn *before* they happen, and lead time can be measured.
- The simulator is deterministic for a seed, which makes tests and model comparisons reproducible.
- Random failures (RNF) stay unpredictable by design; metrics report recall on the predictable modes.
