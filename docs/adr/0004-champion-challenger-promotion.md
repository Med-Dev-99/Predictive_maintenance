# 4. Champion/challenger promotion in the MLflow registry

**Status:** accepted

## Context

The platform must score from the first minute, before any fleet history exists, and keep improving
as history accumulates, without a human copying model files or a bad model reaching production.

## Decision

- **Baseline:** at start-up, `predmaint train-baseline` fits LightGBM on the AI4I 2020 table
  (instantaneous physics features, "is this cycle failing?") and becomes the `champion` alias.
- **Challenger:** the hourly Airflow DAG `retrain_failure_model` labels the last 6 hours of Silver
  telemetry in SQL ("does this tool run fail within the next 10 cycles?"), adds trend features and
  trains a challenger.
- **Fair comparison:** both models are scored on the same, most recent 25 % of time; the alert
  threshold is chosen on a separate validation slice. PR-AUC is the decision metric because failures
  are rare (ROC-AUC flatters imbalanced problems).
- **Promotion:** the `champion` alias moves only if the challenger beats it by at least 0.01 PR-AUC;
  otherwise the new version gets the `challenger` alias. Both scores are logged in MLflow.
- **Rollout:** the streaming job polls the alias every 30 s and hot-swaps the model without losing
  per-machine state.

## Consequences

- Every promotion is reproducible and auditable from MLflow runs.
- Rollback is one alias change in the MLflow UI; the stream picks it up within 30 s.
