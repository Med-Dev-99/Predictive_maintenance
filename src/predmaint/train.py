"""Model training, evaluation and champion/challenger promotion, tracked in MLflow.

* `train_baseline` fits a first model on the published AI4I 2020 table, so the platform can score
  from minute one. It only knows instantaneous physics ("is this cycle failing?").
* `retrain` fits a challenger on the fleet's own telemetry with look-ahead labels ("will this tool
  run fail within 10 cycles?") and trend features, then evaluates champion and challenger on the
  same, most recent slice of time. The challenger is promoted only if it beats the champion's
  PR-AUC by a margin; either way both scores are logged, so every decision is auditable.

PR-AUC is the headline metric: failures are rare (a few % of cycles), where ROC-AUC flatters.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from predmaint import features as feat
from predmaint.labels import label
from predmaint.scoring import FailureRiskModel
from predmaint.settings import Settings, settings

log = logging.getLogger(__name__)

EXPERIMENT = "predmaint-failure-risk"
CHAMPION, CHALLENGER = "champion", "challenger"
PROMOTION_MARGIN = 0.01
MIN_TEST_POSITIVES = 25
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 25,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 7,
}

AI4I_COLUMNS = {
    "Type": "machine_type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Target": "target",
}


@dataclass
class Evaluation:
    pr_auc: float
    roc_auc: float
    threshold: float
    precision: float
    recall: float
    positives: int
    rows: int


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """Threshold with the best F1 on validation data: (threshold, precision, recall)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-9)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(precision[i]), float(recall[i])


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float | None = None) -> Evaluation:
    t, precision, recall = best_threshold(y, p)
    if threshold is not None:  # report precision/recall at the model's own threshold
        t = threshold
        predicted = p >= t
        precision = float((predicted & (y == 1)).sum() / max(predicted.sum(), 1))
        recall = float((predicted & (y == 1)).sum() / max((y == 1).sum(), 1))
    return Evaluation(
        pr_auc=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        threshold=float(t),
        precision=precision,
        recall=recall,
        positives=int(y.sum()),
        rows=len(y),
    )


def _fit(x: pd.DataFrame, y: np.ndarray, rounds: int = 300) -> lgb.Booster:
    weight = np.where(y == 1, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)  # balance the rare class
    return lgb.train(PARAMS, lgb.Dataset(x, label=y, weight=weight), num_boost_round=rounds)


def load_ai4i(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig").rename(columns=AI4I_COLUMNS)
    return df[list(AI4I_COLUMNS.values())]


def _register(model: FailureRiskModel, run_id: str, cfg: Settings) -> str:
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=model,
        pip_requirements=["lightgbm", "pandas", "numpy"],
        registered_model_name=cfg.model_name,
    )
    return str(info.registered_model_version)


def train_baseline(csv: Path, cfg: Settings = settings) -> dict:
    """Train on AI4I 2020; becomes champion only if no champion exists yet."""
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(EXPERIMENT)
    df = load_ai4i(csv)
    x, y = feat.instant_features(df), df["target"].to_numpy()

    rng = np.random.default_rng(7)  # stratified 80/20 split
    test = np.zeros(len(y), dtype=bool)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        test[rng.choice(idx, size=len(idx) // 5, replace=False)] = True
    booster = _fit(x[~test], y[~test])
    holdout = evaluate(y[test], booster.predict(x[test]))
    final = _fit(x, y)

    with mlflow.start_run(run_name="baseline-ai4i") as run:
        mlflow.log_params({**PARAMS, "data": "ai4i2020", "target": "failure_now", "features": len(x.columns)})
        mlflow.log_metrics({f"ai4i_{k}": v for k, v in asdict(holdout).items()})
        model = FailureRiskModel(final.model_to_string(), list(x.columns), holdout.threshold, "failure_now")
        version = _register(model, run.info.run_id, cfg)
    client = MlflowClient(cfg.mlflow_uri)
    promoted = _champion_version(client, cfg) is None
    if promoted:
        client.set_registered_model_alias(cfg.model_name, CHAMPION, version)
    result = {"version": version, "promoted": promoted, "ai4i_holdout": asdict(holdout)}
    log.info("baseline: %s", json.dumps(result))
    return result


def _champion_version(client: MlflowClient, cfg: Settings) -> str | None:
    try:
        return str(client.get_model_version_by_alias(cfg.model_name, CHAMPION).version)
    except Exception:  # no registered model or no alias yet
        return None


def training_frame(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Labelled running cycles with all features, sorted in time."""
    telemetry = telemetry.sort_values(["machine_id", "cycle"]).reset_index(drop=True)
    telemetry["event_time"] = pd.to_datetime(telemetry["event_time"], utc=True)
    features = feat.build_features(telemetry)
    features["event_id"] = telemetry["event_id"].to_numpy()
    labelled = label(telemetry)
    frame = labelled[["event_id", "machine_id", "cycle", "event_time", "label", "run_failure_mode"]].merge(
        features, on="event_id", how="inner"
    )
    # Random failures (RNF) have no precursors by definition: the cycles just before one would be
    # positives without any signal, i.e. label noise. They are left out of training and evaluation
    # (and live recall is reported on predictable modes only).
    frame = frame[~((frame["label"] == 1) & (frame["run_failure_mode"] == "RNF"))]
    return frame.sort_values("event_time").reset_index(drop=True)


def retrain(telemetry: pd.DataFrame, cfg: Settings = settings) -> dict:
    """Train a challenger on fleet telemetry and promote it if it beats the champion."""
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(EXPERIMENT)
    frame = training_frame(telemetry)
    cut = frame["event_time"].quantile(0.75)  # time-based split: train on the past, test on the most recent 25 %
    train, test = frame[frame["event_time"] <= cut], frame[frame["event_time"] > cut]
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
    if y_test.sum() < MIN_TEST_POSITIVES or y_train.sum() < MIN_TEST_POSITIVES:
        result = {"status": "skipped", "reason": f"not enough failures yet ({int(y_train.sum())}/{int(y_test.sum())})"}
        log.info("retrain: %s", result)
        return result

    # Validation for the threshold: the last 20 % of the training period.
    inner_cut = train["event_time"].quantile(0.8)
    fit_part, val_part = train[train["event_time"] <= inner_cut], train[train["event_time"] > inner_cut]
    probe = _fit(fit_part[feat.ALL_FEATURES], fit_part["label"].to_numpy())
    threshold, _, _ = best_threshold(val_part["label"].to_numpy(), probe.predict(val_part[feat.ALL_FEATURES]))
    booster = _fit(train[feat.ALL_FEATURES], y_train)
    challenger = FailureRiskModel(booster.model_to_string(), feat.ALL_FEATURES, threshold, "failure_within_10_cycles")
    challenger_eval = evaluate(y_test, challenger.predict(None, test), threshold)

    client = MlflowClient(cfg.mlflow_uri)
    champion_version = _champion_version(client, cfg)
    champion_eval = None
    if champion_version:
        champion = mlflow.pyfunc.load_model(f"models:/{cfg.model_name}@{CHAMPION}").unwrap_python_model()
        champion_eval = evaluate(y_test, champion.predict(None, test), champion.threshold)

    with mlflow.start_run(run_name="challenger-fleet") as run:
        mlflow.log_params(
            {
                **PARAMS,
                "data": "fleet_telemetry",
                "target": "failure_within_10_cycles",
                "train_rows": len(train),
                "test_rows": len(test),
                "champion_version": champion_version or "none",
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in asdict(challenger_eval).items()})
        if champion_eval:
            mlflow.log_metrics({f"champion_test_{k}": v for k, v in asdict(champion_eval).items()})
        version = _register(challenger, run.info.run_id, cfg)

    promote = champion_eval is None or challenger_eval.pr_auc >= champion_eval.pr_auc + PROMOTION_MARGIN
    client.set_registered_model_alias(cfg.model_name, CHAMPION if promote else CHALLENGER, version)
    result = {
        "status": "promoted" if promote else "kept_champion",
        "challenger_version": version,
        "champion_version": version if promote else champion_version,
        "challenger": asdict(challenger_eval),
        "champion_before": asdict(champion_eval) if champion_eval else None,
        "failure_modes_in_test": test.loc[test["label"] == 1, "run_failure_mode"].value_counts().to_dict(),
    }
    log.info("retrain: %s", json.dumps(result, default=str))
    return result
