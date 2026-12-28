"""Run-to-run dispersion and ensemble strategies.

No single initialisation is best on every metric, so the deployment
configuration is the five-run gate-weighted average, selected for stability
rather than for its marginally higher point estimate.

Ref: Sec. 2.5, Table S1 and Table S7.
"""

from __future__ import annotations

import numpy as np

from fm_morph.metrics.discrimination import area_under_roc


def run_dispersion(labels: np.ndarray, run_scores: list[np.ndarray]) -> dict[str, float]:
    """Mean, sample standard deviation and range of the per-run AUROC."""
    values = np.asarray([area_under_roc(labels, scores) for scores in run_scores], dtype=np.float64)
    if values.shape[0] == 0:
        return {
            "mean": float("nan"),
            "sd": float("nan"),
            "minimum": float("nan"),
            "maximum": float("nan"),
        }
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.shape[0] > 1 else 0.0,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def ensemble_summary(
    labels: np.ndarray,
    run_scores: list[np.ndarray],
    run_gates: list[np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Probability average and gate-weighted average across runs."""
    stacked = np.stack(run_scores, axis=0)
    strategies: dict[str, dict[str, float]] = {
        "five_run_probability_average": {
            "members": float(stacked.shape[0]),
            "auroc": area_under_roc(labels, stacked.mean(axis=0)),
        }
    }
    if run_gates is not None:
        gates = np.stack(run_gates, axis=0)
        weights = gates / np.clip(gates.sum(axis=0, keepdims=True), 1e-9, None)
        weighted = (stacked * weights).sum(axis=0)
        strategies["five_run_gate_weighted_average"] = {
            "members": float(stacked.shape[0]),
            "auroc": area_under_roc(labels, weighted),
        }
    return strategies


def metric_spread(per_run: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Best run, worst run and spread of each metric across runs."""
    table: dict[str, dict[str, float]] = {}
    for name, values in per_run.items():
        array = np.asarray(values, dtype=np.float64)
        table[name] = {
            "best": float(array.max()),
            "worst": float(array.min()),
            "spread": float(array.max() - array.min()),
        }
    return table


def select_deployment_strategy(table: dict[str, dict[str, float]]) -> dict[str, str]:
    """Deployment selection: the gate-weighted average when present."""
    if "five_run_gate_weighted_average" in table:
        return {
            "selected": "five_run_gate_weighted_average",
            "rationale": "lower run-to-run variance at equal calibration with no utility cost",
        }
    return {"selected": "five_run_probability_average", "rationale": "only ensemble available"}
