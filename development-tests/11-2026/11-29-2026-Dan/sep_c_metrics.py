"""The same SEP regression metrics used by the November 8/9 experiments."""

import numpy as np


RARE_THRESHOLD = np.log(10)


def regression_metrics(targets, predictions):
    targets = np.asarray(targets).ravel()
    errors = np.asarray(predictions).ravel().astype("float64") - targets
    absolute_errors = np.abs(errors)
    rare = targets >= RARE_THRESHOLD
    overall_mae = float(absolute_errors.mean())
    rare_mae = float(absolute_errors[rare].mean()) if rare.any() else None
    return {
        "aore": (overall_mae + rare_mae) / 2 if rare_mae is not None else None,
        "overall_mae": overall_mae,
        "common_mae": float(absolute_errors[~rare].mean()) if (~rare).any() else None,
        "rare_mae": rare_mae,
        "overall_mse": float(np.mean(np.square(errors))),
    }


def average_metrics(metric_sets):
    return {key: float(np.mean([metrics[key] for metrics in metric_sets])) if value is not None else None
            for key, value in metric_sets[0].items()}


def print_metric_summary(title, metrics):
    print(f"\n{title}")
    print(f"{'Metric':<20} {'Routed KDE':>14} {'Full KDE':>14} {'Full mean':>14}")
    for key in ("aore", "overall_mae", "common_mae", "rare_mae", "overall_mse"):
        values = [metrics[method][key] for method in ("routed", "full_quality_weighted", "full_mean")]
        formatted = ["N/A" if value is None else f"{value:.6f}" for value in values]
        print(f"{key:<20}" + "".join(f" {value:>14}" for value in formatted))
