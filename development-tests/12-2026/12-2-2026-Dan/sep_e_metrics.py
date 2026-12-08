"""Bin frequencies, regression metrics, and specialist-ablation diagnostics."""

import hashlib

import numpy as np
from sklearn.neighbors import KernelDensity


RARE_THRESHOLD = float(np.log(10))


def rare_mask(targets):
    """The exact boundary belongs to the rare bin. Targets are in log units."""
    return np.asarray(targets, dtype="float64").reshape(-1) >= RARE_THRESHOLD


def bin_statistics(targets):
    """Call ONLY on the current training subset when constructing loss weights."""
    values = np.asarray(targets, dtype="float64").reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bin estimation requires nonempty, finite training targets.")
    rare_count = int(rare_mask(values).sum())
    common_count = len(values) - rare_count
    if min(common_count, rare_count) == 0:
        raise ValueError("Both common and rare training examples are required.")
    return {"training_count": len(values), "common_count": common_count,
            "rare_count": rare_count, "common_proportion": common_count / len(values),
            "rare_proportion": rare_count / len(values), "threshold": RARE_THRESHOLD}


def discrepancy_weights(targets, statistics):
    """Use direct bin frequency, NOT reciprocal frequency or batch frequency."""
    return np.where(rare_mask(targets), statistics["rare_proportion"],
                    statistics["common_proportion"]).astype("float32")


def regression_metrics(targets, predictions):
    values = np.asarray(targets, dtype="float64").reshape(-1)
    predicted = np.asarray(predictions, dtype="float64").reshape(-1)
    if not len(values) or values.shape != predicted.shape:
        raise ValueError("Predictions must match the nonempty target array.")
    if not np.isfinite(values).all() or not np.isfinite(predicted).all():
        raise ValueError("Cannot report nonfinite predictions or targets.")
    errors = predicted - values
    rare = rare_mask(values)
    overall = float(np.abs(errors).mean())
    rare_mae = float(np.abs(errors[rare]).mean()) if rare.any() else None
    return {"overall_mae": overall,
            "common_mae": float(np.abs(errors[~rare]).mean()) if (~rare).any() else None,
            "rare_mae": rare_mae,
            "aore": (overall + rare_mae) / 2 if rare_mae is not None else None,
            "overall_mse": float(np.square(errors).mean())}


def correction_metrics(targets, full, general):
    """Change size is descriptive; positive MAE benefit establishes usefulness."""
    values = np.asarray(targets, dtype="float64").reshape(-1)
    full = np.asarray(full, dtype="float64").reshape(-1)
    general = np.asarray(general, dtype="float64").reshape(-1)
    rare = rare_mask(values)
    result = {}
    for name, mask in (("common", ~rare), ("rare", rare)):
        result[name] = {
            "count": int(mask.sum()),
            "mean_absolute_change": float(np.abs(full[mask] - general[mask]).mean()) if mask.any() else None,
            "mean_squared_change": float(np.square(full[mask] - general[mask]).mean()) if mask.any() else None,
            "mae_benefit": float((np.abs(general[mask] - values[mask])
                                  - np.abs(full[mask] - values[mask])).mean()) if mask.any() else None,
        }
    return result


def summarize_metrics(metric_sets):
    """Report mean and population standard deviation across all experiment seeds."""
    summary = {}
    for key in metric_sets[0]:
        values = [metrics[key] for metrics in metric_sets]
        summary[key] = ({"mean": float(np.mean(values)), "std": float(np.std(values))}
                        if all(value is not None for value in values) else {"mean": None, "std": None})
    return summary


def print_metric_summary(title, full, general):
    print(f"\n{title}\n{'Metric':<20} {'Full model':>14} {'BA disabled':>14}")
    for key in ("aore", "overall_mae", "common_mae", "rare_mae", "overall_mse"):
        values = ["N/A" if item[key] is None else f"{item[key]:.6f}" for item in (full, general)]
        print(f"{key:<20} {values[0]:>14} {values[1]:>14}")


def target_digest(targets):
    return hashlib.sha256(np.asarray(targets, dtype="<f8").reshape(-1).tobytes()).hexdigest()


def fit_discrepancy_profile(training_targets, settings):
    values = np.asarray(training_targets, dtype="float64").reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("KDE requires nonempty, finite training targets.")
    if settings.discrepancy_mode == "bin_frequency":
        return {"mode": "bin_frequency", "bin_statistics": bin_statistics(values)}
    bandwidth = settings.kde_bandwidth
    if bandwidth is None:
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.
        bandwidth = max(1.06 * std * len(values) ** (-1 / 5), settings.kde_minimum_bandwidth)
    return {"mode": settings.discrepancy_mode, "kernel": "gaussian",
            "bandwidth": float(bandwidth), "normalization": "raw_density",
            "bandwidth_rule": "fixed" if settings.kde_bandwidth is not None else "1.06*sample_std*n**(-1/5), floored",
            "minimum_bandwidth": settings.kde_minimum_bandwidth,
            "training_count": len(values), "training_target_sha256": target_digest(values),
            "training_targets": values.tolist(), "bin_statistics": bin_statistics(values)}


def profile_density(targets, profile):
    values = np.asarray(targets, dtype="float64").reshape(-1, 1)
    if not np.isfinite(values).all():
        raise ValueError("Density queries must be finite.")
    if not len(values):
        return np.empty(0, dtype="float64")
    reference = np.asarray(profile["training_targets"], dtype="float64").reshape(-1, 1)
    kde = KernelDensity(kernel="gaussian", bandwidth=profile["bandwidth"]).fit(reference)
    return np.exp(kde.score_samples(values))


def profile_weights(targets, profile, densities=None):
    if profile["mode"] == "bin_frequency":
        return discrepancy_weights(targets, profile["bin_statistics"])
    weights = (profile_density(targets, profile) if densities is None
               else np.asarray(densities, dtype="float64").reshape(-1).copy())
    if profile["mode"] == "kde_common_only":
        weights[rare_mask(targets)] = 0.
    elif profile["mode"] != "kde":
        raise ValueError("Unknown discrepancy mode.")
    weights = weights.astype("float32")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Discrepancy weights must be finite and nonnegative.")
    return weights


def weight_summary(targets, weights):
    values = np.asarray(weights, dtype="float64").reshape(-1)
    rare = rare_mask(targets)
    total = float(values.sum())
    records = []
    for name, mask in (("common", ~rare), ("rare", rare)):
        selected = values[mask]
        records.append({"region": name, "count": int(mask.sum()),
                        "mean_pi": float(selected.mean()) if len(selected) else None,
                        "min_pi": float(selected.min()) if len(selected) else None,
                        "max_pi": float(selected.max()) if len(selected) else None,
                        "pi_mass_fraction": float(selected.sum() / total) if total else 0.})
    return records
