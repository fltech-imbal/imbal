"""Read-only diagnostics for saved sequential experts; no fitting or model writes."""

import json

import numpy as np
import pandas as pd

from sep_e_kde import quality_mixture
from sep_e_metrics import RARE_THRESHOLD, regression_metrics
from sep_e_models import predict_in_batches, router_inputs


def prediction_rows(ensemble, testing):
    """Evaluate all experts diagnostically, keeping actual routed visits separate."""
    features, targets = testing
    targets = np.asarray(targets).ravel()
    predictions = ensemble.expert_predictions(features)
    qualities = np.column_stack([
        profile.quality(predictions[:, index])
        for index, profile in enumerate(ensemble.density_profiles)
    ])
    full_weights = qualities / qualities.sum(axis=1, keepdims=True)
    full = quality_mixture(predictions, qualities).ravel()
    routed, visited_predictions, routed_weights = ensemble.predict(features, return_details=True)
    routed = routed.ravel()
    visited = np.isfinite(visited_predictions)
    rows = pd.DataFrame({
        "sample_index": np.arange(len(targets)),  # Zero-based data row, excluding CSV header.
        "csv_line": np.arange(len(targets)) + 2,
        "target": targets,
        "rare": targets >= RARE_THRESHOLD,
        "visited_experts": visited.sum(axis=1),
        "final_prediction": routed,
        "final_error": routed - targets,
        "final_abs_error": np.abs(routed - targets),
        "full_prediction": full,
    })
    for index in range(predictions.shape[1]):
        prefix = f"e{index + 1}"
        rows[f"{prefix}_prediction"] = predictions[:, index]
        rows[f"{prefix}_abs_error"] = np.abs(predictions[:, index] - targets)
        rows[f"{prefix}_trust"] = qualities[:, index]
        rows[f"{prefix}_full_weight"] = full_weights[:, index]
        rows[f"{prefix}_routed_weight"] = routed_weights[:, index]
        rows[f"{prefix}_visited"] = visited[:, index]
        if index < len(ensemble.routers):
            # Report only routers actually reached; unvisited probabilities are missing.
            active = visited[:, index]
            probability = np.full(len(targets), np.nan)
            inputs = router_inputs(features[active], visited_predictions[active, :index + 1],
                                   qualities[active, :index + 1])
            probability[active] = predict_in_batches(
                ensemble.routers[index], inputs, ensemble.prediction_batch_size).ravel()
            rows[f"router_{index + 1}_continue"] = probability
    if predictions.shape[1] >= 2:
        pair_weights = qualities[:, :2] / qualities[:, :2].sum(axis=1, keepdims=True)
        rows["e1_pair_weight"] = pair_weights[:, 0]
        rows["e2_pair_weight"] = pair_weights[:, 1]
        rows["pair_prediction"] = quality_mixture(predictions[:, :2], qualities[:, :2]).ravel()
        rows["pair_abs_error"] = np.abs(rows.pair_prediction - targets)
        # Positive means improvement; this is absolute-error reduction, not signed residual.
        rows["e2_error_reduction"] = rows.e1_abs_error - rows.e2_abs_error
        rows["pair_error_reduction"] = rows.e1_abs_error - rows.pair_abs_error
    metrics = {
        "routed": regression_metrics(targets, routed),
        "full_quality_weighted": regression_metrics(targets, full),
        "full_mean": regression_metrics(targets, predictions.mean(axis=1)),
    }
    return rows, metrics


def top_rare_rows(rows, error_column, top_n):
    """Stable ranking preserves source-row order when errors tie."""
    return rows.loc[rows.rare].sort_values(error_column, ascending=False, kind="stable").head(top_n)


def comparison_summary(targets, first, second, split, weights=None):
    targets = np.asarray(targets).ravel()
    first_error = np.abs(first - targets)
    second_error = np.abs(second - targets)
    rare = targets >= RARE_THRESHOLD
    summaries = []
    for region, mask in (("common", ~rare), ("rare", rare)):
        if not mask.any():
            continue
        row = {"split": split, "region": region, "count": int(mask.sum()),
               "e1_mae": float(first_error[mask].mean()),
               "e2_mae": float(second_error[mask].mean()),
               "e1_mse": float(np.square(first_error[mask]).mean()),
               "e2_mse": float(np.square(second_error[mask]).mean()),
               "improved": int(np.sum(second_error[mask] < first_error[mask])),
               "worsened": int(np.sum(second_error[mask] > first_error[mask])),
               "unchanged": int(np.sum(second_error[mask] == first_error[mask]))}
        if weights is not None:
            mass = float(weights[mask].sum())
            row.update({"e2_mean_training_weight": float(weights[mask].mean()),
                        "e2_training_weight_mass_fraction": mass / float(weights.sum())})
            for number, errors in ((1, first_error), (2, second_error)):
                weighted_sum = float(np.sum(weights[mask] * np.square(errors[mask])))
                row[f"e{number}_mse_under_e2_weights"] = weighted_sum / mass if mass else None
                row[f"e{number}_weighted_loss_contribution"] = weighted_sum / len(targets)
        summaries.append(row)
    return summaries


def training_comparison(ensemble, training, top_n):
    """Use archived refit weights, never assign training weights to test rows."""
    features, targets = training
    targets = np.asarray(targets).ravel()
    profile = ensemble.density_profiles[1]
    if not np.array_equal(profile.training_targets, targets):
        raise ValueError("Training targets/order differ from the archived expert-2 weight reference.")
    first, second = [predict_in_batches(model, features, ensemble.prediction_batch_size).ravel()
                     for model in ensemble.experts[:2]]
    rows = pd.DataFrame({"sample_index": np.arange(len(targets)), "target": targets,
                         "rare": targets >= RARE_THRESHOLD,
                         "e1_prediction": first, "e2_prediction": second,
                         "e1_abs_error": np.abs(first - targets),
                         "e2_abs_error": np.abs(second - targets),
                         "e2_training_weight": profile.sample_weights})
    rows["e2_error_reduction"] = rows.e1_abs_error - rows.e2_abs_error
    top = top_rare_rows(rows, "e1_abs_error", top_n)
    return comparison_summary(targets, first, second, "training_refit", profile.sample_weights), top


def print_table(title, rows, columns):
    print(f"\n{title}")
    print(rows[columns].to_string(index=False, na_rep="skipped", float_format="{:.6f}".format), flush=True)


def report_rare_errors(ensemble, training, testing, settings, seed):
    output = settings.result_path.parent / f"{settings.run_name}_diagnostics" / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating saved seed {seed}: all-expert diagnostics and actual routing...", flush=True)
    rows, metrics = prediction_rows(ensemble, testing)
    rows.to_csv(output / "test_predictions.csv", index=False)
    print("Trust = frozen weighted-KDE quality at each expert's OWN prediction, not probability of correctness.")
    print("Pair weights normalize E1/E2 trust; routed weights normalize only visited experts.")
    print("Unvisited expert predictions/trust are diagnostic only; their routed weight is zero.")
    print("Positive error reduction means improvement. Indices are zero-based; csv_line includes the header.")
    columns = ["sample_index", "target", "e1_prediction", "e1_abs_error"]
    if len(ensemble.experts) >= 2:
        columns += ["e2_prediction", "e2_abs_error", "e2_error_reduction", "e1_trust", "e2_trust",
                    "e1_pair_weight", "e2_pair_weight", "pair_prediction", "pair_abs_error",
                    "router_1_continue"]
    else:
        columns += ["e1_trust"]
    columns += ["visited_experts", "final_prediction", "final_error", "final_abs_error"]
    selections = []
    for ranking, error in (("final", "final_abs_error"), ("expert_1", "e1_abs_error")):
        top = top_rare_rows(rows, error, settings.top_error_samples).copy()
        print_table(f"Seed {seed}: top {len(top)} rare TEST errors ranked by {ranking}", top, columns)
        top.insert(0, "ranking", ranking)
        top.insert(1, "rank", np.arange(1, len(top) + 1))
        selections.append(top)
    selected = pd.concat(selections, ignore_index=True)
    selected.to_csv(output / "top_rare_test_errors.csv", index=False)
    expert_rows = []
    for _, row in selected.iterrows():
        for index in range(1, len(ensemble.experts) + 1):
            expert_rows.append({"ranking": row.ranking, "rank": row["rank"],
                                "sample_index": row.sample_index, "expert": index,
                                "prediction": row[f"e{index}_prediction"],
                                "abs_error": row[f"e{index}_abs_error"],
                                "trust": row[f"e{index}_trust"],
                                "full_weight": row[f"e{index}_full_weight"],
                                "routed_weight": row[f"e{index}_routed_weight"],
                                "visited": row[f"e{index}_visited"]})
    expert_rows = pd.DataFrame(expert_rows)
    expert_rows.to_csv(output / "top_rare_expert_details.csv", index=False)
    print_table(f"Seed {seed}: all-expert trust details for those same rows",
                expert_rows, list(expert_rows.columns))
    summary = {"seed": seed, "rare_threshold": float(RARE_THRESHOLD),
               "router_threshold": ensemble.router_threshold, "test_metrics": metrics,
               "expert_parameter_counts": [model.count_params() for model in ensemble.experts]}
    if len(ensemble.experts) >= 2:
        print("Comparing saved expert 1/2 fits and archived expert-2 training weights...", flush=True)
        comparison, training_top = training_comparison(ensemble, training, settings.top_error_samples)
        comparison += comparison_summary(rows.target.to_numpy(), rows.e1_prediction.to_numpy(),
                                         rows.e2_prediction.to_numpy(), "test")
        summary["expert_1_vs_2"] = comparison
        comparison_frame = pd.DataFrame(comparison)
        comparison_frame.to_csv(output / "expert_1_vs_2_summary.csv", index=False)
        print_table(f"Seed {seed}: expert 1 vs 2 (unweighted errors)", comparison_frame,
                    ["split", "region", "count", "e1_mae", "e2_mae", "e1_mse", "e2_mse",
                     "improved", "worsened", "unchanged"])
        print_table("Archived expert-2 training emphasis and weighted objective", comparison_frame.iloc[:2],
                    ["region", "e2_mean_training_weight", "e2_training_weight_mass_fraction",
                     "e1_mse_under_e2_weights", "e2_mse_under_e2_weights",
                     "e1_weighted_loss_contribution", "e2_weighted_loss_contribution"])
        training_top.to_csv(output / "top_rare_training_errors.csv", index=False)
        print_table("Top rare TRAINING errors under expert 1 (pooled training/validation row indices)",
                    training_top, [column for column in training_top if column != "rare"])
        summary["top_rare_rankings"] = {}
        for ranking, group in selected.groupby("ranking", sort=False):
            summary["top_rare_rankings"][ranking] = {
                "count": len(group), "e2_improved": int((group.e2_error_reduction > 0).sum()),
                "pair_improved": int((group.pair_error_reduction > 0).sum()),
                "stopped_at_e1": int((group.visited_experts == 1).sum()),
            }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Diagnostics saved to {output}", flush=True)
    return metrics
