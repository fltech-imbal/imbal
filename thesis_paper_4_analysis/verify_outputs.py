"""PyCharm Run: independently check the persisted analysis outputs, without training."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from PIL import Image

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent


def verify_outputs():
    required = ["aggregate_results.csv", "aggregate_results.txt", "implementation_verification.txt", "results_summary.txt"]
    for dataset in ("sep_c", "sep_e"):
        required += [f"{dataset}_{suffix}" for suffix in (
            "best_model_predictions.csv", "top5_rare_errors.txt", "expert_analysis.txt", "pred_vs_actual.png", "pred_vs_actual.pdf")]
    for name in required:
        assert (OUTPUT / name).is_file() and (OUTPUT / name).stat().st_size > 0, name
    messages = [f"PASS: all {len(required)} requested report/data/figure files exist and are nonempty."]
    aggregate = pd.read_csv(OUTPUT / "aggregate_results.csv")
    seeds = aggregate[aggregate.row_type == "seed"]
    summaries = aggregate[aggregate.row_type == "summary"]
    assert len(seeds) == 60 and len(summaries) == 22
    for _, summary in summaries.iterrows():
        part = seeds[(seeds.dataset == summary.dataset) & (seeds.configuration == summary.configuration)]
        assert len(part) == summary.seed_count
        if not len(part):
            assert summary.configuration == "Sequential unweighted KDE" and pd.isna(summary.aore)
            continue
        np.testing.assert_allclose(part.aore, (part.overall_mae + part.rare_mae) / 2, rtol=0, atol=2e-7)
        for metric in ("overall_mae", "common_mae", "rare_mae", "aore"):
            np.testing.assert_allclose(summary[metric], part[metric].mean(), rtol=0, atol=1e-12)
            if len(part) > 1:
                np.testing.assert_allclose(summary[metric + "_std"], part[metric].std(ddof=0), rtol=0, atol=1e-12)
                np.testing.assert_allclose(summary[metric + "_sample_std"], part[metric].std(ddof=1), rtol=0, atol=1e-12)
            else:
                assert pd.isna(summary[metric + "_std"])
    messages.append("PASS: 22 configuration summaries, 60 seed results, AORE identities, means, both SD conventions, and missing-result labels.")
    verification = json.loads((OUTPUT / "prediction_verification.json").read_text())
    for dataset, expected_count in (("sep_c", 766), ("sep_e", 8260)):
        frame = pd.read_csv(OUTPUT / f"{dataset}_best_model_predictions.csv")
        assert len(frame) == expected_count
        np.testing.assert_array_equal(frame.test_sample_index, np.arange(expected_count))
        np.testing.assert_array_equal(frame.csv_line_number, frame.test_sample_index + 2)
        rare = frame.actual_target >= np.log(10)
        np.testing.assert_array_equal(frame.metric_region == "rare", rare)
        np.testing.assert_array_equal(frame.target_region == "elevated", (frame.actual_target >= 0) & ~rare)
        original = pd.read_csv(ROOT / frame.source_test_file.iloc[0])
        target_column = "ln_peak_intensity" if dataset == "sep_c" else "p16.4_tplus6"
        np.testing.assert_allclose(frame.original_csv_target, original[target_column], rtol=0, atol=1e-14)
        np.testing.assert_allclose(frame.actual_target, original[target_column].to_numpy(dtype="float32"), rtol=0, atol=1e-14)
        scores, weights, predictions = [], [], []
        for expert in ("common", "rare"):
            predicted = frame[f"{expert}_expert_prediction"]
            scale = frame[f"{expert}_expert_laplace_scale"]
            log_scale = frame[f"{expert}_expert_predicted_log_scale"]
            raw = frame[f"{expert}_expert_raw_log_scale"]
            uncertainty = frame[f"{expert}_expert_uncertainty_trust"]
            density = frame[f"{expert}_expert_density_trust"]
            np.testing.assert_allclose(log_scale, np.clip(raw, -10, 10), rtol=0, atol=1e-12)
            np.testing.assert_allclose(scale, np.exp(log_scale), rtol=2e-6, atol=1e-8)
            np.testing.assert_allclose(uncertainty, np.exp(-log_scale), rtol=2e-6, atol=1e-8)
            score = frame[f"raw_{expert}_gate_output"] * uncertainty
            if dataset == "sep_c":
                assert density.between(1e-7 - 1e-14, 1).all()
                score = score * density
            else:
                assert density.isna().all()
            scores.append(score.to_numpy())
            weights.append(frame[f"{expert}_expert_normalized_weight"].to_numpy())
            predictions.append(predicted.to_numpy())
            np.testing.assert_allclose(frame[f"{expert}_expert_absolute_error"], abs(predicted - frame.actual_target), rtol=1e-6, atol=1e-6)
        scores, weights, predictions = np.column_stack(scores), np.column_stack(weights), np.column_stack(predictions)
        total = scores.sum(axis=1, keepdims=True)
        normalized = np.divide(scores, total, out=np.full_like(scores, .5), where=total > 0)
        np.testing.assert_allclose(weights, normalized, rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=2e-7)
        np.testing.assert_allclose(np.sum(weights * predictions, axis=1), frame.final_ensemble_prediction, rtol=1e-5, atol=1e-5)
        error = frame.final_ensemble_prediction - frame.actual_target
        np.testing.assert_allclose(frame.signed_prediction_error, error, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(frame.absolute_prediction_error, abs(error), rtol=1e-6, atol=1e-6)
        metrics = {"overall_mae": float(abs(error).mean()), "rare_mae": float(abs(error[rare]).mean())}
        metrics["aore"] = (metrics["overall_mae"] + metrics["rare_mae"]) / 2
        for key in metrics:
            np.testing.assert_allclose(metrics[key], verification[dataset]["saved_metrics"][key], rtol=0, atol=2e-6)
        top = pd.read_csv(OUTPUT / f"{dataset}_top5_rare_errors.csv")
        expected = frame[rare].sort_values(["absolute_prediction_error", "test_sample_index"], ascending=[False, True]).head(5)
        np.testing.assert_array_equal(top.test_sample_index, expected.test_sample_index)
        group_masks = {
            "common (including elevated)": ~rare,
            "rare": rare,
            "elevated (subset of common)": frame.target_region == "elevated",
            "common below zero (excluding elevated)": frame.target_region == "common",
        }
        statistics = pd.read_csv(OUTPUT / f"{dataset}_expert_region_statistics.csv")
        for _, row in statistics.iterrows():
            mask = group_masks[row.group]
            assert row.sample_count == int(mask.sum())
            values = frame.loc[mask, row.quantity].dropna()
            if not len(values):
                assert pd.isna(row["mean"]) and pd.isna(row.std_population)
            else:
                np.testing.assert_allclose(row["mean"], values.mean(), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(row.std_population, values.std(ddof=0), rtol=1e-12, atol=1e-12)
        with Image.open(OUTPUT / f"{dataset}_pred_vs_actual.png") as image:
            assert image.size == (2100, 1800)
            np.testing.assert_allclose(image.info["dpi"], (300, 300), rtol=0, atol=.01)
        messages.append(f"PASS: {dataset}, {expected_count} original indices, target/region identity, log-scale clipping, scales, trusts, weight equations, reconstruction, errors, saved metrics, top-five indices, all region means/SDs, 300-DPI PNG.")
    (OUTPUT / "validation_results.txt").write_text("\n".join(messages) + "\n", encoding="utf-8")
    print("\n".join(messages), flush=True)


if __name__ == "__main__":
    verify_outputs()
