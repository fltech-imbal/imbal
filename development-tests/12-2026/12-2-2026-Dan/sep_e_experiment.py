"""Run comparisons, preserve every seed, and reload a representative model."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from sep_e_metrics import (bin_statistics, correction_metrics, print_metric_summary,
                           rare_mask, regression_metrics, summarize_metrics)
from sep_e_models import load_model, predict_in_batches, save_model
from sep_e_training import train_model
from sep_e_metrics import profile_density, profile_weights, target_digest, weight_summary


def report_split(model, split, batch_size):
    features, targets = split
    full = predict_in_batches(model, features, batch_size)
    general = predict_in_batches(model, features, batch_size, include_specialist=False)
    return {"full": regression_metrics(targets, full),
            "general": regression_metrics(targets, general),
            "corrections": correction_metrics(targets, full, general)}


def show_predictions(model, testing, batch_size, title):
    import matplotlib.pyplot as plt

    features, targets = testing
    full = predict_in_batches(model, features, batch_size)
    general = predict_in_batches(model, features, batch_size, include_specialist=False)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    low, high = min(targets.min(), full.min(), general.min()), max(targets.max(), full.max(), general.max())
    for axis, prediction, name in zip(axes, (general, full), ("BA disabled", "Full model")):
        axis.scatter(targets.ravel(), prediction.ravel(), c=rare_mask(targets), cmap="coolwarm", s=10, alpha=.5)
        axis.plot([low, high], [low, high], "k--")
        axis.set(xlabel="Actual log target", ylabel="Predicted log target", title=name)
    figure.suptitle(title)
    figure.tight_layout()
    plt.show()


def load_saved(settings, preprocessing, method):
    model, metadata = load_model(settings.model_directory / method / "median.zip")
    if metadata["preprocessing"] != preprocessing:
        raise ValueError("The evaluation data schema differs from the saved model schema.")
    saved_mode = metadata.get("discrepancy_profile", {}).get("mode", "bin_frequency")
    if saved_mode != settings.discrepancy_mode:
        raise ValueError("The saved model uses a different discrepancy mode.")
    return model, metadata


def write_results(path, summary):
    """Checkpoint completed runs; an interrupted experiment retains their results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_experiment(settings, training, testing, preprocessing):
    if not rare_mask(testing[1]).any():
        raise ValueError("AORE reporting requires at least one rare test sample.")
    if settings.load_saved_model:
        model, metadata = load_saved(settings, preprocessing, settings.saved_method)
        if settings.discrepancy_mode != "bin_frequency":
            write_report(settings, training, testing, preprocessing)
        else:
            report = report_split(model, testing, settings.prediction_batch_size)
            print_metric_summary(f"Loaded {settings.saved_method}, median seed {metadata['seed']}",
                                 report["full"], report["general"])
            print("Specialist effects:", json.dumps(report["corrections"], indent=2))
        if settings.show_visualizations:
            show_predictions(model, testing, settings.prediction_batch_size, settings.saved_method)
        return model

    # New runs should not silently replace earlier scientific results.
    if settings.result_path.exists() or any(settings.model_directory.glob("*/seed_*.zip")):
        raise FileExistsError("Saved results already exist. Choose a new run_name or set load_saved_model=True.")
    statistics = bin_statistics(training[1])
    print("Actual full-training bin frequencies:", json.dumps(statistics, indent=2), flush=True)
    configuration = {key: str(value) if isinstance(value, Path) else value
                     for key, value in asdict(settings).items()}
    summary = {"settings": configuration, "preprocessing": preprocessing,
               "bin_statistics": statistics, "methods": {}, "complete": False}

    for method in settings.methods:
        records = []
        method_summary = {"runs": records}
        summary["methods"][method] = method_summary
        for seed in settings.seeds:
            print(f"\nTraining {method}, seed {seed}", flush=True)
            model, details = train_model(*training, method, seed, settings)
            metadata = {"seed": seed, "method": method, "settings": configuration,
                        "preprocessing": preprocessing, **details}
            directory = settings.model_directory / method
            save_model(model, directory / f"seed_{seed}.zip", metadata)
            merged = model.merged_model()
            probe = training[0][:settings.prediction_batch_size]
            np.testing.assert_allclose(np.asarray(merged(probe)), np.asarray(model(probe)), rtol=1e-5, atol=1e-6)
            merged.save(directory / f"seed_{seed}_merged.keras")
            record = {"seed": seed, **details,
                      "training": report_split(model, training, settings.prediction_batch_size),
                      "test": report_split(model, testing, settings.prediction_batch_size)}
            records.append(record)
            print_metric_summary("Test metrics", record["test"]["full"], record["test"]["general"])
            print("Specialist effects:", json.dumps(record["test"]["corrections"], indent=2))
            write_results(settings.result_path, summary)

        # Retain the previous experiments' convention: test AORE selects only a
        # representative archive/plot, never epochs or training hyperparameters.
        # Scientific comparisons use ALL seed results, not this median archive.
        ranked = sorted(records, key=lambda item: item["test"]["full"]["aore"])
        median_seed = ranked[len(ranked) // 2]["seed"]
        method_summary.update({"median_seed": median_seed,
                               "test_summary": {mode: summarize_metrics([item["test"][mode] for item in records])
                                                for mode in ("full", "general")}})
        shutil.copyfile(directory / f"seed_{median_seed}.zip", directory / "median.zip")
        shutil.copyfile(directory / f"seed_{median_seed}_merged.keras", directory / "median_merged.keras")
        write_results(settings.result_path, summary)

    summary["complete"] = True
    write_results(settings.result_path, summary)
    if settings.discrepancy_mode != "bin_frequency":
        write_report(settings, training, testing, preprocessing, summary)
    print("\nFull-model test results across seeds (mean +/- standard deviation)")
    for method, result in summary["methods"].items():
        print(method + ": " + ", ".join(f"{key}={values['mean']:.6f} +/- {values['std']:.6f}"
              for key, values in result["test_summary"]["full"].items() if values["mean"] is not None))
    print(f"Saved results: {settings.result_path}")
    method = settings.saved_method if settings.saved_method in settings.methods else settings.methods[-1]
    keras.backend.clear_session()
    model, metadata = load_saved(settings, preprocessing, method)
    if settings.show_visualizations:
        show_predictions(model, testing, settings.prediction_batch_size, f"{method}, seed {metadata['seed']}")
    return model


def prediction_rows(model, split, profile, batch_size):
    features, targets = split
    targets = np.asarray(targets, dtype="float64").reshape(-1)
    full = predict_in_batches(model, features, batch_size).reshape(-1).astype("float64")
    general = predict_in_batches(model, features, batch_size, False).reshape(-1).astype("float64")
    density = profile_density(targets, profile)
    full_error, general_error = full - targets, general - targets
    pi = profile_weights(targets, profile, density)
    return pd.DataFrame({"Index": np.arange(len(targets)), "Target": targets,
                         "BA disabled": general, "Full model": full,
                         "General abs error": np.abs(general_error),
                         "Full abs error": np.abs(full_error),
                         "BA benefit": np.abs(general_error) - np.abs(full_error),
                         "Full signed error": full_error, "Correction": full - general,
                         "Target density": density, "Pi": pi,
                         "Pi * correction^2": pi * np.square(full - general)})


def region_comparison(rows):
    rare = rare_mask(rows.Target)
    records = []
    for name, mask in (("common", ~rare), ("rare", rare)):
        group = rows.loc[mask]
        records.append({"Region": name, "Count": len(group),
                        "General MAE": group["General abs error"].mean(),
                        "Full MAE": group["Full abs error"].mean(),
                        "General MSE": np.square(group["General abs error"]).mean(),
                        "Full MSE": np.square(group["Full abs error"]).mean(),
                        "BA MAE benefit": group["BA benefit"].mean(),
                        "Improved": int((group["BA benefit"] > 0).sum()),
                        "Worsened": int((group["BA benefit"] < 0).sum()),
                        "Unchanged": int((group["BA benefit"] == 0).sum()),
                        # Denominator is the ENTIRE split, matching reduce_mean.
                        "Discrepancy contribution": group["Pi * correction^2"].sum() / len(rows)})
    return pd.DataFrame(records)


def top_rare_rows(rows, error_column, count):
    return rows.loc[rare_mask(rows.Target)].sort_values(
        error_column, ascending=False, kind="stable").head(count)


def write_report(settings, training, testing, preprocessing, summary=None):
    blocks = []
    output = settings.result_path.parent / f"{settings.run_name}_tables"
    output.mkdir(parents=True, exist_ok=True)

    def line(text):
        blocks.append(text)
        print(text, flush=True)

    def table(title, frame, filename):
        line("\n" + title)
        line(frame.to_string(index=False, na_rep="N/A", float_format="{:.6f}".format))
        frame.to_csv(output / filename, index=False)

    line(f"{settings.dataset.upper()} MORE | {settings.discrepancy_mode}")
    if summary is not None:
        rows = []
        for method, result in summary["methods"].items():
            for run in result["runs"]:
                for mode in ("general", "full"):
                    rows.append({"Method": method, "Seed": run["seed"], "Mode": mode,
                                 **run["test"][mode]})
        table("Test metrics by seed", pd.DataFrame(rows), "seed_metrics.csv")
        aggregate = []
        for method, result in summary["methods"].items():
            for mode, metrics in result.get("test_summary", {}).items():
                for metric, values in metrics.items():
                    aggregate.append({"Method": method, "Mode": mode, "Metric": metric,
                                      "Mean": values["mean"], "Std": values["std"]})
        if aggregate:
            table("Test metrics across seeds", pd.DataFrame(aggregate), "seed_summary.csv")

    methods = list(summary["methods"]) if summary is not None else [settings.saved_method]
    for method in methods:
        model, metadata = load_model(settings.model_directory / method / "median.zip")
        if metadata["preprocessing"] != preprocessing:
            raise ValueError("The evaluation schema differs from the saved model schema.")
        profile = metadata["discrepancy_profile"]
        if profile["mode"] != settings.discrepancy_mode:
            raise ValueError("The saved model uses a different discrepancy mode.")
        if profile["training_target_sha256"] != target_digest(training[1]):
            raise ValueError("Training targets differ from the saved KDE reference distribution.")
        line(f"\nLoaded {method}, median seed {metadata['seed']}")
        line(f"KDE bandwidth: {profile['bandwidth']:.6f}; normalization: {profile['normalization']}")
        line(f"Refit epochs: {metadata['refit_epochs']}")
        fold_rows = [{"Fold": fold["fold"], "Best epoch": fold["best_epoch"],
                      "Epochs run": fold["epochs_run"], "Validation MSE": fold["best_validation_mse"],
                      "KDE bandwidth": fold["discrepancy_profile"]["bandwidth"]}
                     for fold in metadata["folds"]]
        table("Saved fold selection", pd.DataFrame(fold_rows), f"{method}_folds.csv")
        table("Training discrepancy weights", pd.DataFrame(weight_summary(
            training[1], profile_weights(training[1], profile))), f"{method}_training_weights.csv")
        for split_name, split in (("training", training), ("test", testing)):
            rows = prediction_rows(model, split, profile, settings.prediction_batch_size)
            rows.to_csv(output / f"{method}_{split_name}_predictions.csv", index=False)
            metrics = {name: regression_metrics(rows.Target, rows[name])
                       for name in ("Full model", "BA disabled")}
            table(f"Median model {split_name} metrics",
                  pd.DataFrame(metrics).rename_axis("Metric").reset_index(),
                  f"{method}_{split_name}_metrics.csv")
            table(f"{split_name.capitalize()} BA effects", region_comparison(rows),
                  f"{method}_{split_name}_effects.csv")
            for ranking, error in (("full", "Full abs error"), ("general", "General abs error")):
                selected = top_rare_rows(rows, error, settings.top_error_samples).copy()
                selected.insert(0, "Rank", np.arange(1, len(selected) + 1))
                table(f"Top {len(selected)} rare {split_name} errors (ranked by {ranking})",
                      selected, f"{method}_{split_name}_top_rare_{ranking}.csv")
    line("\nIndex: zero-based within split. Training indices use pooled CSV order.")
    line("BA benefit: general absolute error - full absolute error. Positive means improvement.")
    line("Pi: training-target KDE density, masked for common-only. Test Pi is diagnostic only.")
    line("Density is not a correctness probability. MORE has no routing trust or mixture weights.")
    line("Discrepancy contributions exclude scheduled alpha. Prediction MSE includes every sample.")
    settings.report_path.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    print(f"Saved tables: {settings.report_path}", flush=True)
    return settings.report_path
