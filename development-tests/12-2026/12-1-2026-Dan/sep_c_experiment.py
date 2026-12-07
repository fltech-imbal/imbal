"""Run comparisons, preserve every seed, and reload a representative model."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tensorflow import keras

from sep_c_metrics import (bin_statistics, correction_metrics, print_metric_summary,
                           rare_mask, regression_metrics, summarize_metrics)
from sep_c_models import load_model, predict_in_batches, save_model
from sep_c_training import train_model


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
