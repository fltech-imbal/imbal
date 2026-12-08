"""Local CSV loading, seed runs, reporting, and saved-model evaluation."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tensorflow import keras

from sep_e_metrics import RARE_THRESHOLD, average_metrics, print_metric_summary, regression_metrics
from sep_e_models import SequentialEnsemble
from sep_e_diagnostics import report_rare_errors
from sep_e_training import train_ensemble


def load_dataset(settings):
    training_files = ["sep_e_log_normalized_training.csv", "sep_e_log_normalized_validation.csv"]
    testing_file, target_column, input_count = "sep_e_log_normalized_test.csv", "p16.4_tplus6", 156
    feature_columns = None

    def read_split(filename):
        nonlocal feature_columns
        path = Path(settings.data_directory) / filename
        dataframe = pd.read_csv(path)
        targets = dataframe.pop(target_column).to_numpy(dtype="float32").reshape(-1, 1)
        columns = list(dataframe.columns)
        if len(columns) != input_count or (feature_columns is not None and columns != feature_columns):
            raise ValueError(f"Unexpected input count or column order in {path}.")
        feature_columns = columns
        features = dataframe.to_numpy(dtype="float32")
        if not len(features) or not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets)):
            raise ValueError(f"{path} is empty or contains nonfinite values.")
        return features, targets

    splits = [read_split(filename) for filename in training_files]
    training = tuple(np.concatenate(arrays, axis=0) for arrays in zip(*splits))
    testing = read_split(testing_file)
    preprocessing = {"dataset": settings.dataset, "feature_columns": feature_columns,
                     "target_column": target_column, "rare_threshold": float(RARE_THRESHOLD),
                     "normalization": "Inputs already normalized in the supplied CSV files"}
    return training, testing, preprocessing


def report_split(ensemble, split):
    features, targets = split
    prediction, expert_predictions, _ = ensemble.predict_full(features, return_details=True)
    return {"routed": regression_metrics(targets, ensemble.predict(features)),
            "full_quality_weighted": regression_metrics(targets, prediction),
            "full_mean": regression_metrics(targets, expert_predictions.mean(axis=1))}


def show_median_predictions(ensemble, testing):
    import matplotlib.pyplot as plt

    features, targets = testing
    predictions = ensemble.predict(features)
    low, high = min(targets.min(), predictions.min()), max(targets.max(), predictions.max())
    plt.scatter(targets.ravel(), predictions.ravel(), alpha=0.5, s=10)
    plt.plot([low, high], [low, high], "k--")
    plt.xlabel("Actual target")
    plt.ylabel("Quality-weighted prediction")
    plt.title("Median-seed weighted KDE sequential ensemble")
    plt.tight_layout()
    plt.show()


def load_saved_ensemble(settings, preprocessing, seed=None):
    filename = "median.zip" if seed is None else f"seed_{seed}.zip"
    ensemble, metadata = SequentialEnsemble.load(settings.model_directory / filename)
    if metadata["preprocessing"] != preprocessing:
        raise ValueError("The evaluation data schema differs from the saved model schema.")
    if seed is not None and metadata["seed"] != seed:
        raise ValueError("The archive seed differs from the requested evaluation seed.")
    return ensemble, metadata["seed"]


def load_median_ensemble(settings, preprocessing):
    return load_saved_ensemble(settings, preprocessing)


def run_experiment(settings, training, testing, preprocessing):
    if settings.capture_second_expert:
        from sep_e_capture import run_diagnostic_capture
        return run_diagnostic_capture(settings, training, testing, preprocessing)
    if not np.any(testing[1] >= RARE_THRESHOLD):
        raise ValueError("AORE reporting requires at least one rare test sample.")
    if settings.load_saved_model:
        for requested_seed in settings.saved_evaluation_seeds or (None,):
            keras.backend.clear_session()
            ensemble, seed = load_saved_ensemble(settings, preprocessing, requested_seed)
            print(f"Loaded saved seed {seed}, {len(ensemble.experts)} accepted experts", flush=True)
            if settings.top_error_samples:
                metrics = report_rare_errors(ensemble, training, testing, settings, seed)
            else:
                metrics = report_split(ensemble, testing)
            print_metric_summary(f"Saved seed {seed} test metrics", metrics)
            if settings.show_visualizations:
                show_median_predictions(ensemble, testing)
        # Preserve the runner's existing single-ensemble return contract.
        return ensemble

    results = []
    for seed in settings.seeds:
        keras.backend.clear_session()
        print(f"Training {settings.run_name}, seed {seed}", flush=True)
        ensemble, details = train_ensemble(*training, seed, settings)
        metadata = {"seed": seed, "preprocessing": preprocessing, **details,
                    "settings": {key: str(value) if isinstance(value, Path) else value
                                 for key, value in asdict(settings).items()}}
        ensemble.save(settings.model_directory / f"seed_{seed}.zip", metadata)
        result = {"seed": seed, "accepted_experts": len(ensemble.experts),
                  "attempted_experts": len(details["validation_history"]), **details,
                  "training": report_split(ensemble, training), "test": report_split(ensemble, testing)}
        results.append(result)
        print_metric_summary("Training metrics", result["training"])
        print_metric_summary("Test metrics", result["test"])

    # Preserve the earlier representative-seed reporting convention. Test AORE
    # never selects expert depth, epochs, weights, or density profiles.
    ranked = sorted(results, key=lambda result: result["test"]["routed"]["aore"])
    median_seed = ranked[len(ranked) // 2]["seed"]
    averages = {method: average_metrics([result["test"][method] for result in results])
                for method in ("routed", "full_quality_weighted", "full_mean")}
    summary = {"median_seed": median_seed, "average_test": averages, "runs": results}
    settings.result_path.parent.mkdir(parents=True, exist_ok=True)
    settings.result_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with TemporaryDirectory(dir=settings.model_directory) as directory:
        archive = Path(directory) / "median.zip"
        shutil.copyfile(settings.model_directory / f"seed_{median_seed}.zip", archive)
        archive.replace(settings.model_directory / "median.zip")
    print_metric_summary(f"Test averages across {len(results)} seeds", averages)
    print(f"Median seed: {median_seed}; results: {settings.result_path}")
    ensemble, _ = load_median_ensemble(settings, preprocessing)
    if settings.top_error_samples:
        report_rare_errors(ensemble, training, testing, settings, median_seed)
    if settings.show_visualizations:
        show_median_predictions(ensemble, testing)
    return ensemble
