"""Run a December uncertainty gate experiment directly from PyCharm."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from sep_e_models import (
    InverseUncertainty, NormalizedGaussianKDE, build_density_profile,
    build_ensemble, predict_in_batches,
)
from sep_e_settings import EXPERIMENT_DIRECTORY
from sep_e_training import (
    aore_components, create_prediction_cache, mix_cached_predictions,
    select_and_train_gate, set_global_determinism, train_experts,
)


TARGET_COLUMN = "p16.4_tplus6"
RARE_THRESHOLD = np.log(10)
EXPECTED_INPUT_COUNT = 156


def load_sep_e_dataset(data_directory):
    """Combine training/validation while leaving the supplied test set held out."""

    split_arrays = {}
    expected_columns = None

    for split_name in ("training", "validation", "test"):
        data_path = Path(data_directory) / f"sep_e_log_normalized_{split_name}.csv"

        # Retain pandas' original parsing, followed by conversion to float32.
        # Release each DataFrame before reading the next split to avoid overlap.
        dataframe = pd.read_csv(data_path)
        columns = list(dataframe.columns)

        if TARGET_COLUMN not in columns:
            raise ValueError(f"{data_path} is missing {TARGET_COLUMN}.")

        if expected_columns is not None and columns != expected_columns:
            raise ValueError(f"Column order differs in {data_path}.")

        expected_columns = columns
        features = dataframe.drop(columns=[TARGET_COLUMN]).to_numpy(dtype="float32")
        targets = dataframe[TARGET_COLUMN].to_numpy(dtype="float32").reshape(-1, 1)
        del dataframe

        if features.shape[1] != EXPECTED_INPUT_COUNT:
            raise ValueError(f"Expected {EXPECTED_INPUT_COUNT} input features in {data_path}.")

        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets)):
            raise ValueError(f"{data_path} contains nonfinite inputs or targets.")

        split_arrays[split_name] = (features, targets)

    # SEP-E is already log-normalized. Applying the unused October scaling helper
    # would change the inputs, so no additional normalization is performed here.
    training_features = np.concatenate(
        [split_arrays["training"][0], split_arrays["validation"][0]], axis=0
    )
    training_targets = np.concatenate(
        [split_arrays["training"][1], split_arrays["validation"][1]], axis=0
    )

    testing_features, testing_targets = split_arrays["test"]
    return training_features, training_targets, testing_features, testing_targets


def load_saved_ensemble(settings):
    ensemble_path = settings.model_directory / "ensemble.keras"
    if not ensemble_path.is_file():
        raise FileNotFoundError(f"Train this variant first: {ensemble_path}")
    ensemble = keras.models.load_model(ensemble_path, compile=False)
    if ensemble.input_shape[-1] != EXPECTED_INPUT_COUNT:
        raise ValueError("The saved ensemble has the wrong dataset input width.")
    common_expert = ensemble.get_layer("common_expert")
    rare_expert = ensemble.get_layer("rare_expert")
    gate = ensemble.get_layer("gate")
    if any(expert.output_shape[-1] != 2 for expert in (common_expert, rare_expert)):
        raise ValueError("This experiment requires experts with prediction and log-scale outputs.")
    uncertainty_layers = [layer for layer in ensemble.layers if isinstance(layer, InverseUncertainty)]
    if len(uncertainty_layers) != 2:
        raise ValueError("The saved ensemble is not an uncertainty-quality model.")
    densities = [layer for layer in ensemble.layers if isinstance(layer, NormalizedGaussianKDE)]
    if len(densities) != (2 if settings.use_density else 0):
        raise ValueError("The saved model's quality variant does not match this script.")
    activation = gate.layers[-1].get_config().get("activation")
    if activation != ("sigmoid" if settings.regression_gate else "softmax"):
        raise ValueError("The saved gate type does not match this script.")
    profiles = None
    if settings.use_density:
        profiles = []
        for name in ("common_expert_density", "rare_expert_density"):
            layer = ensemble.get_layer(name)
            layer.query_chunk_size = settings.density_query_chunk_size
            layer.reference_chunk_size = settings.density_reference_chunk_size
            profiles.append({"training_targets": np.asarray(layer.training_targets_list, dtype="float32"),
                             "bandwidth": layer.bandwidth, "maximum_density": layer.maximum_density})
    print(f"Loaded {ensemble_path}; skipping training and density-profile fitting.")
    return ensemble, common_expert, rare_expert, gate, profiles


def save_experiment(ensemble, common_expert, rare_expert, gate, settings):
    settings.model_directory.mkdir(parents=True, exist_ok=True)
    for name, model in (("common_expert", common_expert), ("rare_expert", rare_expert),
                        ("gate", gate), ("ensemble", ensemble)):
        model.save(settings.model_directory / f"{name}.keras")
    print(f"Saved models to {settings.model_directory}")


def report_split(split_name, gate, features, targets, cache, settings):
    trust = predict_in_batches(gate, features, settings.prediction_batch_size)
    predictions, _ = mix_cached_predictions(trust, cache)
    overall, rare, aore = aore_components(targets, predictions, targets.reshape(-1) >= RARE_THRESHOLD)
    print(f"\n{split_name}: Overall MAE={overall:.6f}, Rare MAE={rare:.6f}, AORE={aore:.6f}")
    return {"overall_mae": overall, "rare_mae": rare, "aore": aore}, predictions


def run_experiment(settings):
    set_global_determinism(settings.seed)
    training_features, training_targets, testing_features, testing_targets = load_sep_e_dataset(settings.data_directory)
    regions = (training_targets.reshape(-1) >= RARE_THRESHOLD).astype("int32")
    print(f"Experiment: {settings.run_name}")
    print(f"Quality: {settings.quality_mode}; gate: {'regression' if settings.regression_gate else 'classification'}")
    print("Experts: prediction + log Laplace scale, trained with Laplace NLL")
    print(f"Training: {len(training_features)}; test: {len(testing_features)}")
    print(f"Common / rare training counts: {np.bincount(regions, minlength=2)}")

    if settings.load_saved_model:
        ensemble, common_expert, rare_expert, gate, profiles = load_saved_ensemble(settings)
    else:
        profiles = None
        if settings.use_density:
            profiles = [build_density_profile(training_targets[regions == region], settings) for region in (0, 1)]
        common_expert, rare_expert = train_experts(training_features, training_targets, regions, settings)
        print("Caching expert predictions and quality for gate training.")
        cache = create_prediction_cache(common_expert, rare_expert, training_features, profiles, settings)
        gate = select_and_train_gate(training_features, training_targets, regions, cache, settings)
        ensemble = build_ensemble(common_expert, rare_expert, gate, profiles, settings)
        save_experiment(ensemble, common_expert, rare_expert, gate, settings)

    training_cache = create_prediction_cache(common_expert, rare_expert, training_features, profiles, settings)
    testing_cache = create_prediction_cache(common_expert, rare_expert, testing_features, profiles, settings)
    training_metrics, _ = report_split("Training", gate, training_features, training_targets, training_cache, settings)
    testing_metrics, testing_predictions = report_split("Test", gate, testing_features, testing_targets, testing_cache, settings)
    results_directory = EXPERIMENT_DIRECTORY / "saved_results"
    results_directory.mkdir(parents=True, exist_ok=True)
    result_path = results_directory / f"{settings.run_name}.json"
    result_path.write_text(json.dumps({
        "run_name": settings.run_name, "quality_mode": settings.quality_mode,
        "gate_type": "regression" if settings.regression_gate else "classification",
        "expert_loss": "laplace_nll", "seed": settings.seed,
        "loaded_saved_model": settings.load_saved_model,
        "data_directory": str(settings.data_directory), "model_directory": str(settings.model_directory),
        "training": training_metrics, "test": testing_metrics,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metrics to {result_path}")
    if settings.show_visualizations:
        import matplotlib.pyplot as plt
        plt.scatter(testing_targets.reshape(-1), testing_predictions, s=10, alpha=0.5)
        limits = [min(testing_targets.min(), testing_predictions.min()),
                  max(testing_targets.max(), testing_predictions.max())]
        plt.plot(limits, limits, "k--")
        plt.xlabel("Actual target (log units)")
        plt.ylabel("Predicted target (log units)")
        plt.title(settings.run_name)
        plt.tight_layout()
        plt.show()
    return ensemble, common_expert, rare_expert, gate
