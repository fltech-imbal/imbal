"""Sequential averaging with weighted ensemble loss and AORE acceptance.

Open this file in PyCharm and press Run. Settings are in create_settings().
Only the new expert is optimized; previous predictions and error weights stay
fixed. For expert k, MSE against k*y - sum(previous_predictions), scaled by
1/k**2, is exactly MSE of the arithmetic ensemble prediction against y.
The scale is retained, including its effect on gradients. Validation is
unweighted. Original modules and runner behavior are not modified.

Saved fold curves: weighted_ensemble_loss (training), val_ensemble_mse
(validation and checkpoint selection), and val_expert_mse (diagnostic only).
Expert acceptance uses ensemble validation AORE = (overall MAE + rare MAE)/2.
A candidate must improve AORE by at least 1%; epoch selection still uses MSE.
Outputs have their own run name; the MSE-acceptance runner is unchanged.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import KFold
from tensorflow import keras

from sep_e_experiment import (
    load_sep_e_dataset, load_median_ensemble, print_metric_summary,
    report_split, show_median_predictions,
)
from sep_e_metrics import (
    RARE_THRESHOLD, average_metrics, compare_second_expert, print_prefix_metrics,
    print_validation_comparison, regression_metrics,
)
from sep_e_models import (
    SequentialEnsemble, build_expert, build_router, predict_in_batches,
    prefix_prediction, router_inputs,
)
from sep_e_settings import EXPERIMENT_DIRECTORY, OCTOBER_DIRECTORY, ExperimentSettings
from sep_e_training import (
    ValidationFold, expert_weights, router_targets, router_weights, select_router_epochs,
)
from sequential_rarity import CandidateFit


TRAINING_OBJECTIVE = "previous_error_weighted_ensemble_mse"
ACCEPTANCE_METRIC = "ensemble_validation_aore"


def create_settings():
    return ExperimentSettings(
        run_name="sep_e_sequential_ensemble_loss_aore_acceptance",
        experiment_directory=EXPERIMENT_DIRECTORY,
        data_directory=OCTOBER_DIRECTORY,
        seeds=(42, 43, 44, 45, 46),
        fold_count=5,
        maximum_epochs=500,
        early_stopping_patience=100,
        training_batch_size=32,
        prediction_batch_size=128,
        maximum_experts=5,
        minimum_relative_improvement=0.01,
        router_threshold=0.5,
        balance_router_classes=False,
        expert_mode="direct",
        expert_epoch_selection="ensemble_mean",
        load_saved_model=False,
        saved_model_directory=None,
        show_visualizations=False,
    )


def compensation_targets(targets, previous_predictions):
    """Return k*y - sum(previous), without modifying targets or cached predictions."""
    targets = np.asarray(targets, dtype="float64").reshape(-1, 1)
    previous = np.asarray(previous_predictions, dtype="float64")
    if previous.ndim != 2 or previous.shape[0] != len(targets):
        raise ValueError("Previous predictions must align with the target rows.")
    labels = (previous.shape[1] + 1) * targets - previous.sum(axis=1, keepdims=True)
    labels = labels.astype("float32")
    if not np.isfinite(labels).all():
        raise ValueError("Nonfinite compensation targets.")
    return labels


def build_ensemble_loss_expert(number, input_count, settings):
    expert = build_expert(number, input_count, settings)
    # Standard Keras loss/config keeps saved experts portable. sample_weight
    # multiplies squared error before reduction by batch size, as before.
    expert.compile(
        optimizer=keras.optimizers.Adam(settings.learning_rate),
        loss="mse", loss_weights=1.0 / number**2,
    )
    return expert


class ValidationMetrics(keras.callbacks.Callback):
    """val_loss already equals ensemble MSE; log standalone error separately."""

    def __init__(self, features, targets, expert_number, batch_size):
        super().__init__()
        self.features = features
        self.targets = np.asarray(targets, dtype="float64").reshape(-1)
        self.expert_number, self.batch_size = expert_number, batch_size

    def on_epoch_end(self, epoch, logs=None):
        if logs is None or "val_loss" not in logs:
            raise ValueError("Ensemble validation requires validation loss.")
        score = float(logs["val_loss"])
        standalone = score
        if self.expert_number > 1:
            prediction = predict_in_batches(self.model, self.features, self.batch_size).ravel()
            standalone = float(np.mean(np.square(prediction - self.targets)))
        if not np.isfinite([score, standalone]).all():
            raise ValueError("Nonfinite validation MSE.")
        logs["val_ensemble_mse"] = score
        logs["val_expert_mse"] = standalone


def fit_expert_candidate(features, targets, folds, seed, settings, number):
    fold_predictions, selections, epochs = [], [], []
    validation_predictions = np.empty(len(targets), dtype="float64")
    for fold_number, fold in enumerate(folds, 1):
        training, validation = fold.training_indices, fold.validation_indices
        if fold.predictions.shape[1] != number - 1:
            raise ValueError("Candidate number must follow the frozen expert prefix.")
        # Weights use ORIGINAL labels and previous errors, never compensation labels.
        weights = expert_weights(targets[training], fold.predictions[training], settings)
        labels = compensation_targets(targets, fold.predictions)
        keras.utils.set_random_seed(seed + number * (len(folds) + 1) + fold_number)
        expert = build_ensemble_loss_expert(number, features.shape[1], settings)
        metrics = ValidationMetrics(features[validation], targets[validation], number,
                                    settings.prediction_batch_size)
        stopping = keras.callbacks.EarlyStopping(
            monitor="val_ensemble_mse", patience=settings.early_stopping_patience,
            mode="min", restore_best_weights=True,
        )
        print(f"Expert {number}: ensemble-loss epoch-selection fold "
              f"{fold_number}/{len(folds)}", flush=True)
        history = expert.fit(
            features[training], labels[training], sample_weight=weights,
            validation_data=(features[validation], labels[validation]),
            epochs=settings.maximum_epochs, batch_size=settings.training_batch_size,
            callbacks=[metrics, stopping], shuffle=False, verbose=0,
        ).history
        curve = np.asarray(history["val_ensemble_mse"])
        if not np.isfinite(curve).all():
            raise ValueError("Nonfinite ensemble validation history.")
        best_epoch = int(np.argmin(curve) + 1)
        epochs.append(best_epoch)
        selections.append({
            "fold": fold_number, "monitor": "val_ensemble_mse",
            "training_objective": TRAINING_OBJECTIVE,
            "best_epoch": best_epoch, "epochs_run": len(curve),
            "best_score": float(curve[best_epoch - 1]),
            "weighted_ensemble_loss": [float(v) for v in history["loss"]],
            "val_ensemble_mse": curve.tolist(),
            "val_expert_mse": [float(v) for v in history["val_expert_mse"]],
        })
        reason = "early stopping" if stopping.stopped_epoch > 0 else "epoch limit"
        print(f"Expert {number}, fold {fold_number}: {reason} at {len(curve)} epochs; "
              f"restored epoch {best_epoch}, ensemble validation MSE="
              f"{curve[best_epoch - 1]:.6f}, standalone MSE="
              f"{history['val_expert_mse'][best_epoch - 1]:.6f}", flush=True)
        prediction = predict_in_batches(expert, features, settings.prediction_batch_size)
        candidate = np.column_stack((fold.predictions, prediction))
        fold_predictions.append(candidate)
        validation_predictions[validation] = prefix_prediction(
            candidate[validation], residual=False).ravel()
    return CandidateFit(max(1, int(np.round(np.mean(epochs)))),
                        fold_predictions, validation_predictions, selections)


def select_experts(features, targets, folds, seed, settings):
    if not np.any(np.asarray(targets) >= RARE_THRESHOLD):
        raise ValueError("AORE acceptance requires rare rows in the training validation pool.")
    selected_epochs, history = [], []
    previous_score, first_predictions = None, None
    for number in range(1, settings.maximum_experts + 1):
        candidate = fit_expert_candidate(features, targets, folds, seed, settings, number)
        metrics = regression_metrics(targets, candidate.validation_predictions)
        score = metrics["aore"]
        if score is None or not np.isfinite(score):
            raise ValueError("AORE acceptance requires finite held-out ensemble AORE.")
        accepted = previous_score is None or (
            previous_score > 0
            and score <= previous_score * (1 - settings.minimum_relative_improvement)
        )
        step = {
            "validation_mse": metrics["overall_mse"], "validation_aore": score,
            "acceptance_metric": ACCEPTANCE_METRIC, "accepted": accepted,
            "relative_improvement": (None if previous_score in (None, 0)
                                     else (previous_score - score) / previous_score),
            "fold_selection": candidate.fold_selection, "refit_epochs": candidate.epochs,
            "training_objective": TRAINING_OBJECTIVE,
        }
        if number == 1:
            first_predictions = candidate.validation_predictions
        elif number == 2:
            step["held_out_comparison"] = compare_second_expert(
                targets, first_predictions, candidate.validation_predictions)
            print_validation_comparison(step["held_out_comparison"])
        history.append(step)
        print(f"Expert {number}: validation ensemble AORE {score:.6f}, "
              f"MSE {metrics['overall_mse']:.6f}, accepted={accepted}")
        if not accepted:
            print(f"Rejecting expert {number} and stopping ensemble growth: "
                  f"AORE {previous_score:.6f} -> {score:.6f}; required improvement "
                  f"{settings.minimum_relative_improvement:.1%}.", flush=True)
            break
        selected_epochs.append(candidate.epochs)
        previous_score = score
        for fold, prediction in zip(folds, candidate.fold_predictions):
            fold.predictions = prediction
    return selected_epochs, history


def train_ensemble(features, targets, seed, settings):
    if settings.residual or settings.expert_epoch_selection != "ensemble_mean":
        raise ValueError("This runner requires direct averaging and ensemble early stopping.")
    splitter = KFold(n_splits=settings.fold_count, shuffle=True, random_state=seed)
    folds = [
        ValidationFold(training, validation, np.empty((len(targets), 0), dtype="float32"))
        for training, validation in splitter.split(features)
    ]
    expert_epochs, validation_history = select_experts(features, targets, folds, seed, settings)
    experts, refit_losses = [], []
    predictions = np.empty((len(targets), 0), dtype="float32")
    for number, epoch_count in enumerate(expert_epochs, 1):
        # Recompute fixed weights and compensation targets from FULL-DATA
        # previous experts, not the fold models. Test rows never enter training.
        weights = expert_weights(targets, predictions, settings)
        labels = compensation_targets(targets, predictions)
        keras.utils.set_random_seed(seed + 1000 * number)
        expert = build_ensemble_loss_expert(number, features.shape[1], settings)
        print(f"Expert {number}: ensemble-loss refit for {epoch_count} epochs", flush=True)
        history = expert.fit(
            features, labels, sample_weight=weights, epochs=epoch_count,
            batch_size=settings.training_batch_size, shuffle=False, verbose=0,
        ).history
        refit_losses.append([float(v) for v in history["loss"]])
        expert.trainable = False
        experts.append(expert)
        prediction = predict_in_batches(expert, features, settings.prediction_batch_size)
        predictions = np.column_stack((predictions, prediction))

    routers, router_epochs = [], []
    for number in range(1, len(experts)):
        # Router architecture, BCE stopping, labels, and weights are unchanged.
        epoch_count = select_router_epochs(features, targets, folds, number, seed, settings)
        prefix = predictions[:, :number]
        inputs = router_inputs(features, prefix, residual=False)
        labels = router_targets(targets, predictions, number, residual=False)
        keras.utils.set_random_seed(seed + 1000 * number)
        router = build_router(number, inputs.shape[1], settings)
        print(f"Router {number}: fitting all training rows for {epoch_count} epochs", flush=True)
        router.fit(inputs, labels, sample_weight=router_weights(labels, settings),
                   epochs=epoch_count, batch_size=settings.training_batch_size,
                   shuffle=False, verbose=0)
        routers.append(router)
        router_epochs.append(epoch_count)
    ensemble = SequentialEnsemble(experts, routers, settings.router_threshold,
                                  settings.prediction_batch_size, residual=False)
    return ensemble, {
        "acceptance_metric": ACCEPTANCE_METRIC,
        "training_objective": TRAINING_OBJECTIVE,
        "expert_epochs": expert_epochs, "router_epochs": router_epochs,
        "validation_history": validation_history,
        "refit_weighted_ensemble_loss": refit_losses,
    }


def run_experiment(settings, training, testing, preprocessing):
    if settings.load_saved_model:
        _, saved_metadata = SequentialEnsemble.load(settings.model_directory / "median.zip")
        if saved_metadata.get("training_objective") != TRAINING_OBJECTIVE:
            raise ValueError("Saved model was not trained with weighted ensemble loss.")
        if saved_metadata.get("acceptance_metric") != ACCEPTANCE_METRIC:
            raise ValueError("Saved model did not use ensemble AORE acceptance.")
        ensemble, median_seed = load_median_ensemble(settings, preprocessing)
        print(f"Loaded median seed {median_seed}, {len(ensemble.experts)} accepted experts")
        print_metric_summary("Median model test metrics", report_split(ensemble, testing))
        if settings.show_visualizations:
            show_median_predictions(ensemble, testing)
        return ensemble

    results = []
    training_features, training_targets = training
    for seed in settings.seeds:
        keras.backend.clear_session()
        print(f"Training {settings.run_name}, seed {seed}")
        ensemble, training_details = train_ensemble(training_features, training_targets, seed, settings)
        metadata = {
            "seed": seed, "preprocessing": preprocessing, **training_details,
            "settings": {key: str(value) if isinstance(value, Path) else value
                         for key, value in asdict(settings).items()},
        }
        ensemble.save(settings.model_directory / f"seed_{seed}.zip", metadata)
        result = {
            "seed": seed, "accepted_experts": len(ensemble.experts),
            "attempted_experts": len(training_details["validation_history"]),
            "validation_history": training_details["validation_history"],
            "training": report_split(ensemble, training), "test": report_split(ensemble, testing),
        }
        results.append(result)
        print(f"Seed {seed}: {result['accepted_experts']} accepted / "
              f"{result['attempted_experts']} attempted experts")
        print_metric_summary("Training metrics", result["training"])
        print_metric_summary("Test metrics", result["test"])

    # Test AORE identifies the representative run only after all fits are final.
    ranked_results = sorted(results, key=lambda result: result["test"]["routed"]["aore"])
    median_seed = ranked_results[len(results) // 2]["seed"]
    average_test = {
        method: average_metrics([result["test"][method] for result in results])
        for method in results[0]["test"]
    }
    summary = {"training_objective": TRAINING_OBJECTIVE,
               "acceptance_metric": ACCEPTANCE_METRIC, "median_seed": median_seed,
               "average_test": average_test, "runs": results}
    comparisons = [result["validation_history"][1]["held_out_comparison"]
                   for result in results if len(result["validation_history"]) >= 2]
    if comparisons:
        average_validation = {
            key: average_metrics([comparison[key] for comparison in comparisons])
            for key in ("expert_1", "two_expert_sum" if settings.residual else "two_expert_mean", "oracle")
        }
        summary["average_expert_2_validation"] = average_validation
        print_prefix_metrics(f"Held-out validation averages across {len(comparisons)} seeds", average_validation)

    settings.result_path.parent.mkdir(parents=True, exist_ok=True)
    settings.result_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Keep a complete median bundle that can be loaded or moved on its own.
    with TemporaryDirectory(dir=settings.model_directory) as directory:
        median_archive = Path(directory) / "median.zip"
        shutil.copyfile(settings.model_directory / f"seed_{median_seed}.zip", median_archive)
        median_archive.replace(settings.model_directory / "median.zip")
    print_metric_summary(f"Test averages across {len(results)} seeds", average_test, prefix="Mean ")
    median_aore = ranked_results[len(results) // 2]["test"]["routed"]["aore"]
    print(f"Median seed: {median_seed} (routed test AORE {median_aore:.6f})")
    ensemble, _ = load_median_ensemble(settings, preprocessing)
    if settings.show_visualizations:
        show_median_predictions(ensemble, testing)
    return ensemble

if __name__ == "__main__":
    settings = create_settings()
    print("Training: weighted ensemble MSE; weights from previous ensemble errors.", flush=True)
    print("Early stopping: unweighted ensemble validation MSE.", flush=True)
    print(f"Expert acceptance: at least {settings.minimum_relative_improvement:.1%} "
          "improvement in ensemble validation AORE.", flush=True)
    print(f"Results: {settings.result_path}", flush=True)
    print(f"Models: {settings.model_directory}", flush=True)
    run_experiment(settings, *load_sep_e_dataset(settings.data_directory))
