"""Capture rejected fold candidates and a separate E2 refit; never replace originals."""

import csv
import hashlib
import json
import shutil
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tensorflow import keras

from sep_e_kde import build_density_profile, error_weights, quality_mixture
from sep_e_metrics import RARE_THRESHOLD, regression_metrics
from sep_e_models import SequentialEnsemble, build_expert, predict_in_batches
from sep_e_training import ValidationFold, select_experts


REPLAY_FIELDS = (
    "fold_count", "maximum_epochs", "early_stopping_patience", "training_batch_size",
    "prediction_batch_size", "learning_rate", "minimum_relative_improvement",
    "density_query_chunk_size", "density_reference_chunk_size",
)


class Tee:
    def __init__(self, console, report):
        self.console, self.report = console, report

    def write(self, text):
        self.console.write(text)
        self.report.write(text)
        self.report.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.report.flush()


def loss_rows(targets, predictions, weights):
    targets = np.asarray(targets, dtype="float64").ravel()
    errors = np.asarray(predictions, dtype="float64").ravel() - targets
    weights = np.asarray(weights, dtype="float64").ravel()
    if targets.shape != errors.shape or targets.shape != weights.shape:
        raise ValueError("Loss inputs must align.")
    if not np.all(np.isfinite(errors)) or not np.all(np.isfinite(weights)):
        raise ValueError("Nonfinite diagnostic loss input.")
    rare = targets >= RARE_THRESHOLD
    rows = []
    for region, mask in (("all", np.ones(len(targets), dtype=bool)), ("common", ~rare), ("rare", rare)):
        if not mask.any():
            continue
        mass = float(weights[mask].sum())
        weighted_sum = float(np.sum(weights[mask] * np.square(errors[mask])))
        rows.append({"region": region, "count": int(mask.sum()),
                     "mae": float(np.abs(errors[mask]).mean()),
                     "mse": float(np.square(errors[mask]).mean()),
                     "weighted_mse": weighted_sum / mass if mass else None,
                     "weight_mass_fraction": mass / float(weights.sum()),
                     "weighted_loss_contribution": weighted_sum / len(targets)})
    return rows


class EpochMetrics(keras.callbacks.Callback):
    """Inference-only observations; does not modify logs, weights, RNG or stopping."""
    def __init__(self, output, datasets, batch_size):
        super().__init__()
        self.output, self.datasets, self.batch_size = Path(output), datasets, batch_size
        self.rows_by_epoch = {}

    def on_epoch_end(self, epoch, logs=None):
        rows = []
        for split, features, targets, weights in self.datasets:
            predictions = predict_in_batches(self.model, features, self.batch_size)
            rows.extend(dict(epoch=epoch + 1, split=split, **row)
                        for row in loss_rows(targets, predictions, weights))
        self.rows_by_epoch[epoch + 1] = rows
        with self.output.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            if epoch == 0:
                writer.writeheader()
            writer.writerows(rows)


def save_profile(path, profile):
    np.savez_compressed(path, training_targets=profile.training_targets,
                        sample_weights=profile.sample_weights, bandwidth=profile.bandwidth,
                        maximum_density=profile.maximum_density,
                        query_chunk_size=profile.query_chunk_size,
                        reference_chunk_size=profile.reference_chunk_size)


class CandidateCapture:
    def __init__(self, directory, targets, batch_size):
        self.directory, self.targets, self.batch_size = Path(directory), targets, batch_size
        self.predictions = np.full((len(targets), 2), np.nan)
        self.qualities = np.full_like(self.predictions, np.nan)
        self.fold_ids = np.zeros(len(targets), dtype=int)
        self.epochs = {1: [], 2: []}
        self.callbacks, self.epoch_summary, self.best_losses = {}, [], []

    def epoch_callback(self, number, fold, x, y, weights, vx, vy, validation_weights):
        directory = self.directory / f"fold_{fold}" / f"expert_{number}"
        directory.mkdir(parents=True, exist_ok=False)
        callback = EpochMetrics(directory / "epoch_losses.csv",
                                [("training", x, y, weights),
                                 ("validation", vx, vy, validation_weights)], self.batch_size)
        np.save(directory / "diagnostic_validation_weights.npy", validation_weights)
        self.callbacks[number, fold] = callback
        return callback

    def save_fold(self, number, fold, expert, profile, training, validation,
                  weights, predictions, quality, best_epoch):
        directory = self.directory / f"fold_{fold}" / f"expert_{number}"
        # Called before select_experts decides whether to reject this candidate.
        expert.save(directory / "expert.keras")
        save_profile(directory / "density.npz", profile)
        np.savez_compressed(directory / "samples.npz", training_indices=training,
                            validation_indices=validation, targets=self.targets.ravel(),
                            training_weights=weights, predictions=predictions, trust=quality)
        self.predictions[validation, number - 1] = predictions[validation]
        self.qualities[validation, number - 1] = quality[validation]
        self.fold_ids[validation] = fold
        self.epochs[number].append(best_epoch)
        callback = self.callbacks.pop((number, fold))
        self.epoch_summary.append({"expert": number, "fold": fold, "best_epoch": best_epoch,
                                   "epochs_run": len(callback.rows_by_epoch)})
        self.best_losses.extend(dict(expert=number, fold=fold, **row)
                                for row in callback.rows_by_epoch[best_epoch])
        (directory / "selection.json").write_text(json.dumps(self.epoch_summary[-1], indent=2) + "\n")


def print_table(title, frame):
    print(f"\n{title}")
    print(frame.to_string(index=False, na_rep="N/A", float_format="{:.6f}".format), flush=True)


def comparison_rows(targets, predictions, trust, training_weights=None, original=None):
    targets = np.asarray(targets).ravel()
    mixture = quality_mixture(predictions, trust).ravel()
    weights = trust / trust.sum(axis=1, keepdims=True)
    errors = np.abs(predictions - targets[:, None])
    rows = pd.DataFrame({"Index": np.arange(len(targets)), "Target": targets,
                         "Expert 1": predictions[:, 0], "Expert 2": predictions[:, 1],
                         "Trust 1": trust[:, 0], "Trust 2": trust[:, 1],
                         "Weight 1": weights[:, 0], "Weight 2": weights[:, 1],
                         "Pair prediction": mixture, "Error 1": errors[:, 0],
                         "Error 2": errors[:, 1], "E2 benefit": errors[:, 0] - errors[:, 1],
                         "Pair error": np.abs(mixture - targets),
                         "Pair signed error": mixture - targets})
    if training_weights is not None:
        rows["E2 train weight"] = training_weights
    if original is not None:
        rows["Original final"] = np.asarray(original).ravel()
        rows["Original error"] = np.abs(rows["Original final"] - targets)
    return rows


def report_comparison(title, rows, top_n, directory, filename):
    rows.to_csv(directory / filename, index=False)
    metrics = {name: regression_metrics(rows.Target, rows[column]) for name, column in
               (("Expert 1", "Expert 1"), ("Expert 2", "Expert 2"), ("Pair KDE", "Pair prediction"))}
    print_table(f"{title} metrics", pd.DataFrame(metrics).rename_axis("Metric").reset_index())
    changes = []
    for region, mask in (("common", rows.Target < RARE_THRESHOLD), ("rare", rows.Target >= RARE_THRESHOLD)):
        selected = rows.loc[mask]
        changes.append({"Region": region, "Count": len(selected),
                        "E2 improved": int((selected["E2 benefit"] > 0).sum()),
                        "E2 worsened": int((selected["E2 benefit"] < 0).sum()),
                        "E2 unchanged": int((selected["E2 benefit"] == 0).sum())})
    print_table(f"{title} expert 1 -> 2", pd.DataFrame(changes))
    rankings = [("expert 1", "Error 1"), ("diagnostic pair", "Pair error")]
    if "Original error" in rows:
        rankings.insert(0, ("original final", "Original error"))
    columns = ["Index", "Target", "Expert 1", "Expert 2", "Trust 1", "Trust 2", "Weight 1",
               "Weight 2", "Pair prediction", "Error 1", "Error 2", "E2 benefit", "Pair error"]
    columns += [c for c in ("Original final", "E2 train weight") if c in rows]
    for label, error in rankings:
        selected = rows.loc[rows.Target >= RARE_THRESHOLD].sort_values(error, ascending=False, kind="stable").head(top_n)
        print_table(f"{title}: top {len(selected)} rare errors ranked by {label}", selected[columns])


def replay_settings(settings, metadata):
    # Use archive hyperparameters, not potentially edited runner training controls.
    original = metadata["settings"]
    return replace(settings, **{key: original[key] for key in REPLAY_FIELDS},
                   maximum_experts=2, capture_second_expert=False)


def _capture(settings, training, testing, original, metadata, directory):
    settings = replay_settings(settings, metadata)
    features, targets = training
    seed = metadata["seed"]
    print(f"Loaded median seed {seed}, {len(original.experts)} accepted experts")
    print("Diagnostic capture: expert 1/2 folds + separate full-training expert 2")
    print(f"Artifacts: {directory}")
    print("Trust = KDE quality; weights = normalized pair trust; benefit = |E1-y| - |E2-y|.")
    print("Indices: zero-based; training = original pooled refit order. Router: N/A for diagnostic pair.")
    print("Validation weighted losses: diagnostic E1-error weights; stopping: original unweighted validation MSE.")
    first = predict_in_batches(original.experts[0], features, settings.prediction_batch_size).ravel()
    folds = [ValidationFold(train, val, np.empty((len(features), 0)), np.empty((len(features), 0)))
             for train, val in KFold(n_splits=settings.fold_count, shuffle=True, random_state=seed).split(features)]
    capture = CandidateCapture(directory, targets, settings.prediction_batch_size)
    _, history = select_experts(features, targets, folds, seed, settings, capture=capture)
    if len(capture.epochs[2]) != settings.fold_count:
        raise RuntimeError("Expert 2 was not evaluated in every fold; cannot select its refit epoch.")
    if not np.all(np.isfinite(capture.predictions)) or not np.all(np.isfinite(capture.qualities)):
        raise RuntimeError("Incomplete out-of-fold diagnostic predictions.")
    del folds
    print_table("Captured fold epochs", pd.DataFrame(capture.epoch_summary))
    print_table("Restored-best epoch losses", pd.DataFrame(capture.best_losses))
    pd.DataFrame(capture.best_losses).to_csv(directory / "best_epoch_losses.csv", index=False)
    validation = []
    for candidate in history:
        old = next((row for row in metadata["validation_history"]
                    if row["expert_number"] == candidate["expert_number"]), None)
        score = candidate["validation_mse"]
        validation.append({"Expert": candidate["expert_number"], "Replay prefix MSE": score,
                           "Original prefix MSE": old["validation_mse"] if old else None,
                           "Replay accepted": candidate["accepted"],
                           "Relative gain": candidate["relative_improvement"],
                           "Replay matches": bool(np.isclose(score, old["validation_mse"], rtol=1e-4, atol=1e-6)) if old else None})
    print_table("Validation selection (acceptance rule unchanged)", pd.DataFrame(validation))
    oof = comparison_rows(targets, capture.predictions, capture.qualities)
    oof.insert(1, "Fold", capture.fold_ids)
    report_comparison("Out-of-fold validation", oof, settings.diagnostic_top_samples, directory, "oof_predictions.csv")
    refit_epochs = max(1, int(np.round(np.mean(capture.epochs[2]))))
    weights = error_weights(targets, first)
    print(f"\nDiagnostic expert 2: weighted KDE; refit epochs={refit_epochs}", flush=True)
    profile = build_density_profile(targets, weights, settings)
    keras.utils.set_random_seed(seed + 2000)
    second = build_expert(2, features.shape[1], settings)
    refit_callback = EpochMetrics(directory / "refit_epoch_losses.csv",
                                 [("training", features, targets, weights)], settings.prediction_batch_size)
    second.fit(features, targets, sample_weight=weights, epochs=refit_epochs,
               batch_size=settings.training_batch_size, shuffle=False, verbose=0, callbacks=[refit_callback])
    second.trainable = False
    second.save(directory / "diagnostic_expert_2.keras")
    save_profile(directory / "diagnostic_density_2.npz", profile)
    # E1 is never fit. Store its exact source archive beside the supplementary E2.
    after = predict_in_batches(original.experts[0], features, settings.prediction_batch_size).ravel()
    np.testing.assert_array_equal(first, after)
    for name, split in (("Training refit", training), ("Test", testing)):
        x, y = split
        p1 = first if name == "Training refit" else predict_in_batches(original.experts[0], x, settings.prediction_batch_size).ravel()
        p2 = predict_in_batches(second, x, settings.prediction_batch_size).ravel()
        predictions = np.column_stack((p1, p2))
        trust = np.column_stack((original.density_profiles[0].quality(p1), profile.quality(p2)))
        original_final = p1 if len(original.experts) == 1 else original.predict(x).ravel()
        rows = comparison_rows(y, predictions, trust,
                               weights if name == "Training refit" else None, original_final)
        report_comparison(name, rows, settings.diagnostic_top_samples, directory,
                          "training_predictions.csv" if name == "Training refit" else "test_predictions.csv")
        if name == "Training refit":
            weighted = [dict(expert=number, **row) for number, prediction in ((1, p1), (2, p2))
                        for row in loss_rows(y, prediction, weights)]
            print_table("Full-training losses under the SAME expert-2 sample weights", pd.DataFrame(weighted))
            np.savez_compressed(directory / "refit_training_weights.npz", targets=y.ravel(), weights=weights)
    summary = {"seed": seed, "refit_epochs": refit_epochs, "validation_history": history,
               "validation_comparison": validation, "settings": {key: getattr(settings, key) for key in REPLAY_FIELDS},
               "original_expert_1_frozen": True, "diagnostic_only": True,
               "refit_initialization_seed": seed + 2000}
    (directory / "diagnostic.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nGradient collisions: not measured")
    print("Original expert 1 predictions: unchanged")
    return original


def run_diagnostic_capture(settings, training, testing, preprocessing):
    archive = settings.model_directory / "median.zip"
    original, metadata = SequentialEnsemble.load(archive)
    if metadata["preprocessing"] != preprocessing:
        raise ValueError("Diagnostic data schema differs from the saved median.")
    if not np.array_equal(original.density_profiles[0].training_targets, training[1].ravel()):
        raise ValueError("Diagnostic training targets/order differ from the saved median.")
    # Validate hyperparameters before creating outputs or entering any fit path.
    replay_settings(settings, metadata)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = settings.experiment_directory / "diagnostics" / settings.run_name / f"median_{metadata['seed']}_{stamp}"
    report = settings.result_path.parent / f"{settings.run_name}_expert_1_vs_2.txt"
    if directory.resolve().is_relative_to(settings.model_directory.resolve()) or report.resolve().is_relative_to(settings.model_directory.resolve()):
        raise ValueError("Diagnostic outputs must be outside the original model directory.")
    source_paths = list(settings.model_directory.glob("*.zip")) + list(Path(settings.data_directory).glob("*.csv"))
    if settings.result_path.exists():
        source_paths.append(settings.result_path)
        saved = json.loads(settings.result_path.read_text(encoding="utf-8"))
        if saved["median_seed"] != metadata["seed"]:
            raise ValueError("Saved results and median archive disagree on representative seed.")
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    directory.mkdir(parents=True, exist_ok=False)
    report.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, directory / "original_median.zip")
    (directory / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    with report.open("w", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(Tee(sys.stdout, stream)), redirect_stderr(Tee(sys.stderr, stream)):
            print("Status: RUNNING", flush=True)
            try:
                result = _capture(settings, training, testing, original, metadata, directory)
            except BaseException:
                print("\nStatus: FAILED / INTERRUPTED", flush=True)
                traceback.print_exc()
                raise
            finally:
                for path, digest in hashes.items():
                    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                        raise RuntimeError(f"Original artifact changed during diagnostics: {path}")
                print("Original archives, result JSON and input CSVs: unchanged", flush=True)
            print(f"Output: {report}")
            print("Status: COMPLETE", flush=True)
    return result
