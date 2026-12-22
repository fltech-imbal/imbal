"""NLL experts followed by a density/uncertainty gate with ensemble MSE + PCC.

The weighted loss follows October's regression-gate both-experts-PCC script,
but is applied to the final mixture here. Existing experiment modules are reused
without changing their functions or module globals.
"""

import gc
import json
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from tensorflow import keras

from sep_c_experiment import (
    RARE_THRESHOLD, load_saved_ensemble, load_sep_c_dataset, report_split,
    save_experiment,
)
from sep_c_models import build_cached_gate_trainer, build_density_profile, build_ensemble, build_gate
from sep_c_settings import EXPERIMENT_DIRECTORY, ExperimentSettings
from sep_c_training import (
    ExpertPredictionCache, GateAOREEarlyStopping, compute_sample_densities,
    create_prediction_cache, pack_expert_targets, reciprocal_weights,
    set_global_determinism, train_experts,
)

PCC_EPSILON = 1e-7


@dataclass(frozen=True)
class EnsemblePCCSettings(ExperimentSettings):
    pcc_weight: float = 2.0

    def __post_init__(self):
        super().__post_init__()
        if not self.regression_gate or not self.use_density:
            raise ValueError("Ensemble PCC requires a density/uncertainty regression gate.")
        if not np.isfinite(self.pcc_weight) or self.pcc_weight < 0:
            raise ValueError("pcc_weight must be finite and nonnegative.")


@keras.utils.register_keras_serializable(package="DecemberSEPCEnsemblePCC")
class EnsembleMSEPCCLoss(keras.losses.Loss):
    """October's weighted MSE + lambda * (1 - PCC), on ensemble predictions.

Targets contain [target, reciprocal_importance_weight]. Weights are normalized
within each batch and used inside BOTH terms, not passed as Keras sample_weight.
Undefined PCC (including a singleton batch) contributes no correlation penalty.
"""

    def __init__(self, pcc_weight=2.0, name="ensemble_mse_pcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.pcc_weight = float(pcc_weight)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        target = tf.reshape(y_true[:, 0], [-1])
        weights = tf.reshape(y_true[:, 1], [-1])
        prediction = tf.reshape(tf.cast(y_pred, tf.float32), [-1])

        weights = tf.maximum(weights, 0.0)
        total_weight = tf.maximum(tf.reduce_sum(weights), PCC_EPSILON)
        normalized_weights = weights / total_weight
        mse = tf.reduce_sum(normalized_weights * tf.square(target - prediction))

        target_mean = tf.reduce_sum(normalized_weights * target)
        prediction_mean = tf.reduce_sum(normalized_weights * prediction)
        centered_target = target - target_mean
        centered_prediction = prediction - prediction_mean
        covariance = tf.reduce_sum(normalized_weights * centered_target * centered_prediction)
        target_variance = tf.reduce_sum(normalized_weights * tf.square(centered_target))
        prediction_variance = tf.reduce_sum(normalized_weights * tf.square(centered_prediction))
        denominator = tf.sqrt(tf.maximum(target_variance * prediction_variance, PCC_EPSILON))
        pcc = tf.clip_by_value(covariance / denominator, -1.0, 1.0)
        valid = tf.logical_and(target_variance > PCC_EPSILON,
                               prediction_variance > PCC_EPSILON)
        penalty = tf.where(valid, 1.0 - pcc, 0.0)
        return mse + self.pcc_weight * penalty

    def get_config(self):
        return {**super().get_config(), "pcc_weight": self.pcc_weight}


def build_pcc_gate_trainer(gate, input_count, settings):
    # This graph contains only the gate and cached inputs, so neither expert
    # can receive gradients. Recompile before fitting with the new objective.
    trainer = build_cached_gate_trainer(gate, input_count, settings)
    trainer.compile(optimizer=keras.optimizers.Adam(settings.learning_rate),
                    loss=EnsembleMSEPCCLoss(settings.pcc_weight))
    return trainer


def fit_pcc_gate(gate, features, targets, cache, indices, alpha, epochs,
                 densities, settings, callbacks=None):
    trainer = build_pcc_gate_trainer(gate, features.shape[1], settings)
    weights = reciprocal_weights(densities, alpha)
    # SEP-C stores rare rows last. With batch-normalized MSE/PCC, ordered
    # batches cancel their larger importance relative to common-only batches.
    # Explicit tf.data reshuffling avoids repeated array-adapter permutations
    # under a fixed TensorFlow seed. Keep inputs, targets, and weights together.
    packed_targets = pack_expert_targets(targets[indices], weights)
    batches = tf.data.Dataset.from_tensor_slices((
        cache.training_inputs(features, indices, settings), packed_targets,
    )).shuffle(len(packed_targets), seed=settings.seed, reshuffle_each_iteration=True)
    batches = batches.batch(settings.training_batch_size)
    trainer.fit(batches, epochs=epochs, callbacks=callbacks or [], verbose=0)


def select_and_train_pcc_gate(features, targets, region_labels, cache, settings):
    """Keep the baseline's folds, alpha search, AORE stopping, and final refit."""
    labels = np.asarray(region_labels).reshape(-1).astype("int32")
    if np.min(np.bincount(labels, minlength=2)) < settings.fold_count:
        raise ValueError("Each region needs at least one validation row per fold.")
    splitter = StratifiedKFold(
        n_splits=settings.fold_count, shuffle=True, random_state=settings.seed
    )
    folds = [
        (training, validation, compute_sample_densities(targets[training]))
        for training, validation in splitter.split(features, labels)
    ]
    best_aore, best_alpha, best_epoch_count = np.inf, None, None
    for alpha in settings.alpha_candidates:
        fold_aores, fold_epochs = [], []
        for fold_number, (training, validation, densities) in enumerate(folds, start=1):
            keras.backend.clear_session()
            set_global_determinism(settings.seed + 100 + fold_number)
            gate = build_gate(features.shape[1], settings)
            validation_cache = ExpertPredictionCache(
                cache.predictions[validation], cache.quality[validation]
            )
            stopping = GateAOREEarlyStopping(
                gate, features[validation], targets[validation], labels[validation],
                validation_cache, settings,
            )
            print(f"MSE+PCC gate: alpha={alpha}, fold {fold_number}/{settings.fold_count}")
            fit_pcc_gate(gate, features, targets, cache, training, alpha,
                         settings.maximum_epochs, densities, settings, [stopping])
            print(f"  fold best AORE={stopping.best_aore:.6f}, epoch={stopping.best_epoch}")
            fold_aores.append(stopping.best_aore)
            fold_epochs.append(stopping.best_epoch)
            del gate, stopping, validation_cache
            gc.collect()
        mean_aore = float(np.mean(fold_aores))
        epoch_count = max(1, int(np.round(np.mean(fold_epochs))))
        print(f"  alpha={alpha}: mean AORE={mean_aore:.6f}, epochs={epoch_count}")
        if mean_aore < best_aore:
            best_aore, best_alpha, best_epoch_count = mean_aore, alpha, epoch_count
    if best_epoch_count is None:
        raise ValueError("No finite gate validation result was found.")
    keras.backend.clear_session()
    set_global_determinism(settings.seed + 3000)
    gate = build_gate(features.shape[1], settings)
    fit_pcc_gate(gate, features, targets, cache, slice(None), best_alpha,
                 best_epoch_count, compute_sample_densities(targets), settings)
    print(f"MSE+PCC gate: selected alpha={best_alpha}, epochs={best_epoch_count}")
    return gate


def training_objective(settings):
    return {"expert_loss": "laplace_nll", "experts_frozen_during_gate_training": True,
            "gate_loss": "weighted_mse_plus_pcc", "pcc_weight": settings.pcc_weight,
            "pcc_epsilon": PCC_EPSILON, "gate_selection_metric": "aore",
            "gate_shuffle": True}


def run_experiment(settings):
    set_global_determinism(settings.seed)
    training_features, training_targets, testing_features, testing_targets = load_sep_c_dataset(settings.data_directory)
    regions = (training_targets.reshape(-1) >= RARE_THRESHOLD).astype("int32")
    print(f"Experiment: {settings.run_name}")
    print("Experts: Laplace NLL, then frozen; quality: density * inverse uncertainty")
    print(f"Gate: weighted ensemble MSE + {settings.pcc_weight:g} * (1 - weighted PCC)")
    print("Reciprocal sample weights enter both gate-loss terms; gate batches shuffle each epoch.")
    print("Selection uses validation AORE.")
    objective = training_objective(settings)
    objective_path = settings.model_directory / "training_objective.json"

    if settings.load_saved_model:
        if not objective_path.is_file() or json.loads(objective_path.read_text(encoding="utf-8")) != objective:
            raise ValueError("Saved training objective does not match this ensemble-PCC experiment.")
        ensemble, common_expert, rare_expert, gate, profiles = load_saved_ensemble(settings)
    else:
        profiles = [build_density_profile(training_targets[regions == region], settings) for region in (0, 1)]
        # Reuse the existing NLL expert training, including its sample importance
        # weights. Ensemble quality is not an additional factor in expert NLL.
        common_expert, rare_expert = train_experts(training_features, training_targets, regions, settings)
        if common_expert.trainable or rare_expert.trainable:
            raise RuntimeError("Experts must be frozen before training the regression gate.")
        cache = create_prediction_cache(common_expert, rare_expert, training_features, profiles, settings)
        gate = select_and_train_pcc_gate(training_features, training_targets, regions, cache, settings)
        ensemble = build_ensemble(common_expert, rare_expert, gate, profiles, settings)
        save_experiment(ensemble, common_expert, rare_expert, gate, settings)
        objective_path.write_text(json.dumps(objective, indent=2) + "\n", encoding="utf-8")

    training_cache = create_prediction_cache(common_expert, rare_expert, training_features, profiles, settings)
    testing_cache = create_prediction_cache(common_expert, rare_expert, testing_features, profiles, settings)
    training_metrics, training_predictions = report_split("Training", gate, training_features, training_targets, training_cache, settings)
    testing_metrics, testing_predictions = report_split("Test", gate, testing_features, testing_targets, testing_cache, settings)
    for metrics, targets, predictions in (
        (training_metrics, training_targets, training_predictions),
        (testing_metrics, testing_targets, testing_predictions),
    ):
        targets, predictions = targets.reshape(-1), predictions.reshape(-1)
        metrics["mse"] = float(np.mean(np.square(targets - predictions)))
        metrics["pcc"] = (float(np.corrcoef(targets, predictions)[0, 1])
                          if np.var(targets) > 0 and np.var(predictions) > 0 else None)
    results_directory = EXPERIMENT_DIRECTORY / "saved_results"
    results_directory.mkdir(parents=True, exist_ok=True)
    result_path = results_directory / f"{settings.run_name}.json"
    result_path.write_text(json.dumps({
        "run_name": settings.run_name, "quality_mode": settings.quality_mode,
        "gate_type": "regression", **objective, "seed": settings.seed,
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
