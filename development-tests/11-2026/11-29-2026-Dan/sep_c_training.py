"""Select depth on held-out quality mixtures, then refit the accepted sequence."""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold
from tensorflow import keras

from sep_c_models import SequentialEnsemble, build_expert, build_router, predict_in_batches, router_inputs
from sep_c_kde import build_density_profile, error_weights, quality_mixture


@dataclass
class ValidationFold:
    training_indices: np.ndarray
    validation_indices: np.ndarray
    predictions: np.ndarray
    qualities: np.ndarray


def next_sample_weights(targets, predictions, qualities):
    if predictions.shape[1] == 0:
        return np.ones(len(targets), dtype="float64")
    return error_weights(targets, quality_mixture(predictions, qualities))


def router_targets(targets, predictions, qualities, prefix_size):
    """1 iff ANY longer quality-weighted prefix strictly improves squared error."""
    if not 1 <= prefix_size < predictions.shape[1]:
        raise ValueError("Router requires a current prefix and at least one later expert.")
    current = quality_mixture(predictions[:, :prefix_size], qualities[:, :prefix_size]).ravel()
    targets = np.asarray(targets, dtype="float64").ravel()
    current_error = np.square(targets - current)
    best_future_error = np.full(len(targets), np.inf)
    for size in range(prefix_size + 1, predictions.shape[1] + 1):
        future = quality_mixture(predictions[:, :size], qualities[:, :size]).ravel()
        best_future_error = np.minimum(best_future_error, np.square(targets - future))
    return (best_future_error < current_error).astype("float32")


def router_weights(labels, settings):
    if not settings.balance_router_classes:
        return None
    counts = np.bincount(labels.astype(int), minlength=2)
    if min(counts) == 0:
        return None
    return (len(labels) / (2 * counts[labels.astype(int)])).astype("float32")


def fit_for_validation(model, features, targets, weights, validation_data, settings, extra_callbacks=()):
    stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=settings.early_stopping_patience,
        mode="min", restore_best_weights=True,
    )
    history = model.fit(
        features, targets, sample_weight=weights, validation_data=validation_data,
        epochs=settings.maximum_epochs, batch_size=settings.training_batch_size,
        callbacks=[stopping, *extra_callbacks], shuffle=False, verbose=0,
    )
    losses = np.asarray(history.history["val_loss"])
    if not np.isfinite(losses).all():
        raise ValueError(f"Nonfinite validation loss while fitting {model.name}.")
    best_epoch = int(np.argmin(losses) + 1)
    reason = "early stopping" if stopping.stopped_epoch > 0 else "epoch limit"
    print(f"{model.name}: {reason} at epoch {len(losses)}; "
          f"restored best epoch {best_epoch}, validation loss {losses[best_epoch - 1]:.6f}")
    return best_epoch


def select_experts(features, targets, folds, seed, settings, capture=None):
    selected_epochs, history = [], []
    previous_score = None
    for number in range(1, settings.maximum_experts + 1):
        fold_epochs, candidate_states, profile_details = [], [], []
        validation_predictions = np.empty(len(targets), dtype="float64")
        for fold_number, fold in enumerate(folds, 1):
            training, validation = fold.training_indices, fold.validation_indices
            weights = next_sample_weights(targets[training], fold.predictions[training],
                                          fold.qualities[training])
            # Both expert fitting and KDE reference data use training rows only.
            print(f"Expert {number}, fold {fold_number}/{len(folds)}: building weighted KDE", flush=True)
            profile = build_density_profile(targets[training], weights, settings)
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed + number * (len(folds) + 1) + fold_number)
            expert = build_expert(number, features.shape[1], settings)
            extra_callbacks = ()
            if capture is not None:
                # Validation weights are diagnostic only; early stopping stays unweighted.
                validation_weights = next_sample_weights(
                    targets[validation], fold.predictions[validation], fold.qualities[validation])
                extra_callbacks = (capture.epoch_callback(
                    number, fold_number, features[training], targets[training], weights,
                    features[validation], targets[validation], validation_weights),)
            fold_epochs.append(fit_for_validation(
                expert, features[training], targets[training], weights,
                (features[validation], targets[validation]), settings, extra_callbacks,
            ))
            predictions = predict_in_batches(expert, features, settings.prediction_batch_size).ravel()
            quality = profile.quality(predictions)
            if capture is not None:
                capture.save_fold(number, fold_number, expert, profile, training, validation,
                                  weights, predictions, quality, fold_epochs[-1])
            candidate_predictions = np.column_stack((fold.predictions, predictions))
            candidate_qualities = np.column_stack((fold.qualities, quality))
            candidate_states.append((candidate_predictions, candidate_qualities))
            validation_predictions[validation] = quality_mixture(
                candidate_predictions[validation], candidate_qualities[validation],
            ).ravel()
            profile_details.append({"training_rows": len(training), "weight_sum": float(weights.sum()),
                                    "bandwidth": profile.bandwidth,
                                    "maximum_density": profile.maximum_density})
        score = float(np.mean(np.square(targets.ravel().astype("float64") - validation_predictions)))
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite validation ensemble MSE for expert {number}.")
        accepted = previous_score is None or (
            previous_score > 0 and score <= previous_score * (1 - settings.minimum_relative_improvement)
        )
        improvement = None if previous_score in (None, 0) else (previous_score - score) / previous_score
        history.append({"expert_number": number, "validation_mse": score, "accepted": accepted,
                        "relative_improvement": improvement, "fold_profiles": profile_details})
        print(f"Expert {number}: quality-weighted validation MSE {score:.6f}, accepted={accepted}", flush=True)
        if not accepted:
            print(f"Stopping and rejecting expert {number}: gain was below "
                  f"{settings.minimum_relative_improvement:.1%} (or validation MSE worsened).")
            break
        selected_epochs.append(max(1, int(np.round(np.mean(fold_epochs)))))
        previous_score = score
        for fold, (predictions, qualities) in zip(folds, candidate_states):
            fold.predictions, fold.qualities = predictions, qualities
        if score == 0:
            print("Stopping ensemble growth: validation MSE is zero.")
            break
    else:
        print(f"Stopping ensemble growth: reached {settings.maximum_experts} experts.")
    return selected_epochs, history


def select_router_epochs(features, targets, folds, number, seed, settings):
    epochs = []
    for fold_number, fold in enumerate(folds, 1):
        training, validation = fold.training_indices, fold.validation_indices
        inputs = router_inputs(features, fold.predictions[:, :number], fold.qualities[:, :number])
        labels = router_targets(targets, fold.predictions, fold.qualities, number)
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed + number * (len(folds) + 1) + fold_number)
        router = build_router(number, inputs.shape[1], settings)
        print(f"Router {number}: epoch-selection fold {fold_number}/{len(folds)}", flush=True)
        epochs.append(fit_for_validation(
            router, inputs[training], labels[training], router_weights(labels[training], settings),
            (inputs[validation], labels[validation]), settings,
        ))
    return max(1, int(np.round(np.mean(epochs))))


def train_ensemble(features, targets, seed, settings):
    features = np.asarray(features, dtype="float32")
    targets = np.asarray(targets, dtype="float32").reshape(-1, 1)
    if (features.ndim != 2 or len(features) != len(targets)
            or not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets))):
        raise ValueError("Training features and targets must be aligned and finite.")
    splitter = KFold(n_splits=settings.fold_count, shuffle=True, random_state=seed)
    folds = [ValidationFold(training, validation, np.empty((len(features), 0)),
                            np.empty((len(features), 0)))
             for training, validation in splitter.split(features)]
    epochs, history = select_experts(features, targets, folds, seed, settings)
    router_epochs = [select_router_epochs(features, targets, folds, number, seed, settings)
                     for number in range(1, len(epochs))]
    del folds
    keras.backend.clear_session()
    experts, profiles = [], []
    predictions = np.empty((len(features), 0))
    qualities = np.empty((len(features), 0))
    for number, epoch_count in enumerate(epochs, 1):
        weights = next_sample_weights(targets, predictions, qualities)
        print(f"Expert {number}: rebuilding weighted KDE on all training rows", flush=True)
        profile = build_density_profile(targets, weights, settings)
        keras.utils.set_random_seed(seed + 1000 * number)
        expert = build_expert(number, features.shape[1], settings)
        print(f"Expert {number}: fitting all training rows for {epoch_count} epochs", flush=True)
        expert.fit(features, targets, sample_weight=weights, epochs=epoch_count,
                   batch_size=settings.training_batch_size, shuffle=False, verbose=0)
        expert.trainable = False
        experts.append(expert)
        profiles.append(profile)
        output = predict_in_batches(expert, features, settings.prediction_batch_size).ravel()
        predictions = np.column_stack((predictions, output))
        qualities = np.column_stack((qualities, profile.quality(output)))
    routers, router_label_counts = [], []
    for number, epoch_count in enumerate(router_epochs, 1):
        inputs = router_inputs(features, predictions[:, :number], qualities[:, :number])
        labels = router_targets(targets, predictions, qualities, number)
        keras.utils.set_random_seed(seed + 1000 * number)
        router = build_router(number, inputs.shape[1], settings)
        print(f"Router {number}: fitting {epoch_count} epochs; continue labels {int(labels.sum())}/{len(labels)}", flush=True)
        router.fit(inputs, labels, sample_weight=router_weights(labels, settings), epochs=epoch_count,
                   batch_size=settings.training_batch_size, shuffle=False, verbose=0)
        router.trainable = False
        routers.append(router)
        router_label_counts.append({"continue": int(labels.sum()), "stop": int(len(labels) - labels.sum())})
    return SequentialEnsemble(experts, profiles, routers, settings.prediction_batch_size, settings.router_threshold), {
        "expert_epochs": epochs, "validation_history": history,
        "router_epochs": router_epochs, "router_label_counts": router_label_counts,
        "selection_metric": "quality_weighted_validation_mse",
    }
