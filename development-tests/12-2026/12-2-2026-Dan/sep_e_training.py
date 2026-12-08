"""Training-only fold selection, followed by a fresh fit on all training rows."""

import numpy as np
from sklearn.model_selection import StratifiedKFold
from tensorflow import keras

from sep_e_metrics import (bin_statistics, correction_metrics,
                           rare_mask, regression_metrics)
from sep_e_models import build_model, predict_in_batches
from sep_e_metrics import fit_discrepancy_profile, profile_weights, weight_summary


def train_model(features, targets, method, seed, settings):
    """Choose epochs using out-of-fold MSE; never receive test data here.

    Stratification uses the two target bins solely to ensure rare examples occur
    in every fold. Each fold fits its OWN training-only density profile.
    All methods use the same folds, initialization seeds, and sample order.
    """
    statistics = bin_statistics(targets)
    if min(statistics["common_count"], statistics["rare_count"]) < settings.fold_count:
        raise ValueError("Each bin needs at least fold_count examples for stratified validation.")
    splitter = StratifiedKFold(n_splits=settings.fold_count, shuffle=True, random_state=seed)
    full_oof = np.empty((len(targets), 1))
    general_oof = np.empty_like(full_oof)
    fold_records = []
    for fold_number, (training, validation) in enumerate(splitter.split(features, rare_mask(targets)), 1):
        keras.backend.clear_session()
        initialization_seed = seed + 1000 * fold_number
        keras.utils.set_random_seed(initialization_seed)
        fold_statistics = bin_statistics(targets[training])
        profile = fit_discrepancy_profile(targets[training], settings)
        weights = profile_weights(targets[training], profile)
        print(f"{method}, seed {seed}, fold {fold_number}/{settings.fold_count}: "
              f"common={fold_statistics['common_count']} ({fold_statistics['common_proportion']:.6f}), "
              f"rare={fold_statistics['rare_count']} ({fold_statistics['rare_proportion']:.6f})", flush=True)
        model = build_model(features.shape[1], method, initialization_seed, len(training), settings)
        stopping = keras.callbacks.EarlyStopping(monitor="val_mse", mode="min",
                                                 patience=settings.early_stopping_patience,
                                                 restore_best_weights=True)
        history = model.fit(
            features[training], targets[training], sample_weight=weights,
            validation_data=(features[validation], targets[validation]),
            epochs=settings.maximum_epochs, batch_size=settings.training_batch_size,
            callbacks=[stopping], shuffle=False, verbose=settings.verbose_fit,
        )
        losses = np.asarray(history.history["val_mse"])
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite fold validation MSE.")
        best_epoch = int(np.argmin(losses) + 1)
        full_oof[validation] = predict_in_batches(model, features[validation], settings.prediction_batch_size)
        general_oof[validation] = predict_in_batches(model, features[validation],
                                                      settings.prediction_batch_size, include_specialist=False)
        fold_records.append({"fold": fold_number, "initialization_seed": initialization_seed,
                             "bin_statistics": fold_statistics, "best_epoch": best_epoch,
                             "discrepancy_profile": {key: value for key, value in profile.items()
                                                     if key != "training_targets"},
                             "discrepancy_weights": weight_summary(targets[training], weights),
                             "epochs_run": len(losses), "best_validation_mse": float(losses.min()),
                             "history": {key: [float(value) for value in values]
                                         for key, values in history.history.items()}})
        print(f"Restored epoch {best_epoch}; validation MSE={losses.min():.6f}", flush=True)

    # Match the previous sequential experiments' mean-best-epoch refit convention.
    refit_epochs = max(1, int(np.round(np.mean([fold['best_epoch'] for fold in fold_records]))))
    keras.backend.clear_session()
    initialization_seed = seed + 9000
    keras.utils.set_random_seed(initialization_seed)
    model = build_model(features.shape[1], method, initialization_seed, len(features), settings)
    print(f"{method}, seed {seed}: refitting all {len(features)} training rows for {refit_epochs} epochs", flush=True)
    profile = fit_discrepancy_profile(targets, settings)
    weights = profile_weights(targets, profile)
    history = model.fit(features, targets, sample_weight=weights,
                        epochs=refit_epochs, batch_size=settings.training_batch_size,
                        shuffle=False, verbose=settings.verbose_fit)
    details = {
        "selection_metric": "validation_mse", "refit_epochs": refit_epochs,
        "refit_initialization_seed": initialization_seed, "bin_statistics": statistics,
        "discrepancy_profile": profile,
        "discrepancy_weights": weight_summary(targets, weights),
        "schedule_horizon_epochs": settings.maximum_epochs,
        "folds": fold_records,
        "refit_history": {key: [float(value) for value in values] for key, values in history.history.items()},
        "out_of_fold": {"full": regression_metrics(targets, full_oof),
                        "general": regression_metrics(targets, general_oof),
                        "corrections": correction_metrics(targets, full_oof, general_oof)},
    }
    return model, details
