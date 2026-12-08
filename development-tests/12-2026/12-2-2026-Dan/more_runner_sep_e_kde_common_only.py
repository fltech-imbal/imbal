"""Open in PyCharm and Run: SEP_E MORE with kde_common_only discrepancy."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sep_e_data import load_dataset
from sep_e_experiment import run_experiment
from sep_e_settings import ExperimentSettings


def create_settings():
    return ExperimentSettings(
        run_name="sep_e_more_kde_common_only",
        dataset="sep_e",
        discrepancy_mode="kde_common_only",
        seeds=(42, 43, 44, 45, 46),
        methods=("more",),  # Optionally add "baseline" and "decomposed" controls.
        fold_count=5,
        maximum_epochs=500,
        early_stopping_patience=100,
        training_batch_size=32,
        prediction_batch_size=128,
        learning_rate=0.001,
        hidden_units=(18, 12, 8, 6),
        rank_fraction=0.1,
        peak_discrepancy_weight=1.0,
        kde_bandwidth=None,  # Automatic bandwidth from each training subset only.
        kde_minimum_bandwidth=0.05,
        top_error_samples=5,
        load_saved_model=False,  # True regenerates tables from this run's median.
        saved_method="more",
        show_visualizations=False,
        verbose_fit=0,
    )


if __name__ == "__main__":
    settings = create_settings()
    run_experiment(settings, *load_dataset(settings))
