"""Run November 30's direct sequential weighted-KDE experiment on SEP-E."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sep_e_experiment import load_dataset, run_experiment
from sep_e_settings import ExperimentSettings


def create_settings():
    return ExperimentSettings(
        run_name="sep_e_sequential_weighted_kde",
        dataset="sep_e",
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
        load_saved_model=True,
        capture_second_expert=True,  # Run button: replay median folds + diagnostic E2 refit.
        diagnostic_top_samples=5,
        saved_evaluation_seeds=(),  # Use median.zip; no representative-seed reselection.
        top_error_samples=5,
        show_visualizations=False,
    )


if __name__ == "__main__":
    settings = create_settings()
    run_experiment(settings, *load_dataset(settings))
