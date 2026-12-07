"""Open this file in PyCharm and click Run. No arguments or special cwd needed."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sep_c_data import load_dataset
from sep_c_experiment import run_experiment
from sep_c_settings import ExperimentSettings


def create_settings():
    """All normal experiment controls live here, as in the sequential runners."""
    return ExperimentSettings(
        run_name="sep_c_more",
        seeds=(42, 43, 44, 45, 46),
        methods=("baseline", "decomposed", "more"),
        fold_count=5,
        maximum_epochs=500,
        early_stopping_patience=100,
        training_batch_size=32,
        prediction_batch_size=128,
        learning_rate=0.001,
        hidden_units=(18, 12, 8, 6),
        rank_fraction=0.1,
        peak_discrepancy_weight=1.0,
        # Reload median.zip instead of training; select its comparison method.
        load_saved_model=False,
        saved_method="more",
        show_visualizations=False,
        # Set to 2 for per-epoch Keras logs; 0 prints fold/seed summaries only.
        verbose_fit=0,
    )


if __name__ == "__main__":
    settings = create_settings()
    run_experiment(settings, *load_dataset(settings))
