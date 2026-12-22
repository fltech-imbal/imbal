"""SEP-C regression gate: density + uncertainty with ensemble MSE + PCC.

Experts use the existing Laplace NLL and are frozen before gate training.
Reciprocal sample weights apply inside both ensemble MSE and PCC terms.

Open this file in PyCharm and press Run using the project's .venv interpreter.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sep_c_ensemble_pcc import EnsemblePCCSettings, run_experiment
from sep_c_settings import DATA_DIRECTORY as DEFAULT_DATA_DIRECTORY

DATA_DIRECTORY = DEFAULT_DATA_DIRECTORY
LOAD_SAVED_MODEL = False
SAVED_MODEL_DIRECTORY = None
MODEL_RUN_NAME = "sep_c_regression_gate_density_uncertainty_ensemble_pcc"
SEED = 42
PCC_WEIGHT = 2.0  # Same MSE + 2 * (1 - PCC) convention as the old regression scripts.

REGRESSION_GATE = True
QUALITY_MODE = "density_uncertainty"
MAXIMUM_EPOCHS = 500
EARLY_STOPPING_PATIENCE = 100
TRAINING_BATCH_SIZE = 32
FOLD_COUNT = 5
LEARNING_RATE = 0.001
ALPHA_CANDIDATES = (0.2, 0.6, 1.0)
RARE_CLASS_WEIGHT_CANDIDATES = tuple(float(value) for value in range(1, 4))
SHOW_VISUALIZATIONS = False


def create_settings(seed=SEED):
    return EnsemblePCCSettings(
        run_name=MODEL_RUN_NAME, regression_gate=REGRESSION_GATE, quality_mode=QUALITY_MODE,
        seed=seed, data_directory=DATA_DIRECTORY, load_saved_model=LOAD_SAVED_MODEL,
        saved_model_directory=SAVED_MODEL_DIRECTORY, maximum_epochs=MAXIMUM_EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE, training_batch_size=TRAINING_BATCH_SIZE,
        fold_count=FOLD_COUNT, learning_rate=LEARNING_RATE, alpha_candidates=ALPHA_CANDIDATES,
        rare_class_weight_candidates=RARE_CLASS_WEIGHT_CANDIDATES,
        show_visualizations=SHOW_VISUALIZATIONS, pcc_weight=PCC_WEIGHT,
    )


def run_two_expert_gated_ensemble(seed=SEED):
    return run_experiment(create_settings(seed))


if __name__ == "__main__":
    run_two_expert_gated_ensemble()
