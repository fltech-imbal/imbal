"""Read the same normalized SEP-E CSVs as the November 30 Dan experiment."""

from pathlib import Path

import numpy as np
import pandas as pd

from sep_e_metrics import RARE_THRESHOLD


def load_dataset(settings):
    # Match the previous SEP-E experiments: combine the provided training and
    # validation files before creating our own training-only validation folds.
    training_files = ["sep_e_log_normalized_training.csv", "sep_e_log_normalized_validation.csv"]
    testing_file = "sep_e_log_normalized_test.csv"
    target_column, input_count = "p16.4_tplus6", 156
    feature_columns = None

    def read_split(filename):
        nonlocal feature_columns
        path = Path(settings.data_directory) / filename
        dataframe = pd.read_csv(path)
        # Preserve target precision when assigning bins; TensorFlow casts targets
        # to its prediction dtype only AFTER the bin weights have been computed.
        targets = dataframe.pop(target_column).to_numpy(dtype="float64").reshape(-1, 1)
        columns = list(dataframe.columns)
        if len(columns) != input_count or (feature_columns is not None and columns != feature_columns):
            raise ValueError(f"Unexpected input count or column order in {path}.")
        feature_columns = columns
        features = dataframe.to_numpy(dtype="float32")
        if not len(features) or not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError(f"{path} is empty or contains nonfinite values.")
        return features, targets

    splits = [read_split(filename) for filename in training_files]
    training = tuple(np.concatenate(arrays, axis=0) for arrays in zip(*splits))
    testing = read_split(testing_file)
    preprocessing = {"dataset": "sep_e", "feature_columns": feature_columns,
                     "target_column": target_column, "rare_threshold": RARE_THRESHOLD,
                     "training_files": training_files, "testing_file": testing_file,
                     "normalization": "Inputs already normalized in the supplied CSV files"}
    return training, testing, preprocessing
