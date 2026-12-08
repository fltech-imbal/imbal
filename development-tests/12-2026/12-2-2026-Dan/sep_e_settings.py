"""Experiment configuration. Edit create_settings() in more_runner_sep_e.py."""

from dataclasses import dataclass
from pathlib import Path
import math


EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
METHODS = ("baseline", "decomposed", "more")


@dataclass(frozen=True)
class ExperimentSettings:
    run_name: str = "sep_e_more"
    dataset: str = "sep_e"
    discrepancy_mode: str = "bin_frequency"
    # None uses 1.06 * sample_std * n**(-1/5), with a positive floor.
    kde_bandwidth: float | None = None
    kde_minimum_bandwidth: float = 0.05
    top_error_samples: int = 5
    experiment_directory: Path = EXPERIMENT_DIRECTORY
    data_directory: Path = EXPERIMENT_DIRECTORY
    seeds: tuple = (42, 43, 44, 45, 46)
    methods: tuple = METHODS
    fold_count: int = 5
    maximum_epochs: int = 500
    early_stopping_patience: int = 100
    training_batch_size: int = 32
    prediction_batch_size: int = 128
    learning_rate: float = 0.001
    hidden_units: tuple = (18, 12, 8, 6)
    # A rank fraction is rounded UP, with a minimum rank of one per hidden layer.
    rank_fraction: float = 0.1
    # This is the actual A in alpha(t) = A * sin(pi*t/T), not A / class_count.
    # It is an initial experimental setting, not a tuned value for regression.
    peak_discrepancy_weight: float = 1.0
    load_saved_model: bool = False
    saved_method: str = "more"
    saved_model_directory: Path | None = None
    show_visualizations: bool = False
    verbose_fit: int = 0

    def __post_init__(self):
        if self.dataset not in ("sep_c", "sep_e"):
            raise ValueError("dataset must be sep_c or sep_e.")
        if self.discrepancy_mode not in ("bin_frequency", "kde", "kde_common_only"):
            raise ValueError("Unknown discrepancy mode.")
        for value in (self.kde_minimum_bandwidth, self.kde_bandwidth):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("KDE bandwidths must be finite and positive.")
        if self.top_error_samples < 1:
            raise ValueError("top_error_samples must be positive.")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Provide distinct experiment seeds.")
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("Provide distinct comparison methods.")
        if any(method not in METHODS for method in self.methods) or self.saved_method not in METHODS:
            raise ValueError(f"Methods must be chosen from {METHODS}.")
        if self.fold_count < 2 or self.maximum_epochs < 1 or self.early_stopping_patience < 0:
            raise ValueError("Use >= 2 folds, >= 1 epoch, and nonnegative patience.")
        if min(self.training_batch_size, self.prediction_batch_size) < 1:
            raise ValueError("Batch sizes must be positive.")
        if not self.hidden_units or min(self.hidden_units) < 2:
            raise ValueError("Hidden layers must have at least two units.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if not 0 < self.rank_fraction < 1:
            raise ValueError("Rank fraction must be between zero and one.")
        if not math.isfinite(self.peak_discrepancy_weight) or self.peak_discrepancy_weight < 0:
            raise ValueError("Peak discrepancy weight must be finite and nonnegative.")
        if not self.run_name or Path(self.run_name).name != self.run_name:
            raise ValueError("run_name must be a single directory name.")

    @property
    def model_directory(self):
        return (Path(self.saved_model_directory) if self.saved_model_directory is not None
                else self.experiment_directory / "saved_models" / self.run_name)

    @property
    def result_path(self):
        return self.experiment_directory / "saved_results" / f"{self.run_name}.json"

    @property
    def report_path(self):
        return self.result_path.with_suffix(".txt")
