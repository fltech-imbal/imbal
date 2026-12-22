"""December 10 SEP-E: density + uncertainty or uncertainty alone."""

from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent
DATA_DIRECTORY = EXPERIMENT_DIRECTORY.parents[1] / "10-2026" / "10-16-2026-Dan"


@dataclass(frozen=True)
class ExperimentSettings:
    run_name: str
    regression_gate: bool = False
    quality_mode: str = "density_uncertainty"
    seed: int = 42
    fold_count: int = 5
    maximum_epochs: int = 500
    early_stopping_patience: int = 100
    training_batch_size: int = 32
    learning_rate: float = 0.001
    alpha_candidates: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
    rare_class_weight_candidates: tuple = tuple(float(value) for value in range(1, 11))
    subbin_balance_tolerance: float = 0.10
    prediction_batch_size: int = 128
    density_query_chunk_size: int = 128
    density_reference_chunk_size: int = 4096
    data_directory: Path = DATA_DIRECTORY
    saved_model_directory: Path | None = None
    load_saved_model: bool = False
    show_visualizations: bool = False

    def __post_init__(self):
        if self.quality_mode not in ("density_uncertainty", "uncertainty"):
            raise ValueError("Choose density_uncertainty or uncertainty.")
        if not self.run_name or Path(self.run_name).name != self.run_name or self.run_name in (".", ".."):
            raise ValueError("run_name must be a single folder name.")
        positive = (self.maximum_epochs, self.early_stopping_patience,
                    self.training_batch_size, self.prediction_batch_size,
                    self.density_query_chunk_size, self.density_reference_chunk_size)
        if self.fold_count < 2 or any(value < 1 for value in positive):
            raise ValueError("Folds must be >= 2; epochs, patience and batch sizes must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not self.alpha_candidates or any(value < 0 for value in self.alpha_candidates):
            raise ValueError("Supply nonnegative alpha candidates.")
        if not self.rare_class_weight_candidates or any(value <= 0 for value in self.rare_class_weight_candidates):
            raise ValueError("Supply positive class-weight candidates.")

    @property
    def use_density(self):
        return self.quality_mode == "density_uncertainty"

    @property
    def model_directory(self):
        if self.saved_model_directory is not None:
            return Path(self.saved_model_directory)
        return EXPERIMENT_DIRECTORY / "saved_models" / self.run_name
