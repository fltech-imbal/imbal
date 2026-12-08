"""SEP-E settings; edit create_settings() in the local runner."""

from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_DIRECTORY = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ExperimentSettings:
    run_name: str
    dataset: str
    experiment_directory: Path = EXPERIMENT_DIRECTORY
    data_directory: Path = EXPERIMENT_DIRECTORY
    seeds: tuple = (42, 43, 44, 45, 46)
    fold_count: int = 5
    maximum_epochs: int = 500
    early_stopping_patience: int = 100
    training_batch_size: int = 32
    prediction_batch_size: int = 128
    learning_rate: float = 0.001
    maximum_experts: int = 5
    minimum_relative_improvement: float = 0.01
    router_threshold: float = 0.5
    balance_router_classes: bool = False
    density_query_chunk_size: int = 128
    density_reference_chunk_size: int = 4096
    load_saved_model: bool = False
    capture_second_expert: bool = False
    diagnostic_top_samples: int = 5
    saved_evaluation_seeds: tuple = ()  # Empty loads median.zip; otherwise load these seed archives.
    top_error_samples: int = 5  # Zero disables rare-error diagnostics and CSV exports.
    saved_model_directory: Path | None = None
    show_visualizations: bool = False

    def __post_init__(self):
        if self.diagnostic_top_samples < 1:
            raise ValueError("diagnostic_top_samples must be positive.")
        if self.capture_second_expert and not self.load_saved_model:
            raise ValueError("Diagnostic capture requires load_saved_model=True for the frozen median.")
        if self.top_error_samples < 0:
            raise ValueError("top_error_samples must be nonnegative.")
        if len(set(self.saved_evaluation_seeds)) != len(self.saved_evaluation_seeds):
            raise ValueError("Saved evaluation seeds must be distinct.")
        if self.saved_evaluation_seeds and not self.load_saved_model:
            raise ValueError("saved_evaluation_seeds requires load_saved_model=True.")
        if self.dataset != "sep_e":
            raise ValueError("This experiment supports only sep_e.")
        if self.fold_count < 2 or not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Use at least two folds and distinct experiment seeds.")
        positive = (self.maximum_epochs, self.training_batch_size, self.prediction_batch_size,
                    self.learning_rate, self.maximum_experts,
                    self.density_query_chunk_size, self.density_reference_chunk_size)
        if min(positive) <= 0 or self.early_stopping_patience < 0:
            raise ValueError("Training sizes must be positive and patience nonnegative.")
        if not 0 < self.minimum_relative_improvement <= 1:
            raise ValueError("Relative improvement must be in (0, 1].")
        if not 0 <= self.router_threshold <= 1:
            raise ValueError("Router threshold must be in [0, 1].")

    @property
    def model_directory(self):
        if self.saved_model_directory is not None:
            return Path(self.saved_model_directory)
        return self.experiment_directory / "saved_models" / self.run_name

    @property
    def result_path(self):
        return self.experiment_directory / "saved_results" / f"{self.run_name}.json"
