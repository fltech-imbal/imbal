"""Direct experts, stop/continue routers, KDE mixing, and model archives."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from sep_c_kde import WeightedKDE, quality_mixture


def build_expert(expert_number, input_count, settings):
    name = f"expert_{expert_number}"
    inputs = keras.Input(shape=(input_count,), name=f"{name}_input")
    hidden = inputs
    for number, units in enumerate((18, 12, 8), start=1):
        hidden = layers.Dense(units, activation="relu", name=f"{name}_dense_{number}")(hidden)
    hidden = layers.Dense(6, activation="relu", name=f"{name}_representation")(hidden)
    prediction = layers.Dense(1, name=f"{name}_prediction")(hidden)
    expert = keras.Model(inputs, prediction, name=name)
    expert.compile(optimizer=keras.optimizers.Adam(settings.learning_rate), loss="mse")
    return expert


def predict_in_batches(model, features, batch_size):
    if len(features) == 0:
        return np.empty((0, 1), dtype="float32")
    return np.concatenate([
        np.asarray(model(features[start:start + batch_size], training=False))
        for start in range(0, len(features), batch_size)
    ])


def build_router(router_number, input_count, settings):
    name = f"router_{router_number}"
    inputs = keras.Input(shape=(input_count,), name=f"{name}_input")
    hidden = inputs
    for number, units in enumerate((18, 12, 8), 1):
        hidden = layers.Dense(units, activation="relu", name=f"{name}_dense_{number}")(hidden)
    probability = layers.Dense(1, activation="sigmoid", name=f"{name}_continue")(hidden)
    router = keras.Model(inputs, probability, name=name)
    router.compile(optimizer=keras.optimizers.Adam(settings.learning_rate), loss="binary_crossentropy")
    return router


def router_inputs(features, predictions, qualities):
    """Keep November 8/9's layout, replacing prefix mean with KDE-weighted mean.

    The final zero remains the original unused trust placeholder. Router outputs
    only choose stop/continue and are never multiplied into expert qualities.
    """
    combined = quality_mixture(predictions, qualities)
    return np.column_stack((features, predictions, combined,
                            predictions.var(axis=1, keepdims=True), np.zeros_like(combined)))


class SequentialEnsemble:
    def __init__(self, experts, density_profiles, routers, prediction_batch_size=128, router_threshold=.5):
        if not experts or len(experts) != len(density_profiles) or len(routers) != len(experts) - 1:
            raise ValueError("Every expert requires a KDE, with one router between adjacent experts.")
        if prediction_batch_size < 1:
            raise ValueError("Prediction batch size must be positive.")
        self.experts = list(experts)
        self.density_profiles = list(density_profiles)
        self.routers = list(routers)
        self.prediction_batch_size = prediction_batch_size
        if not 0 <= router_threshold <= 1:
            raise ValueError("Router threshold must be in [0, 1].")
        self.router_threshold = router_threshold

    def expert_predictions(self, features):
        features = np.asarray(features, dtype="float32")
        return np.column_stack([
            predict_in_batches(expert, features, self.prediction_batch_size).ravel()
            for expert in self.experts
        ])

    def predict(self, features, *, return_details=False):
        """Only continuing rows reach later experts; stopped rows keep their prefix."""
        features = np.asarray(features, dtype="float32")
        combined = np.empty((len(features), 1), dtype="float64")
        active_rows = np.arange(len(features))
        predictions = np.empty((len(features), 0))
        qualities = np.empty((len(features), 0))
        if return_details:
            all_predictions = np.full((len(features), len(self.experts)), np.nan)
            all_weights = np.zeros_like(all_predictions)
        for index, (expert, profile) in enumerate(zip(self.experts, self.density_profiles)):
            if not len(active_rows):
                break
            active_features = features[active_rows]
            output = predict_in_batches(expert, active_features, self.prediction_batch_size).ravel()
            predictions = np.column_stack((predictions, output))
            qualities = np.column_stack((qualities, profile.quality(output)))
            combined[active_rows] = quality_mixture(predictions, qualities)
            if return_details:
                all_predictions[active_rows, index] = output
                all_weights[active_rows, :index + 1] = qualities / qualities.sum(axis=1, keepdims=True)
            if index < len(self.routers):
                inputs = router_inputs(active_features, predictions, qualities)
                probability = predict_in_batches(self.routers[index], inputs, self.prediction_batch_size).ravel()
                if not np.all(np.isfinite(probability)):
                    raise ValueError("Router predictions must be finite.")
                continuing = probability >= self.router_threshold
                active_rows = active_rows[continuing]
                predictions, qualities = predictions[continuing], qualities[continuing]
        if return_details:
            return combined, all_predictions, all_weights
        return combined

    def predict_full(self, features, *, return_details=False):
        """All-expert KDE mixture, for comparison with the routed predictor."""
        predictions = self.expert_predictions(features)
        qualities = np.column_stack([
            profile.quality(predictions[:, index])
            for index, profile in enumerate(self.density_profiles)
        ])
        combined = quality_mixture(predictions, qualities)
        if return_details:
            return combined, predictions, qualities / qualities.sum(axis=1, keepdims=True)
        return combined

    def predict_mean(self, features):
        """Unweighted mean of the same experts, for comparison only."""
        return self.expert_predictions(features).mean(axis=1, keepdims=True)

    def save(self, archive_path, metadata):
        archive_path = Path(archive_path)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(metadata, format="weighted_kde_sequential_v1",
                        expert_count=len(self.experts), prediction_batch_size=self.prediction_batch_size,
                        router_threshold=self.router_threshold)
        with TemporaryDirectory(dir=archive_path.parent) as directory:
            directory = Path(directory)
            temporary_archive = directory / "ensemble.zip"
            with ZipFile(temporary_archive, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("experiment.json", json.dumps(metadata, indent=2, allow_nan=False))
                for index, (expert, profile) in enumerate(zip(self.experts, self.density_profiles), 1):
                    model_path = directory / f"expert_{index}.keras"
                    expert.save(model_path)
                    archive.write(model_path, model_path.name)
                    buffer = io.BytesIO()
                    np.savez(buffer, training_targets=profile.training_targets,
                             sample_weights=profile.sample_weights, bandwidth=profile.bandwidth,
                             maximum_density=profile.maximum_density,
                             query_chunk_size=profile.query_chunk_size,
                             reference_chunk_size=profile.reference_chunk_size)
                    archive.writestr(f"density_{index}.npz", buffer.getvalue())
                for index, router in enumerate(self.routers, 1):
                    model_path = directory / f"router_{index}.keras"
                    router.save(model_path)
                    archive.write(model_path, model_path.name)
            temporary_archive.replace(archive_path)

    @classmethod
    def load(cls, archive_path):
        with ZipFile(archive_path) as archive, TemporaryDirectory() as directory:
            metadata = json.loads(archive.read("experiment.json"))
            if metadata.get("format") != "weighted_kde_sequential_v1":
                raise ValueError("This is not a weighted-KDE sequential ensemble archive.")
            experts, profiles, routers = [], [], []
            for index in range(1, metadata["expert_count"] + 1):
                path = Path(directory) / f"expert_{index}.keras"
                path.write_bytes(archive.read(path.name))
                expert = keras.models.load_model(path, compile=False)
                expert.trainable = False
                experts.append(expert)
                with np.load(io.BytesIO(archive.read(f"density_{index}.npz")), allow_pickle=False) as data:
                    profiles.append(WeightedKDE(
                        data["training_targets"], data["sample_weights"],
                        float(data["bandwidth"]), float(data["maximum_density"]),
                        int(data["query_chunk_size"]), int(data["reference_chunk_size"]),
                    ))
            for index in range(1, metadata["expert_count"]):
                path = Path(directory) / f"router_{index}.keras"
                path.write_bytes(archive.read(path.name))
                router = keras.models.load_model(path, compile=False)
                router.trainable = False
                routers.append(router)
        return cls(experts, profiles, routers, metadata["prediction_batch_size"], metadata["router_threshold"]), metadata
