"""Weighted copy of November 1/2's Gaussian density quality calculation.

Weights are frequency mass, normalized to n, including for the bandwidth's
sample variance. This deliberately retains the earlier 1.06 * std * n**(-1/5)
bandwidth rule (minimum 0.05), rather than introducing the library's KL search.
"""

from dataclasses import dataclass

import numpy as np


DENSITY_EPSILON = 1e-7


def normalize_sample_weights(weights):
    weights = np.asarray(weights, dtype="float64").reshape(-1)
    if not len(weights) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Sample weights must be nonempty, finite, and nonnegative.")
    scale = weights.max()
    if scale == 0:
        raise ValueError("Sample weights must have positive total mass.")
    scaled = weights / scale
    return scaled / scaled.mean()


def error_weights(targets, predictions):
    targets = np.asarray(targets, dtype="float64").reshape(-1)
    predictions = np.asarray(predictions, dtype="float64").reshape(-1)
    if targets.shape != predictions.shape or not len(targets):
        raise ValueError("Targets and predictions must have the same nonempty shape.")
    errors = np.abs(targets - predictions)
    if not np.all(np.isfinite(errors)):
        raise ValueError("Ensemble errors must be finite.")
    if errors.max() == 0:
        return np.ones(len(targets), dtype="float64")
    # Scaling before squaring avoids overflow without changing relative weights.
    return normalize_sample_weights(np.square(errors / errors.max()))


@dataclass(frozen=True)
class WeightedKDE:
    training_targets: np.ndarray
    sample_weights: np.ndarray
    bandwidth: float
    maximum_density: float
    query_chunk_size: int = 128
    reference_chunk_size: int = 4096

    def __post_init__(self):
        targets = np.asarray(self.training_targets, dtype="float64").reshape(-1).copy()
        weights = normalize_sample_weights(self.sample_weights)
        if targets.shape != weights.shape or not np.all(np.isfinite(targets)):
            raise ValueError("KDE targets and weights must be aligned and finite.")
        if (not np.isfinite(self.bandwidth) or self.bandwidth <= 0
                or not np.isfinite(self.maximum_density) or self.maximum_density <= 0):
            raise ValueError("KDE bandwidth and normalization must be positive and finite.")
        if min(self.query_chunk_size, self.reference_chunk_size) < 1:
            raise ValueError("KDE chunk sizes must be positive.")
        targets.setflags(write=False)
        weights.setflags(write=False)
        object.__setattr__(self, "training_targets", targets)
        object.__setattr__(self, "sample_weights", weights)

    def density(self, query_values):
        queries = np.asarray(query_values, dtype="float64").reshape(-1)
        if not np.all(np.isfinite(queries)):
            raise ValueError("KDE queries must be finite.")
        densities = np.empty(len(queries), dtype="float64")
        normalizer = self.sample_weights.sum() * self.bandwidth * np.sqrt(2 * np.pi)
        for start in range(0, len(queries), self.query_chunk_size):
            batch = queries[start:start + self.query_chunk_size]
            totals = np.zeros(len(batch), dtype="float64")
            for reference_start in range(0, len(self.training_targets), self.reference_chunk_size):
                stop = reference_start + self.reference_chunk_size
                kernel = batch[:, None] - self.training_targets[None, reference_start:stop]
                kernel /= self.bandwidth
                np.square(kernel, out=kernel)
                kernel *= -0.5
                np.exp(kernel, out=kernel)
                # Each training row contributes its own frequency mass.
                kernel *= self.sample_weights[None, reference_start:stop]
                totals += kernel.sum(axis=1)
            densities[start:start + len(batch)] = totals / normalizer
        return densities

    def quality(self, predictions):
        return np.clip(self.density(predictions) / self.maximum_density, DENSITY_EPSILON, 1.)


def build_density_profile(targets, sample_weights, settings):
    targets = np.asarray(targets, dtype="float64").reshape(-1)
    weights = normalize_sample_weights(sample_weights)
    if targets.shape != weights.shape or not np.all(np.isfinite(targets)):
        raise ValueError("KDE targets and weights must be aligned and finite.")
    count = len(targets)
    bandwidth = 0.05
    if count > 1:
        mean = np.average(targets, weights=weights)
        # Frequency-weight convention; all-ones weights recover std(ddof=1).
        variance = np.sum(weights * np.square(targets - mean)) / (count - 1)
        bandwidth = max(float(1.06 * np.sqrt(variance) * count ** (-1 / 5)), 0.05)
    profile = WeightedKDE(targets, weights, bandwidth, 1.,
                          settings.density_query_chunk_size, settings.density_reference_chunk_size)
    maximum_density = float(profile.density(targets).max())
    return WeightedKDE(targets, weights, bandwidth, maximum_density,
                       profile.query_chunk_size, profile.reference_chunk_size)


def quality_mixture(predictions, qualities):
    predictions = np.asarray(predictions, dtype="float64")
    qualities = np.asarray(qualities, dtype="float64")
    if (predictions.ndim != 2 or predictions.shape != qualities.shape
            or predictions.shape[1] == 0 or not np.all(np.isfinite(predictions))
            or not np.all(np.isfinite(qualities)) or np.any(qualities <= 0)):
        raise ValueError("Mixture requires aligned finite predictions and positive qualities.")
    weights = qualities / qualities.sum(axis=1, keepdims=True)
    return np.sum(weights * predictions, axis=1, keepdims=True)
