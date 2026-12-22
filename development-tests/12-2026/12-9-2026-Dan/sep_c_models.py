"""Small neural networks and exact Gaussian KDEs with bounded workspaces."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


DENSITY_EPSILON = 1e-7


def predict_in_batches(model, features, batch_size=128):
    """Evaluate all rows without passing the entire dataset through the model."""

    if batch_size < 1:
        raise ValueError("Prediction batch size must be positive.")

    # Only the small output arrays survive each iteration. In particular, the
    # KDE's intermediate query-by-reference matrices are not accumulated here.
    prediction_batches = []

    for start_index in range(0, len(features), batch_size):
        feature_batch = features[start_index:start_index + batch_size]
        batch_predictions = model(feature_batch, training=False)
        prediction_batches.append(np.asarray(batch_predictions))

    if not prediction_batches:
        return np.empty((0, int(model.output_shape[-1])), dtype="float32")

    return np.concatenate(prediction_batches, axis=0)


def gaussian_kde_density(
    query_values,
    reference_targets,
    bandwidth,
    query_chunk_size=128,
    reference_chunk_size=4096,
):
    """Evaluate the original Gaussian KDE exactly, without an all-pairs array."""

    queries = np.asarray(query_values, dtype="float64").reshape(-1)
    references = np.asarray(reference_targets, dtype="float64").reshape(-1)

    if not len(references) or bandwidth <= 0:
        raise ValueError("KDE requires reference targets and a positive bandwidth.")

    if query_chunk_size < 1 or reference_chunk_size < 1:
        raise ValueError("KDE chunk sizes must be positive.")

    densities = np.empty(len(queries), dtype="float64")
    normalizer = len(references) * bandwidth * np.sqrt(2.0 * np.pi)

    for query_start in range(0, len(queries), query_chunk_size):
        query_batch = queries[query_start:query_start + query_chunk_size]
        kernel_totals = np.zeros(len(query_batch), dtype="float64")

        # Visit every reference target. Chunking changes workspace size, not
        # bandwidth, sample membership, or the mathematical density estimator.
        for reference_start in range(0, len(references), reference_chunk_size):
            reference_batch = references[
                reference_start:reference_start + reference_chunk_size
            ]

            kernel_values = query_batch[:, None] - reference_batch[None, :]
            kernel_values /= bandwidth

            # Reuse the NumPy buffer for each operation instead of retaining
            # separate difference, squared-distance, and exponential arrays.
            np.square(kernel_values, out=kernel_values)
            kernel_values *= -0.5
            np.exp(kernel_values, out=kernel_values)

            kernel_totals += np.sum(kernel_values, axis=1)

        densities[query_start:query_start + len(query_batch)] = (
            kernel_totals / normalizer
        )

    return densities


def build_density_profile(targets, settings):
    """Keep the October bandwidth and normalization rules unchanged."""

    reference_targets = np.asarray(targets, dtype="float32").reshape(-1)

    if not len(reference_targets):
        raise ValueError("Cannot build a density profile for an empty expert region.")

    # The earlier implementation promotes to float64 before estimating the
    # bandwidth. Preserve that detail rather than altering the density curve.
    bandwidth_targets = reference_targets.astype("float64")
    bandwidth = 0.05

    if len(reference_targets) > 1:
        estimated_bandwidth = (
            1.06
            * np.std(bandwidth_targets, ddof=1)
            * len(reference_targets) ** (-1.0 / 5.0)
        )

        if np.isfinite(estimated_bandwidth):
            bandwidth = max(float(estimated_bandwidth), 0.05)

    reference_densities = gaussian_kde_density(
        reference_targets,
        reference_targets,
        bandwidth,
        settings.density_query_chunk_size,
        settings.density_reference_chunk_size,
    )

    maximum_density = float(np.max(reference_densities))

    if not np.isfinite(maximum_density) or maximum_density <= 0:
        raise ValueError("The density normalization must be positive and finite.")

    return {
        "training_targets": reference_targets,
        "bandwidth": bandwidth,
        "maximum_density": maximum_density,
    }


@keras.utils.register_keras_serializable(package="DecemberSEPC")
class NormalizedGaussianKDE(layers.Layer):
    """Serialized KDE that bounds query and reference blocks inside the layer.

    Even model(all_rows) remains bounded during forward evaluation. The nested
    loops run sequentially; only reduced densities survive each query block.
    """

    def __init__(
        self,
        training_targets,
        bandwidth,
        maximum_density,
        query_chunk_size=128,
        reference_chunk_size=4096,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.training_targets_list = np.asarray(
            training_targets, dtype="float32"
        ).reshape(-1).tolist()

        self.bandwidth = float(bandwidth)
        self.maximum_density = float(maximum_density)
        self.query_chunk_size = int(query_chunk_size)
        self.reference_chunk_size = int(reference_chunk_size)

        if not self.training_targets_list or self.bandwidth <= 0:
            raise ValueError("KDE requires reference targets and a positive bandwidth.")

        if self.maximum_density <= 0 or min(
            self.query_chunk_size, self.reference_chunk_size
        ) < 1:
            raise ValueError("Density normalization and chunk sizes must be positive.")

    def call(self, predictions):
        queries = tf.reshape(predictions, [-1])
        references = tf.constant(self.training_targets_list, dtype=predictions.dtype)
        query_count = tf.shape(queries)[0]
        reference_count = len(self.training_targets_list)

        # A TensorArray stores only one density per query. It never stores the
        # large kernel blocks, and supports a dynamic final batch under tf.function.
        density_blocks = tf.TensorArray(
            dtype=predictions.dtype,
            size=0,
            dynamic_size=True,
            infer_shape=False,
            element_shape=tf.TensorShape([None]),
        )

        def evaluate_query_block(query_start, block_index, output_blocks):
            query_batch = queries[query_start:query_start + self.query_chunk_size]
            initial_totals = tf.zeros_like(query_batch)

            def accumulate_reference_block(reference_start, kernel_totals):
                reference_batch = references[
                    reference_start:reference_start + self.reference_chunk_size
                ]

                differences = (
                    query_batch[:, None] - reference_batch[None, :]
                ) / tf.cast(self.bandwidth, predictions.dtype)

                block_totals = tf.reduce_sum(
                    tf.exp(-0.5 * tf.square(differences)), axis=1
                )

                return (
                    reference_start + self.reference_chunk_size,
                    kernel_totals + block_totals,
                )

            # Only one reference block is active at a time. Keeping parallel
            # iterations at one prevents graph execution from multiplying memory.
            _, kernel_totals = tf.while_loop(
                lambda reference_start, totals: reference_start < reference_count,
                accumulate_reference_block,
                (tf.constant(0), initial_totals),
                parallel_iterations=1,
            )

            normalizer = tf.cast(
                reference_count * self.bandwidth * np.sqrt(2.0 * np.pi),
                predictions.dtype,
            )

            relative_density = (kernel_totals / normalizer) / tf.cast(
                self.maximum_density, predictions.dtype
            )

            bounded_density = tf.clip_by_value(
                relative_density, DENSITY_EPSILON, 1.0
            )

            return (
                query_start + self.query_chunk_size,
                block_index + 1,
                output_blocks.write(block_index, bounded_density),
            )

        _, _, completed_blocks = tf.while_loop(
            lambda query_start, block_index, blocks: query_start < query_count,
            evaluate_query_block,
            (tf.constant(0), tf.constant(0), density_blocks),
            parallel_iterations=1,
        )

        # Explicitly handle empty inputs without asking an empty TensorArray to
        # infer its concatenated shape. Normal nonempty calls return [rows, 1].
        flat_densities = tf.cond(
            query_count > 0,
            lambda: completed_blocks.concat(),
            lambda: tf.zeros([0], dtype=predictions.dtype),
        )

        return tf.reshape(flat_densities, [-1, 1])

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)

    def get_config(self):
        return {
            **super().get_config(),
            "training_targets": self.training_targets_list,
            "bandwidth": self.bandwidth,
            "maximum_density": self.maximum_density,
            "query_chunk_size": self.query_chunk_size,
            "reference_chunk_size": self.reference_chunk_size,
        }


@keras.utils.register_keras_serializable(package="DecemberSEPC")
class BoundedLogScale(layers.Layer):
    """Keep Laplace scales finite and strictly positive, including at zero error."""

    def __init__(self, minimum=-10.0, maximum=10.0, **kwargs):
        super().__init__(**kwargs)
        self.minimum = float(minimum)
        self.maximum = float(maximum)

    def call(self, values):
        return tf.clip_by_value(values, self.minimum, self.maximum)

    def get_config(self):
        return {**super().get_config(), "minimum": self.minimum, "maximum": self.maximum}


@keras.utils.register_keras_serializable(package="DecemberSEPC")
class LaplaceNLL(keras.losses.Loss):
    """UVOTE Eq. 2: mean(weight * (exp(-s) * abs(y - mu) + s)).

    Expert outputs are [mu, log_scale]. Regression expert targets contain
    [target, importance_weight]; classification expert targets contain only y.
    """

    def __init__(self, weighted=False, name="laplace_nll", **kwargs):
        super().__init__(name=name, **kwargs)
        self.weighted = bool(weighted)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        if self.weighted:
            targets, weights = y_true[:, 0], y_true[:, 1]
        else:
            targets = tf.reshape(y_true, [-1])
            weights = tf.ones_like(targets)
        prediction, log_scale = y_pred[:, 0], y_pred[:, 1]
        return weights * (tf.exp(-log_scale) * tf.abs(targets - prediction) + log_scale)

    def get_config(self):
        return {**super().get_config(), "weighted": self.weighted}


@keras.utils.register_keras_serializable(package="DecemberSEPC")
class InverseUncertainty(layers.Layer):
    """Convert the expert's bounded log-scale to quality 1/b = exp(-s)."""

    def call(self, log_scale):
        return tf.exp(-log_scale)


@keras.utils.register_keras_serializable(package="DecemberSEPC")
class NormalizeExpertWeights(layers.Layer):
    """Normalize even tiny positive qualities without shrinking predictions."""

    def call(self, values):
        total = tf.reduce_sum(values, axis=1, keepdims=True)
        normalized = tf.math.divide_no_nan(values, total)
        # A saturated gate can produce two exact zeros. Keep a valid mixture.
        return tf.where(total > 0, normalized, tf.ones_like(values) / 2.0)


def build_expert(expert_name, input_count, settings):
    inputs = keras.Input(shape=(input_count,), name=f"{expert_name}_input")
    hidden = inputs
    for number, units in enumerate((18, 12, 8), start=1):
        hidden = layers.Dense(units, activation="relu", name=f"{expert_name}_dense_{number}")(hidden)
    representation = layers.Dense(6, activation="relu", name=f"{expert_name}_representation")(hidden)
    prediction = layers.Dense(1, name=f"{expert_name}_prediction")(representation)
    raw_scale = layers.Dense(1, kernel_initializer="zeros", bias_initializer="zeros",
                             name=f"{expert_name}_raw_log_scale")(representation)
    log_scale = BoundedLogScale(name=f"{expert_name}_log_scale")(raw_scale)
    outputs = layers.Concatenate(name=f"{expert_name}_outputs")([prediction, log_scale])
    expert = keras.Model(inputs, outputs, name=expert_name)
    expert.compile(optimizer=keras.optimizers.Adam(settings.learning_rate),
                   loss=LaplaceNLL(weighted=settings.regression_gate))
    return expert


def build_gate(input_count, settings):
    inputs = keras.Input(shape=(input_count,), name="gate_input")
    hidden = layers.Dense(18, activation="relu", name="gate_dense_1")(inputs)
    hidden = layers.Dense(12, activation="relu", name="gate_dense_2")(hidden)
    representation = layers.Dense(8, activation="relu", name="gate_representation")(hidden)
    activation = "sigmoid" if settings.regression_gate else "softmax"
    trust = layers.Dense(2, activation=activation, name="gate_trust")(representation)
    gate = keras.Model(inputs, trust, name="gate")
    if not settings.regression_gate:
        gate.compile(optimizer=keras.optimizers.Adam(settings.learning_rate),
                     loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return gate


def combine_expert_outputs(expert_predictions, gate_trust, expert_quality):
    """The same trust-times-quality mixture for training, reporting and export."""

    weighted_trust = layers.Multiply(name="quality_weighted_gate")([gate_trust, expert_quality])
    weights = NormalizeExpertWeights(name="normalized_expert_weights")(weighted_trust)
    prediction = layers.Dot(axes=1, name="gated_prediction")([expert_predictions, weights])
    return prediction, weights


def build_ensemble(common_expert, rare_expert, gate, density_profiles, settings):
    common_expert.trainable = rare_expert.trainable = gate.trainable = False
    inputs = keras.Input(shape=common_expert.input_shape[1:], name="features")
    predictions, qualities = [], []
    for index, expert in enumerate((common_expert, rare_expert)):
        outputs = expert(inputs, training=False)
        prediction, log_scale = outputs[:, :1], outputs[:, 1:2]
        quality = InverseUncertainty(name=f"{expert.name}_inverse_uncertainty")(log_scale)
        if settings.use_density:
            density = NormalizedGaussianKDE(
                **density_profiles[index],
                query_chunk_size=settings.density_query_chunk_size,
                reference_chunk_size=settings.density_reference_chunk_size,
                name=f"{expert.name}_density",
            )(prediction)
            quality = layers.Multiply(name=f"{expert.name}_quality")([density, quality])
        predictions.append(prediction)
        qualities.append(quality)
    prediction, _ = combine_expert_outputs(
        layers.Concatenate(name="expert_predictions")(predictions),
        gate(inputs, training=False),
        layers.Concatenate(name="expert_qualities")(qualities),
    )
    return keras.Model(inputs, prediction, name="two_expert_uncertainty_ensemble")


def build_cached_gate_trainer(gate, input_count, settings):
    """Only the gate trains; predictions and qualities are fixed expert outputs."""

    gate.trainable = True
    features = keras.Input(shape=(input_count,), name="features")
    predictions = keras.Input(shape=(2,), name="cached_predictions")
    quality = keras.Input(shape=(2,), name="cached_quality")
    prediction, _ = combine_expert_outputs(predictions, gate(features), quality)
    trainer = keras.Model(
        {"features": features, "cached_predictions": predictions, "cached_quality": quality},
        prediction, name="cached_gate_trainer",
    )
    trainer.compile(optimizer=keras.optimizers.Adam(settings.learning_rate),
                    loss="mse", metrics=["mae"])
    return trainer
