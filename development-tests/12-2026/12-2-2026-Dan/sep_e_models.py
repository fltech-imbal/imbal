"""One network, two forward modes, and an explicitly documented MORE train step.

The general and full passes share the same W and biases. There is no detached
teacher and neither pass is frozen. Saved ZIPs retain the decomposition for
ablation; merged .keras exports contain ordinary Dense layers for inference.
"""

import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def sinusoidal_weight(step, total_steps, amplitude):
    """Zero at the first/last scheduled update; peak halfway through training."""
    progress = tf.clip_by_value(tf.cast(step, tf.float32) / max(total_steps - 1, 1), 0., 1.)
    value = tf.cast(amplitude, tf.float32) * tf.sin(tf.constant(math.pi) * progress)
    return tf.where((progress <= 0.) | (progress >= 1.), 0., tf.maximum(value, 0.))


def loss_components(targets, full, general, bin_weights, coefficient):
    """Only discrepancy is frequency-weighted. Prediction MSE stays unweighted."""
    targets = tf.cast(tf.reshape(targets, [-1, 1]), full.dtype)
    changes = tf.reduce_mean(tf.square(full - general), axis=-1)
    mse = tf.reduce_mean(tf.square(full - targets))
    discrepancy = tf.reduce_mean(tf.cast(tf.reshape(bin_weights, [-1]), full.dtype) * changes)
    return mse + tf.cast(coefficient, full.dtype) * discrepancy, mse, discrepancy


class RebalancedDense(layers.Layer):
    """ReLU((W + BA)h + b), written using Keras' row-vector convention.

    W/kernel has shape (input, output); A has (rank, input), B (output, rank).
    Thus the Keras kernel correction is transpose(B @ A). A is random and B is
    zero initially: the full model starts exactly equal to the general model,
    while B can receive a nonzero gradient on the first optimizer update.
    """

    def __init__(self, units, rank_fraction, seed, **kwargs):
        super().__init__(**kwargs)
        self.units, self.rank_fraction, self.seed = units, rank_fraction, seed

    def build(self, input_shape):
        input_count = int(input_shape[-1])
        minimum_dimension = min(input_count, self.units)
        if minimum_dimension < 2:
            raise ValueError("Low-rank components are only supported on hidden layers of width >= 2.")
        self.rank = min(minimum_dimension - 1, max(1, math.ceil(self.rank_fraction * minimum_dimension)))
        self.kernel = self.add_weight(name="kernel", shape=(input_count, self.units),
                                      initializer=keras.initializers.GlorotUniform(seed=self.seed))
        self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")
        self.a = self.add_weight(name="a", shape=(self.rank, input_count),
                                 initializer=keras.initializers.GlorotUniform(seed=self.seed + 10000))
        self.b = self.add_weight(name="b", shape=(self.units, self.rank), initializer="zeros")
        super().build(input_shape)

    def effective_kernel(self):
        return self.kernel + tf.transpose(tf.matmul(self.b, self.a))

    def call(self, inputs, include_specialist=True):
        kernel = self.effective_kernel() if include_specialist else self.kernel
        return tf.nn.relu(tf.matmul(inputs, kernel) + self.bias)


class MoreRegressor(keras.Model):
    """baseline = Dense; decomposed = W+BA with MSE; more = W+BA plus penalty."""

    def __init__(self, input_count, hidden_units, method, rank_fraction, seed,
                 total_steps=1, peak_weight=0.):
        super().__init__(name=f"{method}_regressor")
        if method not in ("baseline", "decomposed", "more"):
            raise ValueError(f"Unknown method: {method}")
        self.specification = dict(input_count=input_count, hidden_units=list(hidden_units),
                                  method=method, rank_fraction=rank_fraction, seed=seed,
                                  total_steps=total_steps, peak_weight=peak_weight)
        self.method, self.total_steps = method, total_steps
        self.peak_weight = peak_weight if method == "more" else 0.
        self.hidden_layers = []
        for index, units in enumerate(hidden_units):
            # Explicit seeds give every method identical initial general weights.
            layer_seed = seed + index
            if method == "baseline":
                layer = layers.Dense(units, activation="relu", name=f"hidden_{index + 1}",
                                     kernel_initializer=keras.initializers.GlorotUniform(seed=layer_seed))
            else:
                layer = RebalancedDense(units, rank_fraction, layer_seed, name=f"hidden_{index + 1}")
            self.hidden_layers.append(layer)
        # Keep the scalar output head ordinary: a matrix with one output has no
        # nontrivial rank smaller than its minimum dimension.
        self.output_layer = layers.Dense(1, name="prediction",
                                        kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 100))
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.mse_tracker = keras.metrics.Mean(name="mse")
        self.discrepancy_tracker = keras.metrics.Mean(name="discrepancy")
        self.alpha_tracker = keras.metrics.Mean(name="alpha")
        self(tf.zeros((1, input_count)))

    @property
    def metrics(self):
        return [self.loss_tracker, self.mse_tracker, self.discrepancy_tracker, self.alpha_tracker]

    def call(self, inputs, training=False, include_specialist=True):
        hidden = inputs
        for layer in self.hidden_layers:
            hidden = (layer(hidden, include_specialist=include_specialist)
                      if isinstance(layer, RebalancedDense) else layer(hidden))
        return self.output_layer(hidden)

    def train_step(self, data):
        features, targets, bin_weights = keras.utils.unpack_x_y_sample_weight(data)
        if bin_weights is None:
            raise ValueError("Pass training-bin frequencies as sample_weight; they weight ONLY discrepancy.")
        alpha = sinusoidal_weight(self.optimizer.iterations, self.total_steps, self.peak_weight)
        with tf.GradientTape() as tape:
            full = self(features, training=True)
            general = (self(features, training=True, include_specialist=False)
                       if self.method != "baseline" else full)
            total, mse, discrepancy = loss_components(targets, full, general, bin_weights, alpha)
            tf.debugging.assert_all_finite(total, "Nonfinite training loss")
        gradients = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        # Weight batch means by batch size so a short final batch is not overcounted.
        count = tf.cast(tf.shape(full)[0], tf.float32)
        for tracker, value in zip(self.metrics, (total, mse, discrepancy, alpha)):
            tracker.update_state(value, sample_weight=count)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        # Early stopping measures prediction MSE, not the time-varying penalty.
        features, targets, _ = keras.utils.unpack_x_y_sample_weight(data)
        full = self(features, training=False)
        targets = tf.cast(tf.reshape(targets, [-1, 1]), full.dtype)
        mse = tf.reduce_mean(tf.square(full - targets))
        tf.debugging.assert_all_finite(mse, "Nonfinite validation loss")
        count = tf.cast(tf.shape(full)[0], tf.float32)
        self.mse_tracker.update_state(mse, sample_weight=count)
        self.loss_tracker.update_state(mse, sample_weight=count)
        return {"loss": self.loss_tracker.result(), "mse": self.mse_tracker.result()}

    def merged_model(self):
        """Export the full prediction as standard Dense layers, with no BA toggles."""
        inputs = keras.Input(shape=(self.specification["input_count"],))
        hidden = inputs
        merged_layers = []
        for index, original in enumerate(self.hidden_layers):
            layer = layers.Dense(original.units, activation="relu", name=f"hidden_{index + 1}")
            hidden = layer(hidden)
            merged_layers.append((original, layer))
        output = layers.Dense(1, name="prediction")
        model = keras.Model(inputs, output(hidden), name="merged_regressor")
        for original, merged in merged_layers:
            kernel = original.effective_kernel() if isinstance(original, RebalancedDense) else original.kernel
            merged.set_weights([np.asarray(kernel), np.asarray(original.bias)])
        output.set_weights(self.output_layer.get_weights())
        return model


def build_model(input_count, method, seed, training_count, settings):
    # Keep maximum_epochs as the horizon even when CV selects a shorter refit.
    # Shortening the horizon would silently change the selected learning schedule.
    steps = settings.maximum_epochs * math.ceil(training_count / settings.training_batch_size)
    model = MoreRegressor(input_count, settings.hidden_units, method, settings.rank_fraction,
                          seed, steps, settings.peak_discrepancy_weight)
    model.compile(optimizer=keras.optimizers.Adam(settings.learning_rate))
    return model


def predict_in_batches(model, features, batch_size, include_specialist=True):
    chunks = [np.asarray(model(features[start:start + batch_size], training=False,
                               include_specialist=include_specialist))
              for start in range(0, len(features), batch_size)]
    return np.concatenate(chunks) if chunks else np.empty((0, 1), dtype="float32")


def save_model(model, path, metadata):
    """Portable NumPy weights + explicit architecture; no custom Keras deserializer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata, format="more_regressor_v1", architecture=model.specification)
    buffer = io.BytesIO()
    np.savez(buffer, *model.get_weights())
    with TemporaryDirectory(dir=path.parent) as temporary:
        archive_path = Path(temporary) / path.name
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("metadata.json", json.dumps(payload, indent=2, allow_nan=False))
            archive.writestr("weights.npz", buffer.getvalue())
        archive_path.replace(path)


def load_model(path):
    """Return (model, metadata) for inference/ablation; optimizer state is not saved."""
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        if metadata.get("format") != "more_regressor_v1":
            raise ValueError("Not a MORE experiment archive.")
        model = MoreRegressor(**metadata["architecture"])
        with np.load(io.BytesIO(archive.read("weights.npz")), allow_pickle=False) as data:
            weights = [data[f"arr_{index}"] for index in range(len(data.files))]
        model.set_weights(weights)
    return model, metadata
