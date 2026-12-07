"""Focused correctness checks. Run this file in PyCharm or with unittest."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tensorflow as tf
from tensorflow import keras

from sep_e_metrics import RARE_THRESHOLD, bin_statistics, discrepancy_weights
from sep_e_models import (MoreRegressor, RebalancedDense, load_model, loss_components,
                          save_model, sinusoidal_weight)


class MoreCorrectnessTests(unittest.TestCase):
    def test_bin_boundary_and_actual_frequencies(self):
        targets = np.array([0., 1., RARE_THRESHOLD - 1e-10, RARE_THRESHOLD, 3.])
        statistics = bin_statistics(targets)
        self.assertEqual(statistics["common_count"], 3)
        self.assertEqual(statistics["rare_count"], 2)
        np.testing.assert_allclose(discrepancy_weights(targets, statistics), [.6, .6, .6, .4, .4])
        # Querying a rare-only batch must retain TRAINING frequency 0.4, not 1.0.
        np.testing.assert_allclose(discrepancy_weights([3., 4.], statistics), [.4, .4])

    def test_loss_weights_only_discrepancy_and_both_passes_receive_gradients(self):
        full = tf.Variable([[2.], [4.]])
        general = tf.Variable([[1.], [2.]])
        with tf.GradientTape() as tape:
            total, mse, discrepancy = loss_components([[0.], [0.]], full, general, [.8, .2], 2.)
        full_gradient, general_gradient = tape.gradient(total, [full, general])
        self.assertAlmostEqual(float(mse), 10.)
        self.assertAlmostEqual(float(discrepancy), .8, places=6)
        self.assertAlmostEqual(float(total), 11.6, places=5)
        np.testing.assert_allclose(full_gradient, [[3.6], [4.8]], rtol=1e-6)
        np.testing.assert_allclose(general_gradient, [[-1.6], [-.8]], rtol=1e-6)

    def test_schedule_endpoints_and_peak(self):
        values = [float(sinusoidal_weight(step, 5, 3.)) for step in (0, 2, 4, 10)]
        np.testing.assert_allclose(values, [0., 3., 0., 0.], atol=1e-6)

    def test_matching_initial_predictions_and_nonzero_specialist_gradient(self):
        features = np.random.default_rng(42).normal(size=(8, 4)).astype("float32")
        baseline = MoreRegressor(4, (5, 3), "baseline", .1, 42)
        model = MoreRegressor(4, (5, 3), "more", .1, 42)
        np.testing.assert_allclose(model(features), baseline(features), atol=1e-7)
        np.testing.assert_allclose(model(features), model(features, include_specialist=False), atol=1e-7)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(model(features) - 2.))
        gradients = tape.gradient(loss, [layer.b for layer in model.hidden_layers])
        self.assertTrue(any(np.any(np.asarray(gradient) != 0) for gradient in gradients))

    def test_trained_decomposition_reload_and_standard_keras_export(self):
        features = np.random.default_rng(7).normal(size=(12, 4)).astype("float32")
        model = MoreRegressor(4, (5, 3), "more", .1, 7, total_steps=10, peak_weight=1.)
        model.compile(optimizer=keras.optimizers.Adam(.01))
        for _ in range(3):
            model.train_on_batch(features, np.ones((12, 1)), sample_weight=np.full(12, .8))
        self.assertTrue(any(np.any(np.asarray(layer.b) != 0) for layer in model.hidden_layers))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.zip"
            save_model(model, path, {"seed": 7})
            restored, metadata = load_model(path)
            self.assertEqual(metadata["seed"], 7)
            for enabled in (False, True):
                np.testing.assert_allclose(model(features, include_specialist=enabled),
                                           restored(features, include_specialist=enabled), atol=1e-7)
            exported = model.merged_model()
            exported.save(Path(temporary) / "merged.keras")
            loaded = keras.models.load_model(Path(temporary) / "merged.keras", compile=False)
            self.assertFalse(any(isinstance(layer, RebalancedDense) for layer in loaded.layers))
            np.testing.assert_allclose(model(features), loaded(features), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
