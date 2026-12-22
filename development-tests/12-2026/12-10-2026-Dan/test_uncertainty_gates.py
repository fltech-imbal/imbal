"""Short correctness and real-data pipeline checks; run directly in PyCharm."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
from tensorflow import keras

import sep_e_experiment as experiment
from sep_e_models import (
    BoundedLogScale, LaplaceNLL, NormalizeExpertWeights, build_cached_gate_trainer,
    build_density_profile, build_ensemble, build_expert, build_gate, gaussian_kde_density,
)
from sep_e_settings import DATA_DIRECTORY, EXPERIMENT_DIRECTORY
from sep_e_training import create_prediction_cache, mix_cached_predictions


def entries():
    modules = []
    for path in sorted(EXPERIMENT_DIRECTORY.glob("gated-ensemble-*-uncertainty.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


class UncertaintyGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = experiment.load_sep_e_dataset(DATA_DIRECTORY)

    def test_entry_settings_and_dataset(self):
        modules = entries()
        self.assertEqual(len(modules), 4)
        self.assertEqual({(m.create_settings().regression_gate, m.create_settings().quality_mode)
                          for m in modules},
                         {(r, q) for r in (False, True) for q in ("uncertainty", "density_uncertainty")})
        self.assertEqual(len({m.create_settings().run_name for m in modules}), 4)
        for module in modules:
            settings = module.create_settings()
            self.assertFalse(settings.load_saved_model)
            self.assertEqual(settings.fold_count, 5)
            self.assertEqual(settings.data_directory, DATA_DIRECTORY)
            self.assertEqual(settings.model_directory.parent.parent, EXPERIMENT_DIRECTORY)
        for x, y in ((self.data[0], self.data[1]), (self.data[2], self.data[3])):
            self.assertEqual(x.shape[1], experiment.EXPECTED_INPUT_COUNT)
            self.assertEqual(y.shape, (len(x), 1))
            self.assertTrue(np.all(np.isfinite(x)))
            self.assertTrue(np.any(y >= experiment.RARE_THRESHOLD))
            self.assertTrue(np.any(y < experiment.RARE_THRESHOLD))

    def test_laplace_loss_and_both_output_gradients(self):
        targets = np.array([[1.0], [5.0]], dtype="float32")
        outputs = tf.Variable([[0.0, np.log(2.0)], [2.0, np.log(0.5)]], dtype=tf.float32)
        terms = np.array([0.5 + np.log(2.0), 6.0 + np.log(0.5)])
        with tf.GradientTape() as tape:
            loss = LaplaceNLL()(targets, outputs)
        np.testing.assert_allclose(loss, terms.mean(), rtol=1e-6)
        gradient = tape.gradient(loss, outputs).numpy()
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.all(gradient != 0))
        packed = np.column_stack((targets[:, 0], [0.25, 1.75])).astype("float32")
        np.testing.assert_allclose(LaplaceNLL(weighted=True)(packed, outputs),
                                   np.mean(terms * [0.25, 1.75]), rtol=1e-6)
        np.testing.assert_allclose(BoundedLogScale()(tf.constant([[-100.0, 100.0]])), [[-10.0, 10.0]])
        # Small qualities must still produce a normalized convex combination.
        weights = NormalizeExpertWeights()(tf.constant([[1e-12, 3e-12], [0.0, 0.0]]))
        np.testing.assert_allclose(weights, [[0.25, 0.75], [0.5, 0.5]], rtol=1e-6)

    def test_cache_trainer_export_and_quality_formula(self):
        for module in entries():
            with self.subTest(module=module.MODEL_RUN_NAME):
                keras.backend.clear_session()
                keras.utils.set_random_seed(7)
                settings = module.create_settings()
                x = np.random.default_rng(7).normal(size=(9, 3)).astype("float32")
                common = build_expert("common_expert", 3, settings)
                rare = build_expert("rare_expert", 3, settings)
                # Distinct nonzero uncertainties prevent an accidentally ignored head passing.
                common.get_layer("common_expert_raw_log_scale").set_weights([
                    np.zeros((6, 1), dtype="float32"), np.array([np.log(2.0)], dtype="float32")])
                rare.get_layer("rare_expert_raw_log_scale").set_weights([
                    np.zeros((6, 1), dtype="float32"), np.array([np.log(0.5)], dtype="float32")])
                gate = build_gate(3, settings)
                profiles = [build_density_profile(np.linspace(-2, 1, 15), settings),
                            build_density_profile(np.linspace(2, 5, 15), settings)] if settings.use_density else None
                cache = create_prediction_cache(common, rare, x, profiles, settings)
                expected_quality = np.tile([0.5, 2.0], (len(x), 1))
                if profiles:
                    for k, profile in enumerate(profiles):
                        density = gaussian_kde_density(cache.predictions[:, k], profile["training_targets"], profile["bandwidth"])
                        expected_quality[:, k] *= np.clip(density / profile["maximum_density"], 1e-7, 1.0)
                np.testing.assert_allclose(cache.quality, expected_quality, rtol=2e-5, atol=1e-10)
                trust = gate(x).numpy()
                expected_weights = trust * expected_quality
                expected_weights /= expected_weights.sum(axis=1, keepdims=True)
                expected = (cache.predictions * expected_weights).sum(axis=1)
                cached, weights = mix_cached_predictions(trust, cache)
                np.testing.assert_allclose(cached, expected, rtol=2e-5, atol=1e-6)
                np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
                if settings.regression_gate:
                    trainer = build_cached_gate_trainer(gate, 3, settings)
                    inputs = cache.training_inputs(x, slice(None), settings)
                    np.testing.assert_allclose(trainer(inputs).numpy()[:, 0], cached, atol=1e-6)
                    with tf.GradientTape() as tape:
                        error = tf.reduce_mean(tf.square(trainer(inputs) - 1.0))
                    gradients = tape.gradient(error, gate.trainable_variables)
                    self.assertTrue(all(g is not None and np.all(np.isfinite(g)) for g in gradients))
                    self.assertTrue(any(np.any(g.numpy() != 0) for g in gradients))
                ensemble = build_ensemble(common, rare, gate, profiles, settings)
                np.testing.assert_allclose(ensemble(x).numpy()[:, 0], cached, atol=1e-6)

    def test_four_short_real_data_runs_and_reload(self):
        x, y, xt, yt = self.data
        # Keep both sub-bins of each expert so the existing regression search is exercised.
        indices = []
        for rare in (False, True):
            region = np.flatnonzero((y[:, 0] >= experiment.RARE_THRESHOLD) == rare)
            values = y[region, 0]
            midpoint = (values.min() + values.max()) / 2
            for upper in (False, True):
                candidates = region[(values > midpoint) == upper]
                indices.extend(candidates[np.linspace(0, len(candidates) - 1, min(6, len(candidates)), dtype=int)])
        test_indices = np.concatenate([np.flatnonzero(yt[:, 0] < experiment.RARE_THRESHOLD)[:6],
                                       np.flatnonzero(yt[:, 0] >= experiment.RARE_THRESHOLD)[:6]])
        small_data = (x[indices], y[indices], xt[test_indices], yt[test_indices])
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            for module in entries():
                with self.subTest(module=module.MODEL_RUN_NAME):
                    settings = replace(module.create_settings(), fold_count=2, maximum_epochs=1,
                                       early_stopping_patience=1, training_batch_size=16,
                                       alpha_candidates=(0.5,), rare_class_weight_candidates=(1.0,),
                                       subbin_balance_tolerance=0.0,
                                       saved_model_directory=temporary / module.MODEL_RUN_NAME)
                    with patch.object(experiment, "load_sep_e_dataset", return_value=small_data), \
                         patch.object(experiment, "EXPERIMENT_DIRECTORY", temporary):
                        ensemble, common, rare, gate = experiment.run_experiment(settings)
                        expected = ensemble(small_data[2]).numpy()
                        for expert in (common, rare):
                            self.assertEqual(expert.output_shape[-1], 2)
                            # A trained scale head must no longer have its all-zero initialization.
                            self.assertTrue(any(np.any(w != 0) for w in expert.get_layer(f"{expert.name}_raw_log_scale").get_weights()))
                        loaded, *_ = experiment.run_experiment(replace(settings, load_saved_model=True))
                        np.testing.assert_allclose(loaded(small_data[2]), expected, atol=1e-6)
                        results = json.loads((temporary / "saved_results" / f"{settings.run_name}.json").read_text())
                        self.assertTrue(all(np.isfinite(v) for v in results["test"].values()))
                        self.assertEqual(results["quality_mode"], settings.quality_mode)
                        # Reject the other quality policy rather than silently loading it.
                        other_mode = "uncertainty" if settings.use_density else "density_uncertainty"
                        with self.assertRaises(ValueError):
                            experiment.load_saved_ensemble(replace(settings, quality_mode=other_mode))


if __name__ == "__main__":
    unittest.main(verbosity=2)
