"""MORE and KDE variant correctness checks, including temporary end-to-end runs."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from contextlib import redirect_stdout
from dataclasses import replace
import importlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity
import tensorflow as tf
from tensorflow import keras

from sep_e_data import load_dataset
from sep_e_experiment import load_saved, run_experiment, top_rare_rows
from sep_e_metrics import (RARE_THRESHOLD, bin_statistics, discrepancy_weights,
                              fit_discrepancy_profile, profile_density, profile_weights,
                              rare_mask, target_digest)
from sep_e_models import (MoreRegressor, RebalancedDense, load_model, loss_components,
                             save_model, sinusoidal_weight)
from sep_e_settings import ExperimentSettings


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


class KDEVariantTests(unittest.TestCase):
    def test_original_defaults_and_legacy_archive_compatibility(self):
        settings = importlib.import_module("more_runner_sep_e").create_settings()
        self.assertEqual(settings.discrepancy_mode, "bin_frequency")
        targets = np.array([0., 1., 3.])
        profile = fit_discrepancy_profile(targets, settings)
        np.testing.assert_array_equal(profile_weights(targets, profile),
                                      discrepancy_weights(targets, bin_statistics(targets)))
        legacy_metadata = {"preprocessing": {"dataset": "sep_e"}}
        sentinel = object()
        with patch("sep_e_experiment.load_model", return_value=(sentinel, legacy_metadata)):
            model, metadata = load_saved(settings, legacy_metadata["preprocessing"], "more")
            self.assertIs(model, sentinel)
            self.assertIs(metadata, legacy_metadata)
            with self.assertRaises(ValueError):
                load_saved(replace(settings, discrepancy_mode="kde"), legacy_metadata["preprocessing"], "more")

    def test_raw_density_ordering_and_mask_boundary(self):
        targets = np.array([0., 0., .01, .02, 1., RARE_THRESHOLD - 1e-10, RARE_THRESHOLD, 4.])
        settings = ExperimentSettings(discrepancy_mode="kde", kde_bandwidth=.2)
        profile = fit_discrepancy_profile(targets, settings)
        expected = np.exp(KernelDensity(bandwidth=.2).fit(targets[:, None]).score_samples(targets[:, None]))
        np.testing.assert_allclose(profile_density(targets, profile), expected)
        weights = profile_weights(targets, profile)
        self.assertGreater(weights[0], weights[4])
        masked_profile = fit_discrepancy_profile(targets, replace(settings, discrepancy_mode="kde_common_only"))
        masked = profile_weights(targets, masked_profile)
        np.testing.assert_array_equal(masked[~rare_mask(targets)], weights[~rare_mask(targets)])
        np.testing.assert_array_equal(masked[rare_mask(targets)], 0.)
        # Querying a different subset never refits the training distribution.
        np.testing.assert_array_equal(profile_weights(targets[-2:], profile), weights[-2:])

    def test_zero_rare_pi_keeps_mse_gradients_and_batch_denominator(self):
        full, general = tf.Variable([[2.], [4.]]), tf.Variable([[1.], [2.]])
        with tf.GradientTape() as tape:
            total, mse, discrepancy = loss_components([[0.], [0.]], full, general, [.8, 0.], 2.)
        full_gradient, general_gradient = tape.gradient(total, [full, general])
        self.assertAlmostEqual(float(mse), 10.)
        self.assertAlmostEqual(float(discrepancy), .4, places=6)
        np.testing.assert_allclose(full_gradient, [[3.6], [4.]], rtol=1e-6)
        np.testing.assert_allclose(general_gradient, [[-1.6], [0.]], rtol=1e-6)
        total, mse, discrepancy = loss_components([[0.], [0.]], full, general, [0., 0.], 2.)
        self.assertEqual(float(discrepancy), 0.)
        self.assertEqual(float(total), float(mse))

    def test_bandwidth_rule_and_invalid_settings(self):
        targets = np.array([0., .1, .2, 3.])
        profile = fit_discrepancy_profile(targets, ExperimentSettings(discrepancy_mode="kde"))
        self.assertAlmostEqual(profile["bandwidth"], max(1.06 * targets.std(ddof=1) * 4 ** (-.2), .05))
        for invalid in (0., -1., float("nan")):
            with self.assertRaises(ValueError):
                ExperimentSettings(kde_bandwidth=invalid)

    def test_top_rare_ranking_is_stable(self):
        rows = pd.DataFrame({"Target": [0., 3., 4., 5.], "Full abs error": [9., 2., 2., 1.]})
        self.assertEqual(list(top_rare_rows(rows, "Full abs error", 2).index), [1, 2])

    def test_real_dataset_loaders_and_local_runner_defaults(self):
        for dataset, width in (("sep_e", 156),):
            for mode in ("kde", "kde_common_only"):
                runner = importlib.import_module(f"more_runner_{dataset}_{mode}")
                settings = runner.create_settings()
                self.assertEqual((settings.dataset, settings.discrepancy_mode), (dataset, mode))
                self.assertEqual(settings.experiment_directory, Path(__file__).resolve().parent)
                self.assertFalse(settings.load_saved_model)
                self.assertEqual(settings.run_name, f"{dataset}_more_{mode}")
            training, testing, schema = load_dataset(settings)
            self.assertEqual(training[0].shape[1], width)
            self.assertEqual(testing[0].shape[1], width)
            self.assertEqual(schema["dataset"], dataset)
            self.assertTrue(rare_mask(training[1]).any())

    def test_both_variants_train_reload_and_table_outputs(self):
        rng = np.random.default_rng(11)
        features = rng.normal(size=(16, 4)).astype("float32")
        targets = np.array([-1., -.5, 0., .1, .2, .3, 1., 2., 2.4, 2.5, 3., 3.1, 3.2, 4., 4.5, 5.])[:, None]
        testing = (features[[0, 1, 10, 11]], targets[[0, 1, 10, 11]])
        for dataset in ("sep_e",):
            for mode in ("kde", "kde_common_only"):
                with self.subTest(dataset=dataset, mode=mode), TemporaryDirectory() as temporary:
                    settings = replace(importlib.import_module(f"more_runner_{dataset}_{mode}").create_settings(),
                                       experiment_directory=Path(temporary), seeds=(42,), fold_count=2,
                                       maximum_epochs=2, early_stopping_patience=0,
                                       hidden_units=(4, 3), training_batch_size=4)
                    schema = {"dataset": dataset, "test_fixture": True}
                    fitted_targets = []

                    def capture(values, config):
                        fitted_targets.append(np.asarray(values).copy())
                        return fit_discrepancy_profile(values, config)

                    with redirect_stdout(io.StringIO()), patch("sep_e_training.fit_discrepancy_profile", side_effect=capture):
                        model = run_experiment(settings, (features, targets), testing, schema)
                    self.assertEqual([len(values) for values in fitted_targets], [8, 8, 16])
                    # The two training subsets are complementary: neither sees its validation fold.
                    self.assertFalse(set(fitted_targets[0].ravel()) & set(fitted_targets[1].ravel()))
                    result = json.loads(settings.result_path.read_text())
                    self.assertTrue(result["complete"])
                    record = result["methods"]["more"]["runs"][0]
                    self.assertEqual(record["discrepancy_profile"]["training_target_sha256"], target_digest(targets))
                    for fold, values in zip(record["folds"], fitted_targets):
                        self.assertEqual(fold["discrepancy_profile"]["training_target_sha256"], target_digest(values))
                    table_dir = settings.result_path.parent / f"{settings.run_name}_tables"
                    rows = pd.read_csv(table_dir / "more_test_predictions.csv")
                    np.testing.assert_allclose(rows["BA benefit"], rows["General abs error"] - rows["Full abs error"])
                    if mode == "kde_common_only":
                        np.testing.assert_array_equal(rows.loc[rare_mask(rows.Target), "Pi"], 0.)
                    self.assertIn("Top 2 rare test errors", settings.report_path.read_text())
                    before = settings.result_path.read_bytes()
                    expected = np.asarray(model(testing[0]))
                    with redirect_stdout(io.StringIO()):
                        restored = run_experiment(replace(settings, load_saved_model=True), (features, targets), testing, schema)
                    np.testing.assert_allclose(restored(testing[0]), expected, atol=1e-7)
                    self.assertEqual(settings.result_path.read_bytes(), before)
                    self.assertIn("Loaded more, median seed 42", settings.report_path.read_text())
                    with self.assertRaises(FileExistsError):
                        run_experiment(settings, (features, targets), testing, schema)
                    # Do not silently report an archive under the other experiment's label.
                    other = "kde" if mode == "kde_common_only" else "kde_common_only"
                    with self.assertRaises(ValueError):
                        run_experiment(replace(settings, load_saved_model=True, discrepancy_mode=other),
                                       (features, targets), testing, schema)


if __name__ == "__main__":
    unittest.main(verbosity=2)
