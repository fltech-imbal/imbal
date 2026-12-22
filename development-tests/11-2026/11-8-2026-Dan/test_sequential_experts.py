"""Regression checks for sample weighting, future-prefix labels, and lazy routing."""

import unittest
import importlib
import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sequential_ensemble_runner_sep_c import create_settings
from sep_c_metrics import RARE_THRESHOLD, compare_second_expert
from sep_c_models import SequentialEnsemble, router_inputs
from sep_c_training import (
    ValidationFold, error_weights, expert_weights, fit_for_validation, router_fit_weights, router_targets,
    router_weights, select_experts,
)
from sequential_rarity import rarity_grid


class SequentialExpertTests(unittest.TestCase):
    def test_held_out_comparison_counts_ties_and_uses_best_prefix_for_each_row(self):
        targets = np.array([0, 3, 4, 5])
        first = np.array([0, 0, 3, 4])
        mean = np.array([2, 2, 2, 4])
        comparison = compare_second_expert(targets, first, mean)

        self.assertEqual(comparison["expert_1"]["common_mae"], 0)
        self.assertEqual(comparison["two_expert_mean"]["common_mae"], 2)
        self.assertAlmostEqual(comparison["two_expert_mean"]["rare_mae"], 4 / 3)
        self.assertAlmostEqual(comparison["oracle"]["aore"], (0.75 + 1) / 2)
        self.assertEqual(comparison["rare_improved"], 1)
        self.assertEqual(comparison["rare_worsened"], 1)
        self.assertEqual(comparison["rare_tied"], 1)
        self.assertEqual(comparison["median_rare_error_reduction"], 0)
        self.assertEqual(comparison["largest_share_of_rare_gains"], 1)

    def test_weights_sum_to_row_count_and_handle_perfect_fit(self):
        targets = np.array([[0], [1], [2]], dtype="float32")
        weights = error_weights(targets, np.zeros_like(targets))
        np.testing.assert_allclose(weights, [0, 0.6, 2.4])
        self.assertAlmostEqual(float(weights.sum()), len(targets))
        np.testing.assert_array_equal(error_weights(targets, targets), [1, 1, 1])

    def test_router_looks_past_a_worse_next_expert_and_stops_on_ties(self):
        targets = np.zeros((3, 1), dtype="float32")
        predictions = np.array([[1, 3, -4], [1, 1, 1], [0, 2, 1]], dtype="float32")
        np.testing.assert_array_equal(router_targets(targets, predictions, 1), [1, 0, 0])
        np.testing.assert_array_equal(router_targets(targets, predictions, 2), [1, 0, 0])

    def test_router_input_order_and_zero_placeholder(self):
        inputs = router_inputs(np.array([[7, 8]]), np.array([[2, 4]]))
        np.testing.assert_array_equal(inputs, [[7, 8, 2, 4, 3, 1, 0]])
        np.testing.assert_array_equal(router_inputs(np.array([[7]]), np.array([[2]])), [[7, 2, 2, 0, 0]])

    def test_optional_class_balance_handles_constant_labels(self):
        settings = replace(create_settings(), balance_router_classes=True)
        labels = np.array([0, 0, 0, 1])
        np.testing.assert_allclose(router_weights(labels, settings), [2 / 3, 2 / 3, 2 / 3, 2])
        self.assertIsNone(router_weights(np.ones(3), settings))

    def test_validation_uses_prefix_mean_and_rejects_a_subpercent_gain(self):
        features = np.arange(1, 5, dtype="float32").reshape(-1, 1)
        targets = np.zeros_like(features)
        folds = [
            ValidationFold(np.array(training), np.array(validation), np.empty((4, 0), dtype="float32"))
            for training, validation in [([0, 2], [1, 3]), ([1, 3], [0, 2])]
        ]
        # Prefix predictions become 1.0, 0.5, and 0.499 times the input.
        # The third improves MSE by less than 1% and must be discarded.
        scales = [1.0, 0.0, 0.497]
        fit_weights = []

        def fit(model, inputs, labels, weights, validation_data, settings):
            fit_weights.append(weights)
            return 1

        with patch("sep_c_training.build_expert", side_effect=lambda n, count, s: n), \
             patch("sep_c_training.fit_for_validation", side_effect=fit), \
             patch("sep_c_training.predict_in_batches",
                   side_effect=lambda n, inputs, size: scales[n - 1] * inputs):
            epochs, history = select_experts(features, targets, folds, 42, create_settings())

        self.assertEqual(epochs, [1, 1])
        self.assertEqual([step["accepted"] for step in history], [True, True, False])
        self.assertIsNone(history[1]["held_out_comparison"]["two_expert_mean"]["aore"])
        self.assertEqual(history[1]["held_out_comparison"]["expert_1"]["overall_mse"], 7.5)
        self.assertEqual(fit_weights[:2], [None, None])
        for index, fold in enumerate(folds):
            self.assertEqual(fold.predictions.shape, (4, 2))
            expected = np.square(features[fold.training_indices].ravel())
            np.testing.assert_allclose(fit_weights[2 + index], expected / expected.mean())

    def test_residual_selection_keeps_nonworsening_experts_and_stops_below_one_percent(self):
        features = np.arange(200, dtype="float32").reshape(-1, 1)
        targets = np.zeros_like(features)
        even = np.arange(0, len(features), 2)
        odd = even + 1

        # Expert 1 misses by one on every row. Correcting one row reduces MSE
        # by 0.5%, and correcting two reduces it by exactly 1%.
        for corrected, delta, expected in [
            (1, -1, [True, True]),
            (0, 0, [True, True]),
            (1, 1, [True, False]),
            (2, -1, [True, True, False]),
        ]:
            def predict(number, inputs, batch_size):
                if number == 2:
                    return np.where(inputs < corrected, delta, 0).astype("float32")
                return np.ones_like(inputs)

            for mode in ("residual_ones", "residual_weighted"):
                with self.subTest(mode=mode, corrected=corrected, delta=delta):
                    settings = replace(create_settings(), expert_mode=mode)
                    folds = [ValidationFold(train, val, np.empty((200, 0), dtype="float32"))
                             for train, val in ((even, odd), (odd, even))]
                    with patch("sep_c_training.build_expert", side_effect=lambda n, *args: n), \
                         patch("sep_c_training.fit_for_validation", return_value=1), \
                         patch("sep_c_training.predict_in_batches", side_effect=predict), \
                         patch("builtins.print") as output:
                        epochs, history = select_experts(features, targets, folds, 42, settings)

                    self.assertEqual([step["accepted"] for step in history], expected)
                    messages = "\n".join(str(call.args[0]) for call in output.call_args_list)
                    self.assertIn("stopping ensemble growth" if all(expected) else "worsened", messages)
                    self.assertEqual(len(epochs), sum(expected))
                    for fold in folds:
                        self.assertEqual(fold.predictions.shape[1], sum(expected))

    def test_only_continuing_rows_reach_later_experts(self):
        calls = []

        def expert(offset):
            def predict(features, training=False):
                calls.append(features[:, 0].tolist())
                return features[:, :1] + offset
            return predict

        def first_router(inputs, training=False):
            return (inputs[:, :1] != 1).astype("float32")

        def second_router(inputs, training=False):
            # Include the row exactly on the decision threshold.
            return (inputs[:, :1] == 2).astype("float32") * 0.5

        ensemble = SequentialEnsemble(
            [expert(0), expert(2), expert(4)], [first_router, second_router], 0.5, 128
        )
        features = np.arange(3, dtype="float32").reshape(-1, 1)
        np.testing.assert_array_equal(ensemble.predict(features).ravel(), [1, 1, 4])
        self.assertEqual(calls, [[0, 1, 2], [0, 2], [2]])
        np.testing.assert_array_equal(ensemble.predict_full(features).ravel(), [2, 3, 4])

    def test_expert_and_router_normalize_product_to_row_count(self):
        targets = np.array([[0.], [1.], [3.]])
        settings = replace(create_settings(), expert_mode="residual_class", rarity_candidates=(4.,))
        rarity = rarity_grid(targets, settings.expert_mode, [4.], RARE_THRESHOLD)[4.]
        np.testing.assert_allclose(rarity, [0.5, 0.5, 2.0])
        np.testing.assert_allclose(expert_weights(targets, np.empty((3, 0)), settings, rarity), rarity)
        # The two experts sum to [0, 0, 1], so squared errors are [0, 1, 4].
        prefix = np.array([[1., -1.], [2., -2.], [3., -2.]])
        product = np.array([0., 0.3, 4.8])
        expected = product / product.mean()
        weights = expert_weights(targets, prefix, settings, rarity)
        np.testing.assert_allclose(weights, expected)
        self.assertAlmostEqual(float(weights.sum()), len(targets))
        np.testing.assert_allclose(router_fit_weights(np.array([0, 1, 0]), targets, prefix,
                                                     settings, rarity), expected)
        # A perfect previous sum falls back to uniform error weights.
        np.testing.assert_allclose(expert_weights(targets, targets, settings, rarity), rarity)

    def test_rarity_experts_stop_on_aore_and_keep_exactly_half_percent(self):
        from residual_class_weights_sep_c import create_settings as class_settings
        from residual_reciprocal_sep_c import create_settings as reciprocal_settings

        self.assertEqual(class_settings().minimum_relative_improvement, 0.005)
        self.assertEqual(reciprocal_settings().minimum_relative_improvement, 0.005)
        features = np.arange(200).reshape(-1, 1)
        targets = (3 * (features % 2)).astype("float32")
        settings = replace(class_settings(),
                           rarity_candidates=(1., 4.), maximum_experts=2)
        for corrected_common_rows, accept in ((-1, False), (0, False), (1, False), (2, True), (4, True)):
            # One corrected common row improves AORE by 0.25%; two by exactly 0.5%.
            folds = [ValidationFold(train, val, np.empty((200, 0))) for train, val in
                     ((np.arange(100), np.arange(100, 200)), (np.arange(100, 200), np.arange(100)))]

            def predict(number, inputs, batch_size):
                if number == 1:
                    return 3 * (inputs % 2) - 1
                return (np.sign(corrected_common_rows)
                        * ((inputs % 2 == 0) & (inputs < 2 * abs(corrected_common_rows)))).astype(float)

            with self.subTest(corrected=corrected_common_rows), \
                 patch("sep_c_training.build_expert", side_effect=lambda number, *args: number), \
                 patch("sep_c_training.fit_for_validation", return_value=1), \
                 patch("sep_c_training.predict_in_batches", side_effect=predict), \
                 patch("builtins.print") as output:
                epochs, history = select_experts(features, targets, folds, 42, settings)
                self.assertEqual(history[1]["accepted"], accept)
                self.assertEqual(len(epochs), 1 + int(accept))
                messages = "\n".join(str(call.args[0]) for call in output.call_args_list)
                if corrected_common_rows < 0:
                    self.assertIn("validation aore worsened", messages)
                elif not accept:
                    self.assertIn("Stopping ensemble growth and rejecting expert 2", messages)
                    self.assertIn("below the required 0.5%", messages)
                else:
                    self.assertIn("reached the maximum of 2 experts", messages)
                # Both Expert 1 trials tied. Restore the first trial's weights.
                self.assertEqual(history[0]["rarity_search"]["selected_value"], 1.)
                for fold in folds:
                    np.testing.assert_array_equal(fold.rarity, np.ones(100))
                    self.assertEqual(fold.predictions.shape[1], len(epochs))

    def test_validation_fit_reports_early_stop_and_epoch_limit(self):
        settings = replace(create_settings(), maximum_epochs=3, early_stopping_patience=2)
        for losses, stopped_epoch, reason in (
            ([1., 1., 1.], 2, "validation loss did not improve for 2 epochs"),
            ([1., 0.8, 0.6], 0, "reaching the epoch limit (3)"),
        ):
            with self.subTest(reason=reason):
                model = Mock()
                model.name = "expert_2"

                def fit(*args, **kwargs):
                    kwargs["callbacks"][0].stopped_epoch = stopped_epoch
                    return SimpleNamespace(history={"val_loss": losses})

                model.fit.side_effect = fit
                with patch("builtins.print") as output:
                    epoch = fit_for_validation(model, None, None, None, None, settings)
                self.assertEqual(epoch, int(np.argmin(losses) + 1))
                message = output.call_args.args[0]
                self.assertIn("expert_2: training stopped", message)
                self.assertIn(reason, message)
                if stopped_epoch:
                    self.assertIn("restored best weights", message)


class EnsembleValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = []
        root = Path(__file__).resolve().parent.parent
        for dataset, folder in (("sep_c", "11-8-2026-Dan"), ("sep_e", "11-9-2026-Dan")):
            directory = root / folder
            sys.path.insert(0, str(directory))
            cls.modules.append((
                dataset, directory,
                importlib.import_module(f"{dataset}_training"),
                importlib.import_module(f"sequential_ensemble_validation_runner_{dataset}"),
                importlib.import_module(f"{dataset}_experiment"),
                importlib.import_module(f"{dataset}_models"),
            ))

    def test_monitor_selects_and_restores_complementary_checkpoint(self):
        # Exercise real Keras EarlyStopping with deterministic epoch predictions.
        from tensorflow import keras

        class ScriptedModel:
            name = "expert_2"

            def __init__(self):
                self.value, self.stop_training = 0., False

            def get_weights(self):
                return [np.array([self.value])]

            def set_weights(self, weights):
                self.value = float(weights[0][0])

            def __call__(self, features, training=False):
                return np.full((len(features), 1), self.value, dtype="float32")

            def fit(self, *args, **kwargs):
                history = keras.callbacks.History()
                callbacks = keras.callbacks.CallbackList([*kwargs["callbacks"], history], model=self)
                callbacks.on_train_begin()
                for epoch, prediction in enumerate([10., 14., 16.][:kwargs["epochs"]]):
                    self.value = prediction
                    logs = {"val_loss": (prediction - 10.) ** 2}
                    callbacks.on_epoch_end(epoch, logs)
                    if self.stop_training:
                        break
                callbacks.on_train_end()
                return history

        x, y = np.zeros((2, 1), dtype="float32"), np.full((2, 1), 10., dtype="float32")
        for dataset, _, training, runner, _, _ in self.modules:
            for cap, previous, expected_epoch, expected_prediction in (
                (3, np.full((2, 1), 6.), 2, 14.),
                (3, np.empty((2, 0)), 1, 10.),
                (3, None, 1, 10.),  # Router/legacy path ignores the expert setting.
                (2, np.full((2, 1), 6.), 2, 14.),  # Restore at epoch limit too.
            ):
                with self.subTest(dataset=dataset, cap=cap, previous=previous):
                    settings = replace(runner.create_settings(), maximum_epochs=cap,
                                       early_stopping_patience=1)
                    model, selection = ScriptedModel(), {}
                    with redirect_stdout(io.StringIO()):
                        epoch = training.fit_for_validation(
                            model, x, y, None, (x, y), settings,
                            previous_validation_predictions=previous, selection=selection)
                    self.assertEqual(epoch, expected_epoch)
                    self.assertEqual(model.value, expected_prediction)
                    self.assertEqual(selection["best_epoch"], expected_epoch)
                    self.assertEqual(selection["monitor"],
                                     "val_loss" if previous is None else "val_ensemble_mse")
                    if previous is not None and previous.shape[1]:
                        np.testing.assert_allclose(selection["val_ensemble_mse"],
                                                   [4., 0., 1.][:cap])
                        self.assertEqual(selection["val_loss"][expected_epoch - 1], 16.)

    def test_mean_counts_all_experts_and_freezes_cached_predictions(self):
        for dataset, _, training, _, _, _ in self.modules:
            with self.subTest(dataset=dataset):
                x, y = np.zeros((2, 1)), np.full((2, 1), 10.)
                previous = np.tile([2., 6.], (2, 1))
                callback = training.EnsembleValidationMSE((x, y), previous, 128)
                previous[:] = 99.  # The cached fold predictions must be a snapshot.
                callback.set_model(lambda features, training=False: np.full((len(features), 1), 22.))
                logs = {"val_loss": 144.}
                callback.on_epoch_end(0, logs)
                self.assertEqual(logs["val_ensemble_mse"], 0.)
                with self.assertRaises(ValueError):
                    training.EnsembleValidationMSE((x, y), np.zeros((3, 1)), 128)
                with patch.object(training, "predict_in_batches",
                                  return_value=np.full((2, 1), np.nan)):
                    with self.assertRaises(ValueError):
                        callback.on_epoch_end(1, {})

    def test_candidate_monitor_receives_only_fold_validation_rows(self):
        for dataset, _, training, runner, _, _ in self.modules:
            with self.subTest(dataset=dataset):
                x = np.arange(4, dtype="float32").reshape(-1, 1)
                y = x + 3
                folds = [training.ValidationFold(np.array(a), np.array(b), x + 10)
                         for a, b in (([0, 2], [1, 3]), ([1, 3], [0, 2]))]
                observed = []

                def fit(model, features, targets, weights, validation_data, settings, **options):
                    observed.append((features.copy(), validation_data,
                                     options["previous_validation_predictions"].copy()))
                    options["selection"].update(best_epoch=2, epochs_run=3,
                                                monitor="val_ensemble_mse",
                                                val_loss=[3., 4., 5.],
                                                val_ensemble_mse=[2., 1., 3.])
                    return 2

                with patch.object(training, "build_expert", return_value=object()), \
                     patch.object(training, "fit_for_validation", side_effect=fit), \
                     patch.object(training, "predict_in_batches", return_value=y), \
                     redirect_stdout(io.StringIO()):
                    candidate = training.fit_expert_candidate(
                        x, y, folds, 42, runner.create_settings(), 2)
                for fold, (train_x, validation, previous) in zip(folds, observed):
                    np.testing.assert_array_equal(train_x, x[fold.training_indices])
                    np.testing.assert_array_equal(validation[0], x[fold.validation_indices])
                    np.testing.assert_array_equal(validation[1], y[fold.validation_indices])
                    np.testing.assert_array_equal(previous, (x + 10)[fold.validation_indices])
                    np.testing.assert_array_equal(fold.predictions, x + 10)
                self.assertEqual(candidate.epochs, 2)
                self.assertEqual([row["fold"] for row in candidate.fold_selection], [1, 2])
                np.testing.assert_allclose(candidate.validation_predictions, (x + 6.5).ravel())

    def test_runners_are_directly_runnable_with_separate_outputs(self):
        for dataset, directory, _, runner, experiment, _ in self.modules:
            with self.subTest(dataset=dataset):
                original = importlib.import_module(f"sequential_ensemble_runner_{dataset}").create_settings()
                settings = runner.create_settings()
                self.assertEqual(original.expert_epoch_selection, "standalone")
                self.assertEqual(settings.expert_epoch_selection, "ensemble_mean")
                self.assertFalse(settings.load_saved_model)
                self.assertFalse(settings.residual)
                self.assertNotEqual(settings.model_directory, original.model_directory)
                self.assertNotEqual(settings.result_path, original.result_path)
                for name in ("seeds", "fold_count", "maximum_epochs", "early_stopping_patience",
                             "learning_rate", "training_batch_size", "maximum_experts",
                             "minimum_relative_improvement", "data_directory"):
                    self.assertEqual(getattr(settings, name), getattr(original, name))
                with self.assertRaises(ValueError):
                    replace(settings, expert_mode="residual_ones")
                with self.assertRaises(ValueError):
                    replace(settings, expert_epoch_selection="typo")
                sentinel = (object(), object(), object())
                loader = f"load_{dataset}_dataset"
                with patch.object(experiment, loader, return_value=sentinel) as load, \
                     patch.object(experiment, "run_experiment") as run, \
                     redirect_stdout(io.StringIO()):
                    runpy.run_path(str(directory / f"sequential_ensemble_validation_runner_{dataset}.py"),
                                   run_name="__main__")
                load.assert_called_once_with(settings.data_directory)
                run.assert_called_once_with(settings, *sentinel)

    def test_tiny_runs_save_curves_and_reload_models_for_both_datasets(self):
        from tensorflow import keras
        for dataset, _, _, runner, experiment, models in self.modules:
            with self.subTest(dataset=dataset), TemporaryDirectory() as temporary:
                keras.backend.clear_session()
                rng = np.random.default_rng(12)
                x = rng.normal(size=(24, 3)).astype("float32")
                y = (3. + x[:, :1] * 0.1).astype("float32")
                settings = replace(runner.create_settings(), experiment_directory=Path(temporary),
                                   seeds=(42,), fold_count=2, maximum_epochs=2,
                                   early_stopping_patience=1, maximum_experts=2)
                with redirect_stdout(io.StringIO()):
                    ensemble = experiment.run_experiment(
                        settings, (x[:16], y[:16]), (x[16:], y[16:]), {"synthetic": True})
                saved = json.loads(settings.result_path.read_text())
                history = saved["runs"][0]["validation_history"]
                self.assertEqual(len(history), 2)
                for candidate in history:
                    self.assertGreaterEqual(candidate["refit_epochs"], 1)
                    self.assertEqual(len(candidate["fold_selection"]), 2)
                    for fold in candidate["fold_selection"]:
                        self.assertEqual(fold["monitor"], "val_ensemble_mse")
                        self.assertEqual(fold["best_epoch"],
                                         int(np.argmin(fold["val_ensemble_mse"]) + 1))
                        self.assertEqual(len(fold["val_loss"]), fold["epochs_run"])
                for fold in history[0]["fold_selection"]:
                    np.testing.assert_array_equal(fold["val_loss"], fold["val_ensemble_mse"])
                reloaded, metadata = models.SequentialEnsemble.load(
                    settings.model_directory / "median.zip")
                self.assertEqual(metadata["settings"]["expert_epoch_selection"], "ensemble_mean")
                np.testing.assert_allclose(ensemble.predict_full(x), reloaded.predict_full(x))
                self.assertEqual(set(saved["runs"][0]["test"]), {"routed", "full_mean"})


if __name__ == "__main__":
    unittest.main()
