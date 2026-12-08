"""Exercise both diagnostic runners with fake fit calls; never train real models."""

import importlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = {"sep_c": ROOT / "11-29-2026-Dan", "sep_e": ROOT / "11-30-2026-Dan"}
for directory in DIRECTORIES.values():
    sys.path.insert(0, str(directory))


class FakeExpert:
    """Deterministic inference and callback execution, without an optimizer."""
    fits = []

    def __init__(self, number, frozen=False):
        self.name, self.offset = f"expert_{number}", .5 if number == 1 else 4.
        self.trainable, self.stop_training, self.frozen = not frozen, False, frozen

    def __call__(self, features, training=False):
        return np.asarray(features[:, :1], dtype="float32") + self.offset

    def get_weights(self):
        return [np.array([self.offset])]

    def set_weights(self, weights):
        self.offset = float(weights[0][0])

    def save(self, path):
        Path(path).write_text(json.dumps({"name": self.name, "offset": self.offset}))

    def fit(self, x, y, sample_weight, epochs, batch_size, shuffle, verbose,
            callbacks=(), validation_data=None):
        if self.frozen:
            raise AssertionError("Original expert must never be fit")
        # Test examples use x >= 100; neither fitting nor validation can see them.
        assert np.all(x < 100)
        if validation_data is not None:
            assert np.all(validation_data[0] < 100)
        self.fits.append((self.name, epochs, validation_data is not None))
        for callback in callbacks:
            callback.set_model(self)
            callback.set_params({"epochs": epochs, "steps": 1, "verbose": 0})
            callback.on_train_begin()
        losses = []
        for epoch in range(epochs):
            logs = {"loss": .3 / (epoch + 1), "val_loss": .2 / (epoch + 1)}
            losses.append(logs["val_loss"])
            for callback in callbacks:
                callback.on_epoch_end(epoch, logs)
        for callback in callbacks:
            callback.on_train_end()
        return SimpleNamespace(history={"val_loss": losses})


class CaptureTests(unittest.TestCase):
    def modules(self, ds):
        return (importlib.import_module(f"{ds}_capture"), importlib.import_module(f"{ds}_training"),
                importlib.import_module(f"{ds}_settings"))

    def test_capture_rejected_candidates_refit_and_outputs_for_both_scripts(self):
        for ds in DIRECTORIES:
            with self.subTest(dataset=ds), tempfile.TemporaryDirectory() as temporary:
                capture, training_module, settings_module = self.modules(ds)
                root = Path(temporary)
                settings = settings_module.ExperimentSettings(
                    run_name="unit", dataset=ds, experiment_directory=root, data_directory=root,
                    load_saved_model=True, capture_second_expert=True,
                    # Deliberately differ from metadata: replay must restore archived controls.
                    maximum_epochs=99, fold_count=5)
                archived = {key: getattr(settings, key) for key in capture.REPLAY_FIELDS}
                archived.update(fold_count=2, maximum_epochs=2, training_batch_size=4,
                                early_stopping_patience=0, prediction_batch_size=4)
                x = np.arange(8, dtype="float32").reshape(-1, 1)
                y = x.copy()
                test_x = np.array([[100.], [101.]], dtype="float32")
                test_y = np.array([[3.], [4.]], dtype="float32")
                profile = capture.build_density_profile(y, np.ones(8), settings)
                original = SimpleNamespace(experts=[FakeExpert(1, frozen=True)], density_profiles=[profile])
                metadata = {"seed": 43, "preprocessing": {"dataset": ds}, "settings": archived,
                            "validation_history": [{"expert_number": 1, "validation_mse": .25},
                                                   {"expert_number": 2, "validation_mse": 2.}]}
                settings.model_directory.mkdir(parents=True)
                settings.result_path.parent.mkdir(parents=True)
                archive = settings.model_directory / "median.zip"
                archive.write_bytes(b"untouched original archive")
                settings.result_path.write_text('{"median_seed": 43}')
                originals = {p: p.read_bytes() for p in [archive, settings.result_path]}
                FakeExpert.fits = []
                factory = lambda number, inputs, config: FakeExpert(number)
                with patch.object(capture.SequentialEnsemble, "load", return_value=(original, metadata)), \
                        patch.object(training_module, "build_expert", side_effect=factory), \
                        patch.object(capture, "build_expert", side_effect=factory), \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    result = capture.run_diagnostic_capture(settings, (x, y), (test_x, test_y), {"dataset": ds})
                self.assertIs(result, original)
                self.assertEqual(FakeExpert.fits, [("expert_1", 2, True)] * 2 +
                                 [("expert_2", 2, True)] * 2 + [("expert_2", 2, False)])
                self.assertFalse(original.experts[0].trainable)
                for path, content in originals.items():
                    self.assertEqual(path.read_bytes(), content)
                output = root / "diagnostics" / "unit"
                directory = next(output.iterdir())
                summary = json.loads((directory / "diagnostic.json").read_text())
                self.assertFalse(summary["validation_history"][1]["accepted"])
                self.assertEqual(summary["refit_epochs"], 2)
                for fold in (1, 2):
                    self.assertTrue((directory / f"fold_{fold}/expert_2/expert.keras").exists())
                    with np.load(directory / f"fold_{fold}/expert_2/samples.npz") as saved:
                        self.assertFalse(set(saved['training_indices']) & set(saved['validation_indices']))
                        np.testing.assert_allclose(saved['training_weights'].mean(), 1)
                self.assertTrue((directory / "diagnostic_expert_2.keras").exists())
                report = (settings.result_path.parent / "unit_expert_1_vs_2.txt").read_text()
                for label in ("Trust 1", "Trust 2", "Weight 1", "Weight 2", "E2 benefit", "Status: COMPLETE"):
                    self.assertIn(label, report)
                rows = pd.read_csv(directory / "test_predictions.csv")
                np.testing.assert_allclose(rows['Weight 1'] + rows['Weight 2'], 1)
                np.testing.assert_allclose(rows['Pair prediction'], rows['Expert 1'] * rows['Weight 1'] + rows['Expert 2'] * rows['Weight 2'])
                np.testing.assert_allclose(rows['E2 benefit'], rows['Error 1'] - rows['Error 2'])
                epochs = pd.read_csv(directory / "refit_epoch_losses.csv")
                self.assertEqual(set(epochs.split), {"training"})

    def test_runner_run_button_dispatches_diagnostics_from_any_working_directory(self):
        for ds, directory in DIRECTORIES.items():
            with self.subTest(dataset=ds):
                spec = importlib.util.spec_from_file_location(f"runner_{ds}", directory / f"sequential_weighted_kde_ensemble_runner_{ds}.py")
                runner = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(runner)
                settings = runner.create_settings()
                self.assertTrue(settings.capture_second_expert)
                self.assertTrue(settings.load_saved_model)
                self.assertEqual(settings.data_directory, directory)
                self.assertTrue((settings.model_directory / "median.zip").is_file())
                experiment = importlib.import_module(f"{ds}_experiment")
                capture = importlib.import_module(f"{ds}_capture")
                with patch.object(capture, "run_diagnostic_capture", return_value="diagnostic") as diagnostic, \
                        patch.object(experiment, "train_ensemble", side_effect=AssertionError("Original training path")):
                    self.assertEqual(experiment.run_experiment(settings, "training", "testing", {}), "diagnostic")
                    diagnostic.assert_called_once_with(settings, "training", "testing", {})

    def test_no_real_fit_on_preflight_schema_failure(self):
        for ds in DIRECTORIES:
            capture, _, settings_module = self.modules(ds)
            settings = settings_module.ExperimentSettings("unit", ds, load_saved_model=True, capture_second_expert=True)
            with patch.object(capture.SequentialEnsemble, "load", return_value=(None, {"preprocessing": {"wrong": 1}})), \
                    patch.object(capture, "_capture", side_effect=AssertionError("Must fail before fitting")):
                with self.assertRaisesRegex(ValueError, "schema"):
                    capture.run_diagnostic_capture(settings, None, None, {})

    def test_loss_accounting_and_zero_weight_region(self):
        capture, _, _ = self.modules("sep_e")
        rows = capture.loss_rows([0., 3.], [1., 5.], [2., 0.])
        self.assertEqual(rows[0]["weighted_mse"], 1.)
        self.assertEqual(rows[1]["weighted_loss_contribution"], 1.)
        self.assertIsNone(rows[2]["weighted_mse"])

    def test_local_copies_have_identical_diagnostic_logic(self):
        c = (DIRECTORIES['sep_c'] / 'sep_c_capture.py').read_text().replace('from sep_c_', 'from sep_e_')
        e = (DIRECTORIES['sep_e'] / 'sep_e_capture.py').read_text()
        self.assertEqual(c, e)


if __name__ == "__main__":
    unittest.main()
