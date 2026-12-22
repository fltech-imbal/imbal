"""Loss parity, frozen-expert checks, and short real-data training/reload checks."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import ast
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

import sep_c_ensemble_pcc as experiment
from sep_c_models import LaplaceNLL, build_expert, build_gate
from sep_c_settings import DATA_DIRECTORY, EXPERIMENT_DIRECTORY
from sep_c_training import ExpertPredictionCache, pack_expert_targets


def entry_module():
    path = EXPERIMENT_DIRECTORY / "gated-ensemble-regression-gate-sep-c-density-uncertainty-ensemble-pcc.py"
    spec = importlib.util.spec_from_file_location("sep_c_pcc_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def old_loss_class():
    # Extract only the old loss, avoiding the old script's top-level training.
    path = (EXPERIMENT_DIRECTORY.parents[1] / "10-2026" / "10-7-2026-Dan" /
            "gated-ensemble-regression-gate-with-density-trust-sep-c-pseudolabeled-both-experts-pcc.py")
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExpertMSEPCCLoss")
    node.decorator_list = []
    namespace = {"tf": tf, "keras": keras, "PCC_EPSILON": 1e-7}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["ExpertMSEPCCLoss"]


class EnsemblePCCTests(unittest.TestCase):
    def test_entry_and_loss_parity_with_october(self):
        settings = entry_module().create_settings()
        self.assertEqual(settings.pcc_weight, 2.0)
        self.assertTrue(settings.regression_gate and settings.use_density)
        self.assertTrue(settings.run_name.endswith("_ensemble_pcc"))
        self.assertEqual(settings.model_directory.name, settings.run_name)
        for invalid in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replace(settings, pcc_weight=invalid)
        with self.assertRaises(ValueError):
            replace(settings, regression_gate=False)
        old_loss = old_loss_class()
        cases = [
            ([1., 2., 5., 9.], [2., 1., 8., 4.], [.2, 2., .5, 3.]),
            ([1., 2., 5.], [1., 2., 5.], [1., 1., 1.]),
            ([1., 2., 5.], [5., 2., 1.], [1., 1., 1.]),
            ([2., 2., 2.], [1., 3., 4.], [1., 2., 3.]),
            ([1., 2., 3.], [2., 2., 2.], [1., 2., 3.]),
            ([3.], [2.], [1.]),
            ([1., 2., 3.], [2., 4., 8.], [0., 0., 1.]),
            ([0., 1e-5, 2e-5], [0., 2e-5, 1e-5], [1., 1., 1.]),
        ]
        for pcc_weight in (0.0, 2.0, 0.5):
            for targets, predictions, weights in cases:
                packed = pack_expert_targets(targets, weights)
                predicted = tf.Variable(np.asarray(predictions, dtype="float32")[:, None])
                with tf.GradientTape(persistent=True) as tape:
                    old_value = old_loss(pcc_weight=pcc_weight)(packed, predicted)
                    new_value = experiment.EnsembleMSEPCCLoss(pcc_weight)(packed, predicted)
                old_gradient = tape.gradient(old_value, predicted).numpy()
                new_gradient = tape.gradient(new_value, predicted).numpy()
                self.assertTrue(np.isfinite(new_value.numpy()))
                self.assertTrue(np.all(np.isfinite(new_gradient)))
                np.testing.assert_allclose(new_value, old_value, rtol=1e-6)
                np.testing.assert_allclose(new_gradient, old_gradient, rtol=1e-6)
                del tape
        restored = keras.losses.deserialize(keras.losses.serialize(experiment.EnsembleMSEPCCLoss(0.5)))
        self.assertEqual(restored.pcc_weight, 0.5)

    def test_pcc_reaches_gate_and_experts_stay_fixed(self):
        keras.utils.set_random_seed(17)
        settings = entry_module().create_settings()
        x = np.random.default_rng(17).normal(size=(8, 3)).astype("float32")
        y = np.array([0., 1., .5, 3., 2., 4., 1.5, 5.], dtype="float32")[:, None]
        experts = [build_expert(name, 3, settings) for name in ("common_expert", "rare_expert")]
        for expert in experts:
            self.assertIsInstance(expert.loss, LaplaceNLL)
            expert.train_on_batch(x, pack_expert_targets(y))
            expert.trainable = False
        before_experts = [expert.get_weights() for expert in experts]
        # Use real expert predictions with fixed nonuniform qualities to isolate
        # the gate's PCC gradient from density estimation.
        predictions = np.column_stack([expert(x).numpy()[:, 0] for expert in experts])
        cache = ExpertPredictionCache(predictions, np.tile([0.3, 1.2], (len(x), 1)).astype("float32"))
        gate = build_gate(3, settings)
        trainer = experiment.build_pcc_gate_trainer(gate, 3, settings)
        self.assertEqual({id(v) for v in trainer.trainable_variables},
                         {id(v) for v in gate.trainable_variables})
        inputs = cache.training_inputs(x, slice(None), settings)
        packed = pack_expert_targets(y, np.linspace(.5, 2., len(x)))
        with tf.GradientTape() as tape:
            output = trainer(inputs)
            penalty = (experiment.EnsembleMSEPCCLoss(2.0)(packed, output) -
                       experiment.EnsembleMSEPCCLoss(0.0)(packed, output))
        gradients = tape.gradient(penalty, gate.trainable_variables)
        self.assertTrue(all(g is not None and np.all(np.isfinite(g)) for g in gradients))
        self.assertTrue(any(np.any(g.numpy() != 0) for g in gradients))
        before_gate = gate.get_weights()
        trainer.train_on_batch(inputs, packed)
        self.assertTrue(any(np.any(a != b) for a, b in zip(before_gate, gate.get_weights())))
        for expert, original in zip(experts, before_experts):
            for before, after in zip(original, expert.get_weights()):
                np.testing.assert_array_equal(before, after)

    def test_gate_batches_shuffle_each_epoch_with_aligned_weights(self):
        # The full SEP-C data stores rare rows last. The old tiny smoke test
        # did not expose the long sequence of common-only batches this causes.
        keras.utils.set_random_seed(42)
        settings = replace(entry_module().create_settings(), training_batch_size=8)
        x = np.arange(72, dtype="float32").reshape(-1, 1) / 72
        y = np.arange(72, dtype="float32")[:, None]
        weights = np.linspace(1., 20., len(y), dtype="float32")
        cache = ExpertPredictionCache(np.column_stack((x[:, 0], x[:, 0] + 1)),
                                      np.ones((len(x), 2), dtype="float32"))
        gate = build_gate(1, settings)
        trainer = experiment.build_pcc_gate_trainer(gate, 1, settings)
        batches = []

        class RecordingLoss(experiment.EnsembleMSEPCCLoss):
            def call(self, y_true, y_pred):
                batches.append(y_true.numpy().copy())
                return super().call(y_true, y_pred)

        trainer.compile(optimizer=keras.optimizers.Adam(settings.learning_rate),
                        loss=RecordingLoss(), run_eagerly=True)
        with patch.object(experiment, "build_pcc_gate_trainer", return_value=trainer), \
             patch.object(experiment, "reciprocal_weights", return_value=weights):
            experiment.fit_pcc_gate(gate, x, y, cache, slice(None), .6, 2,
                                    np.ones(len(y)), settings)
        self.assertEqual(len(batches), 18)
        first, second = (np.concatenate(batches[start:start + 9]) for start in (0, 9))
        for epoch in (first, second):
            np.testing.assert_array_equal(np.sort(epoch[:, 0]), y[:, 0])
            np.testing.assert_allclose(epoch[:, 1], weights[epoch[:, 0].astype(int)])
            self.assertFalse(np.array_equal(epoch[:, 0], y[:, 0]))
        self.assertFalse(np.array_equal(first[:, 0], second[:, 0]))
        # Rare rows (the last eight) must no longer be confined to the last batch.
        self.assertGreater(sum(np.any(batch[:, 0] >= 64) for batch in batches[:9]), 1)

    def test_short_real_data_pipeline_and_reload(self):
        x, y, xt, yt = experiment.load_sep_c_dataset(DATA_DIRECTORY)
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
        real_train_experts = experiment.train_experts
        frozen_weights = []

        def capture_experts(*args):
            experts = real_train_experts(*args)
            for expert in experts:
                self.assertIsInstance(expert.loss, LaplaceNLL)
                self.assertFalse(expert.trainable)
                frozen_weights.append(expert.get_weights())
            return experts

        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            settings = replace(entry_module().create_settings(), fold_count=2, maximum_epochs=1,
                               early_stopping_patience=1, training_batch_size=16,
                               alpha_candidates=(0.5,), subbin_balance_tolerance=0.0,
                               saved_model_directory=temporary / "models")
            with patch.object(experiment, "load_sep_c_dataset", return_value=small_data), \
                 patch.object(experiment, "EXPERIMENT_DIRECTORY", temporary), \
                 patch.object(experiment, "train_experts", side_effect=capture_experts):
                ensemble, common, rare, gate = experiment.run_experiment(settings)
                for expert, original in zip((common, rare), frozen_weights):
                    for before, after in zip(original, expert.get_weights()):
                        np.testing.assert_array_equal(before, after)
                expected = ensemble(small_data[2]).numpy()
                cache = experiment.create_prediction_cache(common, rare, small_data[2],
                    experiment.load_saved_ensemble(settings)[-1], settings)
                trainer = experiment.build_pcc_gate_trainer(gate, x.shape[1], settings)
                np.testing.assert_allclose(trainer(cache.training_inputs(small_data[2], slice(None), settings)),
                                           expected, atol=1e-6)
                loaded, *_ = experiment.run_experiment(replace(settings, load_saved_model=True))
                np.testing.assert_allclose(loaded(small_data[2]), expected, atol=1e-6)
                with self.assertRaises(ValueError):
                    experiment.run_experiment(replace(settings, load_saved_model=True, pcc_weight=0.5))
            results = json.loads((temporary / "saved_results" / f"{settings.run_name}.json").read_text())
            self.assertEqual(results["gate_loss"], "weighted_mse_plus_pcc")
            self.assertEqual(results["expert_loss"], "laplace_nll")
            self.assertEqual(results["pcc_weight"], 2.0)
            self.assertTrue(results["experts_frozen_during_gate_training"])
            self.assertTrue(results["gate_shuffle"])
            self.assertTrue(all(v is None or np.isfinite(v) for v in results["test"].values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
