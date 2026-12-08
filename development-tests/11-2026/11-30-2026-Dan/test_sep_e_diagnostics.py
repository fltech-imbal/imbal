"""Numerical and evaluation-only regression checks; no training required."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd

from sep_e_diagnostics import comparison_summary, prediction_rows, top_rare_rows, training_comparison
from sep_e_experiment import run_experiment
from sep_e_models import SequentialEnsemble
from sep_e_settings import ExperimentSettings


class Expert:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, features, training=False):
        return features[:, :1] + self.offset


class Profile:
    def __init__(self, quality):
        self.value = quality

    def quality(self, predictions):
        return np.full(len(predictions), self.value)


class Router:
    def __init__(self, cutoff):
        self.cutoff = cutoff

    def __call__(self, features, training=False):
        return np.where(features[:, :1] >= self.cutoff, .8, .2)


class DiagnosticsTests(unittest.TestCase):
    def test_trust_pair_and_actual_routing_are_distinct(self):
        ensemble = SequentialEnsemble([Expert(1), Expert(3), Expert(5)],
                                      [Profile(.2), Profile(.6), Profile(.4)],
                                      [Router(1), Router(2)])
        features = np.arange(3, dtype="float32").reshape(-1, 1)
        rows, _ = prediction_rows(ensemble, (features, np.full((3, 1), 4.)))
        np.testing.assert_allclose(rows.e1_trust, .2)
        np.testing.assert_allclose(rows.e2_trust, .6)
        np.testing.assert_allclose(rows.e2_pair_weight, .75)
        np.testing.assert_allclose(rows.pair_prediction, [2.5, 3.5, 4.5])
        np.testing.assert_array_equal(rows.visited_experts, [1, 2, 3])
        np.testing.assert_allclose(rows.final_prediction, [1, 3.5, 16 / 3])
        self.assertEqual(rows.loc[0, "e2_routed_weight"], 0)
        self.assertAlmostEqual(rows.loc[1, "e2_routed_weight"], .75)
        self.assertFalse(rows.loc[0, "e2_visited"])
        self.assertTrue(np.isnan(rows.loc[0, "router_2_continue"]))
        self.assertEqual(rows.loc[0, "e2_error_reduction"], 2)

    def test_one_expert_has_trust_but_no_fabricated_second_expert(self):
        ensemble = SequentialEnsemble([Expert(1)], [Profile(.2)], [])
        rows, _ = prediction_rows(ensemble, (np.zeros((2, 1)), np.full((2, 1), 3.)))
        np.testing.assert_allclose(rows.e1_routed_weight, 1)
        self.assertNotIn("e2_prediction", rows)
        self.assertNotIn("router_1_continue", rows)

    def test_top_errors_are_rare_only_with_stable_ties(self):
        rows = pd.DataFrame({"rare": [True, False, True, True], "error": [5, 99, 5, 2]})
        self.assertEqual(list(top_rare_rows(rows, "error", 5).index), [0, 2, 3])
        self.assertTrue(top_rare_rows(rows, "error", 0).empty)

    def test_weighted_summary_uses_archived_mass_and_population_denominator(self):
        result = comparison_summary(np.array([0., 3.]), np.array([1., 5.]),
                                    np.array([2., 4.]), "training", np.array([.5, 1.5]))
        self.assertEqual(result[1]["e2_training_weight_mass_fraction"], .75)
        self.assertEqual(result[1]["e1_mse_under_e2_weights"], 4)
        self.assertEqual(result[1]["e1_weighted_loss_contribution"], 3)
        self.assertEqual(result[1]["improved"], 1)
        self.assertEqual(result[0]["worsened"], 1)

    def test_training_weights_reject_misaligned_targets(self):
        profiles = [Profile(.2), Profile(.6)]
        profiles[1].training_targets = np.array([3., 4.])
        ensemble = SequentialEnsemble([Expert(1), Expert(2)], profiles, [Router(1)])
        with self.assertRaisesRegex(ValueError, "targets/order"):
            training_comparison(ensemble, (np.zeros((2, 1)), np.array([4., 3.])), 5)

    def test_saved_seed_evaluation_cannot_fall_through_to_training(self):
        settings = ExperimentSettings("test", "sep_e", load_saved_model=True,
                                      saved_evaluation_seeds=(42, 44))
        split = (np.zeros((1, 1)), np.array([[3.]]))
        ensemble = SequentialEnsemble([Expert(1)], [Profile(.2)], [])
        with patch("sep_e_experiment.load_saved_ensemble", side_effect=[(ensemble, 42), (ensemble, 44)]) as load, \
                patch("sep_e_experiment.report_rare_errors", return_value={}) as report, \
                patch("sep_e_experiment.print_metric_summary"), \
                patch("sep_e_experiment.train_ensemble", side_effect=AssertionError("Training forbidden")) as train, \
                redirect_stdout(io.StringIO()):
            run_experiment(settings, split, split, {})
        self.assertEqual([call.args[2] for call in load.call_args_list], [42, 44])
        self.assertEqual([call.args[-1] for call in report.call_args_list], [42, 44])
        train.assert_not_called()
        with self.assertRaisesRegex(ValueError, "load_saved_model=True"):
            ExperimentSettings("test", "sep_e", saved_evaluation_seeds=(42,))


if __name__ == "__main__":
    unittest.main()
