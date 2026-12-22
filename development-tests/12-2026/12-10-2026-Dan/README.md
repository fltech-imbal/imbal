# December 10: SEP-E gates with uncertainty quality

Open one of these scripts in PyCharm and press **Run**, using the project's
`.venv` interpreter. No arguments or special working directory are needed.

| Gate | Quality | Run this script |
| --- | --- | --- |
| Classification | Density + uncertainty | [gated-ensemble-classification-gate-sep-e-density-uncertainty.py](gated-ensemble-classification-gate-sep-e-density-uncertainty.py) |
| Classification | Uncertainty alone | [gated-ensemble-classification-gate-sep-e-uncertainty.py](gated-ensemble-classification-gate-sep-e-uncertainty.py) |
| Regression | Density + uncertainty | [gated-ensemble-regression-gate-sep-e-density-uncertainty.py](gated-ensemble-regression-gate-sep-e-density-uncertainty.py) |
| Regression | Uncertainty alone | [gated-ensemble-regression-gate-sep-e-uncertainty.py](gated-ensemble-regression-gate-sep-e-uncertainty.py) |

## The two ideas

Each common/rare expert predicts `[prediction, s]`, where `s = log(b)` is the
Laplace scale used in UVOTE (https://arxiv.org/abs/2305.15178v4, Eq. 2).
Experts train with `mean(weight * (exp(-s) * abs(y - prediction) + s))`,
replacing the old expert MSE/PCC objective. The scale head starts at `s = 0`
and is bounded to `[-10, 10]` for numerical stability.

- **Density + uncertainty:** `quality = normalized_density(prediction) * exp(-s)`.
- **Uncertainty alone:** `quality = exp(-s)`.

Both use `weight_k = gate_k * quality_k / sum(gate * quality)` and sum the
weighted expert predictions. Classification gates keep region cross-entropy;
quality participates in ensemble validation and testing. Regression gates keep
weighted ensemble MSE with sigmoid outputs; quality participates during
training, validation and testing. Experts are frozen before gate training.
These are the two requested adaptations, not a full reproduction of UVOTE.

## Data and defaults

Uses the existing October 16 SEP-E CSVs: training and validation are combined as before; the test split remains separate. There are 156 inputs and target `p16.4_tplus6`.
Paths are resolved from these files, so the CSVs do not need to be copied.
Common/rare is divided at `ln(10)`. Inputs and targets keep their existing scaling.

The November 1/2 structure is retained: 18/12/8/6 expert hidden layers,
18/12/8 gates, five folds, up to 500 epochs, patience 100, batch size 32, seed 42.
Classification experts select epochs by validation NLL. Regression experts
retain sub-bin MAE epoch/alpha selection and reciprocal sample weights; gates
retain their original AORE selection. Experts remain fixed across gate folds,
as in those earlier experiments. Uncertainty alone removes density from the
quality multiplier, not from regression training importance weights.

Edit the constants at the top of a runner for training settings. Each script
starts with `LOAD_SAVED_MODEL = False`. Full runs perform the existing searches
and can take time. `SHOW_VISUALIZATIONS = True` enables a final test scatter plot.

## Outputs

- `saved_models/<MODEL_RUN_NAME>/`: common expert, rare expert, gate and complete
  `ensemble.keras`. An expert returns two columns; the ensemble returns one prediction.
- `saved_results/<MODEL_RUN_NAME>.json`: training/test overall MAE, rare MAE and
  AORE, plus the gate and quality settings. AORE is `(overall MAE + rare MAE) / 2`.

After training, set `LOAD_SAVED_MODEL = True` in the same script to evaluate its
saved ensemble. Old one-output expert archives cannot be used for these methods.
Each runner has its own output name; rerunning that name replaces its files.

## Verification

Run `test_uncertainty_gates.py` for loss/gradient and mixing checks plus short
training/save/reload runs of all four variants on small subsets of the actual
CSVs. Tests write to temporary directories. They verify execution, not model
quality or a completed full research run.
