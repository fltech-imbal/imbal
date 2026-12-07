# December 2: SEP-E regression with MORE-style model rebalancing

This is a self-contained experiment based on Dan's November 30 SEP-E runner
conventions and the November 9 rarity boundary. It adapts **Long-tailed Recognition
with Model Rebalancing** (MORE, NeurIPS 2025) to scalar regression using two bins.
Paper: https://arxiv.org/abs/2510.08177

## Run in PyCharm

1. Select the existing project `.venv` interpreter (TensorFlow 2.20).
2. Open `more_runner_sep_e.py` and click **Run**. No command-line arguments or
   special working directory are required; paths are relative to this folder.
3. Edit `create_settings()` in that runner to change the experiment. Defaults
   compare all three methods, seeds 42-46, five folds, up to 500 epochs, patience
   100, and batches of 32. This is a full research run, not a quick smoke test.
4. After training, set `load_saved_model=True` and `saved_method="more"` to load
   the representative saved model and report test metrics without retraining.
5. Set `show_visualizations=True` for side-by-side actual-vs-predicted scatter
   plots with BA disabled and enabled. Rare samples use the warm plot color.

To try a short pipeline check, use a distinct `run_name`, one seed, two folds,
and two epochs. Such a run verifies execution only, not predictive performance.
Existing saved runs are protected: choose a new `run_name` for a new experiment.

The three supplied CSVs are copied unchanged from `11-30-2026-Dan`. They contain
156 normalized input columns and the `p16.4_tplus6` log target. As in that prior
experiment, the provided training and validation files are combined before
cross-validation; the provided test file remains held out. No code or data is
imported from another experiment folder or from the `imbal` package.

## What changes in the network

All methods use hidden widths **18, 12, 8, 6**, ReLU, and one linear output.

| Method | Hidden matrices | Objective |
| --- | --- | --- |
| `baseline` | W | Unweighted prediction MSE |
| `decomposed` | W + BA | Unweighted prediction MSE |
| `more` | W + BA | Prediction MSE + scheduled, bin-weighted discrepancy |

At each hidden layer, the general and low-rank contributions are added BEFORE
ReLU. The scalar prediction head remains ordinary Dense: its minimum matrix
dimension is one, so it has no strictly smaller positive rank. This adapts the
paper's decomposition of feature-extraction layers to the existing MLP.

`rank_fraction=0.1` means `ceil(0.1 * min(input_width, output_width))`, at least
one and at most `min_dimension - 1`. A is random, B starts at zero; initializing
both to zero would prevent either factor learning. Explicit seeds make the
initial general weights identical across the three methods for a given fold.

## Objective, step by step

Let `full = f(x; W + BA)` and `general = f(x; W)`, where the second pass disables
BA in EVERY hidden layer. These are two passes through one network, not two
independently trained networks. W, A, B, biases, and the output head are trainable.
There is no stop-gradient on either pass.

1. **Common:** `y < ln(10)`; **rare:** `y >= ln(10)`.
2. Count the bins in the current fold's TRAINING subset. Set each sample's
   discrepancy weight to its bin's count divided by that subset's size.
3. Compute `MSE = mean((full - y)**2)`.
4. Compute `discrepancy = mean(bin_frequency * (full - general)**2)`.
5. Optimize `MSE + alpha * discrepancy`, with
   `alpha = peak_discrepancy_weight * sin(pi * step / (total_steps - 1))`.

The default peak is **1.0**, an initial regression setting, not a validated
optimum or a claim of reproducing the paper's classification hyperparameters.
The first/last scheduled updates have zero alpha and the midpoint has peak
alpha. `total_steps = maximum_epochs * ceil(training_rows / batch_size)`.
Early stopping can end before the schedule reaches zero. The final refit keeps
the same `maximum_epochs` horizon even when fewer epochs were selected; shrinking
that horizon would change the schedule used during validation.

The combined SEP-E training pool has **36,791 common and 2,876 rare samples out
of 39,667**. The weights are the exact fractions **36791/39667** and **2876/39667**.
These numbers are NOT coded into the loss. Fold frequencies are recomputed,
printed, and saved independently;
the final refit recomputes them from all training rows. Test/validation labels
never estimate those weights. Frequencies are not recomputed per mini-batch.

The Keras `sample_weight` argument is used to carry discrepancy weights into our
custom `train_step`; it does NOT weight prediction MSE. Common samples receive
a larger correction penalty. Rare samples receive a smaller positive penalty,
not a reward for disagreement and not an instruction to always change more.
Outputs remain continuous regression predictions; no bin information is required
at inference. Reported prediction differences are in log-target units.

## Validation, reporting, and saving

- Use five shuffled **stratified** folds (by the common/rare bins). This is a
  deliberate change from the earlier shuffled KFold, ensuring rare rows appear
  in every validation fold. All methods use identical partitions per seed.
- Early stopping monitors held-out full-model MSE, not the scheduled objective.
  Restore the best fold weights, store out-of-fold predictions as metrics, then
  refit a fresh model on all training data for the rounded mean best epoch count.
- Preserve the previous `shuffle=False` fitting convention. Both controls and
  MORE use the same sample order, architecture, optimizer, and epoch limits.
- Report overall MAE, common MAE, rare MAE, MSE, and **AORE = (overall MAE + rare
  MAE) / 2**. Report full and BA-disabled versions, correction sizes per bin, and
  `mae_benefit = MAE_without_BA - MAE_with_BA` (positive means BA helps).
- Summarize test metrics using every seed, with mean and population standard
  deviation. There is no automatic hyperparameter or method selection on test data.
- As in prior runners, test AORE ranks seeds ONLY to pick a representative
  `median.zip` and plot. Do not treat that single archive as the across-seed result.

Outputs under `saved_models/<run_name>/<method>/`:

- `seed_<seed>.zip`: architecture, weights, schema, actual bin counts, and training
  metadata. Supports both full prediction and BA-disabled ablation.
- `seed_<seed>_merged.keras`: ordinary Dense network with BA folded into W;
  load with `keras.models.load_model(path, compile=False)`, no custom classes needed.
- `median.zip`, `median_merged.keras`: representative seed copies for convenience.

`saved_results/<run_name>.json` records settings, proportions, fold histories,
refit histories, out-of-fold/training/test metrics, all seed runs, and summaries.
It is updated after completed seeds; `complete` indicates whether the full run
finished. ZIP reloads are for inference, not optimizer-state training resumes.

For predictions on new data, use `sep_e_models.load_model(path)` and
`predict_in_batches(model, features, batch_size)` with columns in the saved
`preprocessing.feature_columns` order and the same input normalization.

## Where to read the code

1. `more_runner_sep_e.py`: visible controls and entry point.
2. `sep_e_data.py`: CSV schema and preprocessing provenance.
3. `sep_e_metrics.py`: bins, frequencies, evaluation, and ablations.
4. `sep_e_models.py`: W + BA, objective, train step, schedule, and persistence.
5. `sep_e_training.py`: fold-local frequencies, early stopping, and final refit.
6. `sep_e_experiment.py`: comparisons, seed reporting, saved runs, and plotting.
7. `test_more.py`: boundary/loss/gradient/schedule/initialization/reload/export checks.

Run `test_more.py` in PyCharm to execute the focused checks without a research run.
