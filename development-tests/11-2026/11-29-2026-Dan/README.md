# November 29: SEP-C sequential direct experts with weighted KDE quality

This folder contains the SEP-C experiment, all Python helpers, and its two
input CSVs. It does not import code or read data from another experiment folder
or from the `imbal` package. Use the existing project Python environment.

## Diagnostic expert-2 capture in PyCharm

Open `sequential_weighted_kde_ensemble_runner_sep_c.py` and press Run.
The current defaults are `capture_second_expert=True`, `load_saved_model=True`,
and `diagnostic_top_samples=5`. No arguments or working-directory changes are
needed. This mode DOES train diagnostic candidates when you run it.

It reads the seed and training hyperparameters from the existing `median.zip`
(currently seed 43), repeats the original five-fold selection through expert 2,
and saves each fold's experts, KDEs, weights, best epochs, and predictions before
the original acceptance check. It then trains a supplementary expert 2 against
the frozen saved expert 1 for the rounded mean of expert 2's best fold epochs.
The supplementary refit is diagnostic only; it is not promoted into the median.
No router is trained and test data does not select epochs or weights.

Console output is copied to one file:
`saved_results/sep_c_sequential_weighted_kde_expert_1_vs_2.txt`.
It includes validation selection, training/test metrics, and rare-error tables
with expert 1/2 predictions, KDE trust, normalized pair weights, prediction
errors and improvements. `Status: COMPLETE` marks a finished run; failures and
interruptions are recorded. A later run replaces this TXT with its latest output.

Diagnostic artifacts go to a new timestamped folder under
`diagnostics/sep_c_sequential_weighted_kde/`. Original models, result JSON, and
input CSVs are never output destinations and are checked for changes by SHA-256.
Per-epoch CSVs record rare/common weighted and unweighted losses; validation
weights are diagnostic E1-error weights and do not affect early stopping.
Early stopping still uses the original unweighted validation MSE. Replay
scores are compared with the saved scores and any mismatch is shown.

Set `capture_second_expert=False` to return to ordinary saved-median evaluation.
To run the original training campaign, also set `load_saved_model=False`.

## Original experiment workflow

Open `sequential_weighted_kde_ensemble_runner_sep_c.py` and click its Run button.
No arguments or special working directory are required. This experiment uses
22 input features.

The runner exposes `create_settings()`. Defaults match the original direct
sequential experiments: seeds 42–46, 5 folds, up to 500 epochs, patience 100,
batch size 32, up to 5 experts, and 1% required validation MSE improvement.
The original training mode uses `load_saved_model=False`. A full run can
take substantial time; the exact KDE is evaluated in bounded
blocks, without downsampling or approximating the reference distribution.

After training, set `load_saved_model=True` to evaluate that experiment's saved
median model. Set `show_visualizations=True` to show its prediction scatter plot.

## Training and prediction

All experts predict the original target, not a residual. Expert 1 uses uniform
weights. For each later expert, calculate squared errors of the preceding
**full KDE-weighted prefix** and divide by their mean. These sample weights sum
to the training row count. A perfect preceding fit uses uniform weights.
Weights are recalculated afresh rather than multiplied cumulatively.

Fit each expert and its target KDE with the same sample weights. Freeze that
expert's KDE for the remainder of the sequence. KDE mass is
`sum_i(w_i * Gaussian((t - y_i) / h)) / (sum_i(w_i) * h)`.

This is a weighted extension of the earlier density-quality implementation,
including its bandwidth rule:

- Normalize sample weights to sum to `n`.
- Use weighted mean and frequency-weighted sample variance
  `sum(w * (y - weighted_mean)**2) / (n - 1)`.
- Set bandwidth to `max(1.06 * weighted_std * n**(-1/5), 0.05)`.
- For a single row, use bandwidth 0.05.
- Normalize density by its maximum evaluated at the training reference targets,
  then clip to `[1e-7, 1]`.

Uniform weights reproduce the earlier bandwidth and Gaussian density formula.
This experiment does not use the separate `imbal` KL/histogram bandwidth search.

Evaluate each expert's quality at **its own prediction**. At a prefix of size
`k`, normalize those `k` qualities to sum to one and take the weighted average of
the predictions. No learned gate multiplier enters these expert weights.

## Routers are retained

There is one stop/continue router between adjacent accepted experts. Router `k`
receives label **1** if **any longer prefix**, from `k + 1` through the last
accepted expert, has strictly smaller squared error than the current
KDE-weighted prefix. Otherwise its label is **0**; ties stop. A worse immediate
next prefix does not prevent label 1 when a later prefix improves the prediction.
These are ordered prefixes, not an arbitrary subset search.

Routers use the original 18/12/8 network, sigmoid output, and binary
cross-entropy. Inputs retain the earlier layout: original features, visited
expert predictions, current **KDE-weighted** prediction, prediction variance,
and the existing zero trust placeholder. Optional router class balancing is
disabled by default. Router probabilities control continuation only.

At inference, continue when the router probability is at least 0.5 (configurable).
Stopped samples skip every later expert and KDE. Their result remains the
quality-weighted prediction of the prefix they visited. With only one accepted
expert, no router is needed.

## Validation and data boundaries

Each fold fits experts and KDEs using only its training rows. Depth selection
uses out-of-fold full-prefix KDE-weighted MSE and the original 1% acceptance
rule. Expert epochs use individual validation MSE; router epochs use validation
binary cross-entropy. Accepted models are then retrained on all training rows,
recomputing sample weights, KDEs, and router labels from that refitted sequence.
Routers are trained after selecting expert depth, as in November 8/9.

SEP-C uses the October 7 pseudolabeled train/test files. CSV copies were verified
identical to their source files.

Reports include routed KDE predictions, the full KDE-weighted mixture, and the
plain mean of those same experts. The plain mean is a diagnostic, not a separately
trained baseline. Metrics retain the previous AORE/MAE/MSE definitions and
`log(10)` rare threshold. Test AORE chooses the representative median seed only
after training; it does not select expert depth, epochs, weights, or KDEs.

## Files and outputs

- `sep_c_kde.py`: weight normalization, weighted Gaussian KDE, quality mixing.
- `sep_c_training.py`: expert selection/refit and router labels/training.
- `sep_c_models.py`: networks, conditional prediction, archive save/load.
- `sep_c_experiment.py`: local data loading and multi-seed runs.
- `sep_c_metrics.py`, `sep_c_settings.py`: metrics and shared controls.
- `saved_models/<run_name>/seed_<seed>.zip` and `median.zip`: experts, routers,
  each expert's reference targets/weights/bandwidth/normalization, and metadata.
- `saved_results/<run_name>.json`: per-seed results and averages.

Outputs stay inside this SEP-C folder. Earlier experiment folders and
archives are untouched.
