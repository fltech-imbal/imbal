# November 30: SEP-E sequential direct experts with weighted KDE quality

This folder contains the SEP-E experiment, all Python helpers, and its three
input CSVs. It does not import code or read data from another experiment folder
or from the `imbal` package. Use the existing project Python environment.

## Diagnostic expert-2 capture in PyCharm

Open `sequential_weighted_kde_ensemble_runner_sep_e.py` and press Run.
The current defaults are `capture_second_expert=True`, `load_saved_model=True`,
`saved_evaluation_seeds=()`, and `diagnostic_top_samples=5`. No arguments or
working-directory changes are needed. This mode DOES train diagnostic
candidates when you run it.

It reads the seed and training hyperparameters from the existing `median.zip`
(currently seed 45), repeats the original five-fold selection through expert 2,
and saves each fold's experts, KDEs, weights, best epochs, and predictions before
the original acceptance check. It then trains a supplementary expert 2 against
the frozen saved expert 1 for the rounded mean of expert 2's best fold epochs.
The supplementary refit is diagnostic only; it is not promoted into the median.
No router is trained and test data does not select epochs or weights.

Console output is copied to one file:
`saved_results/sep_e_sequential_weighted_kde_expert_1_vs_2.txt`.
It includes validation selection, training/test metrics, and rare-error tables
with expert 1/2 predictions, KDE trust, normalized pair weights, prediction
errors and improvements. `Status: COMPLETE` marks a finished run; failures and
interruptions are recorded. A later run replaces this TXT with its latest output.

Diagnostic artifacts go to a new timestamped folder under
`diagnostics/sep_e_sequential_weighted_kde/`. Original models, result JSON, and
input CSVs are never output destinations and are checked for changes by SHA-256.
Per-epoch CSVs record rare/common weighted and unweighted losses; validation
weights are diagnostic E1-error weights and do not affect early stopping.
Early stopping still uses the original unweighted validation MSE. Replay
scores are compared with the saved scores and any mismatch is shown.

Set `capture_second_expert=False` to return to ordinary saved-median evaluation.
To run the original training campaign, also set `load_saved_model=False`.

## Original experiment workflow

Open `sequential_weighted_kde_ensemble_runner_sep_e.py` and click its Run button.
No arguments or special working directory are required. This experiment uses
156 input features.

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

SEP-E pools the October 16 training and validation files, keeping the test
file separate, as in November 9. CSV copies were verified
identical to their source files.

Reports include routed KDE predictions, the full KDE-weighted mixture, and the
plain mean of those same experts. The plain mean is a diagnostic, not a separately
trained baseline. Metrics retain the previous AORE/MAE/MSE definitions and
`log(10)` rare threshold. Test AORE chooses the representative median seed only
after training; it does not select expert depth, epochs, weights, or KDEs.

## Files and outputs

- `sep_e_kde.py`: weight normalization, weighted Gaussian KDE, quality mixing.
- `sep_e_training.py`: expert selection/refit and router labels/training.
- `sep_e_models.py`: networks, conditional prediction, archive save/load.
- `sep_e_experiment.py`: local data loading and multi-seed runs.
- `sep_e_metrics.py`, `sep_e_settings.py`: metrics and shared controls.
- `saved_models/<run_name>/seed_<seed>.zip` and `median.zip`: experts, routers,
  each expert's reference targets/weights/bandwidth/normalization, and metadata.
- `saved_results/<run_name>.json`: per-seed results and averages.

Outputs stay inside this SEP-E folder. Earlier experiment folders and
archives are untouched.

## Saved-run rare-error diagnostics (December 7)

For the earlier saved-seed analysis, set `capture_second_expert=False`,
`load_saved_model=True`, `saved_evaluation_seeds=(42, 44)`, and `top_error_samples=5`. Run
`sequential_weighted_kde_ensemble_runner_sep_e.py` normally in PyCharm to load
those existing archives and print the tables. No expert, router, or KDE is fit
in this mode. Set `saved_evaluation_seeds=()` to evaluate the saved median
instead; set `top_error_samples=0` to print only the original aggregate metrics.
An explicit seed list with training mode raises an error rather than training.

Reporting lives in `sep_e_diagnostics.py`, called from `sep_e_experiment.py`.
For each seed it prints the five largest rare test errors under two rankings:
the actual routed prediction and expert 1 alone. Both use the same fixed rare
threshold, true target >= log(10), with stable ties in source-row order.
Each selected row shows expert 1/2 predictions and errors, error reduction,
trust, two-expert mixture weights/prediction, the first router's continuation
probability, visited expert count, and the final routed prediction/error.
A second table lists prediction, error, trust, and weights for all five experts
on those same selected rows.

Definitions matter when reading these tables:

- **Trust** is the existing frozen weighted-KDE quality at that expert's own
  prediction. It is not a learned gate output or a calibrated probability that
  the prediction is correct. The router's old zero trust placeholder is not
  reported as trust.
- **Pair weights** normalize only expert 1/2 trust. **Full weights** normalize
  all experts. **Routed weights** normalize only the actually visited prefix.
- All-expert predictions/trust are evaluated diagnostically even for experts
  that routing skipped. Their actual routed weights remain zero. Unvisited
  router probabilities are missing, not zero.
- Error reduction is |E1 - target| minus |E2 - target|; positive means improvement.
  Final signed error is prediction minus target. Targets/errors retain the
  supplied log scale.
- Test indices are zero-based data rows; `csv_line` includes the header.
  Training indices refer to the training CSV followed by the validation CSV,
  the exact pooled refit order. Training weights are taken from the archived
  expert-2 KDE, after checking alignment with the pooled targets. There are no
  training weights assigned to test samples.

Outputs are under
`saved_results/sep_e_sequential_weighted_kde_diagnostics/seed_42/` and `seed_44/`:

- `top_rare_test_errors.csv`: both rankings, all prediction/trust/routing fields.
- `top_rare_expert_details.csv`: one row per selected sample and expert.
- `test_predictions.csv`: the same diagnostics for every test row.
- `expert_1_vs_2_summary.csv`: separate rare/common training and test comparisons.
- `top_rare_training_errors.csv`: expert 1's worst rare training rows, expert-2
  weights and prediction changes.
- `summary.json`: metrics, parameter counts, weight mass, and ranking summaries.

The first evaluation console output is saved in
[`saved_results/sep_e_rare_error_evaluation.log`](saved_results/sep_e_rare_error_evaluation.log).
The original saved-result JSON and model archives were not changed.

### Findings from saved seeds 42 and 44

There are 2,876 rare rows among 39,667 pooled training rows (7.25%), and 1,340
rare rows among 8,260 test rows. Both runs have five experts, each with 3,219
parameters: expert 2 is not individually larger than expert 1. Its sample
weights differ, and the ensemble has additional models.

| Measure | Seed 42 | Seed 44 |
| --- | ---: | ---: |
| Rare training MAE, E1 -> E2 | 0.184470 -> 1.027533 | 0.473185 -> 0.519441 |
| Rare test MAE, E1 -> E2 | 0.256462 -> 1.217478 | 0.635540 -> 0.577197 |
| Rare test rows improved by E2 | 21 / 1,340 | 744 / 1,340 |
| Rare mean E2 training weight (overall mean = 1) | 0.291874 | 0.776384 |
| Rare share of E2 training weight mass | 2.116% | 5.629% |
| Common share of E2 training weight mass | 97.884% | 94.371% |
| Whole-training weighted MSE under E2 weights, E1 -> E2 | 3.945461 -> 1.541047 | 4.983930 -> 0.959435 |
| E2 improves the five largest final rare errors | 0 / 5 | 0 / 5 |
| E2 improves E1's five largest rare errors | 1 / 5 | 2 / 5 |

The premise that rare samples necessarily get greater training emphasis does
not hold for these runs. Weights are proportional to expert 1's squared error,
not rarity. Hard common samples dominate the expert-2 weighted objective.
Expert 2 achieves a lower weighted training MSE in both runs, but that does not
mean that the rare group is fitted better. Even rare weighted MSE worsens for
seed 42 (0.582464 -> 1.893480). For seed 44 it improves slightly
(0.722508 -> 0.662689), while unweighted rare training MAE worsens. Test behavior
also differs between the two seeds, so the worst-five findings should not be
generalized to all rare samples.

Representative final-error rows (the full top-five tables are in the CSVs):

| Seed / test index | Target | E1 prediction | E2 prediction | E1 trust | E2 trust | Final prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 / 3224 | 3.355259 | 2.278186 | 1.687826 | 0.257009 | 0.084107 | 2.107436 |
| 44 / 7637 | 4.155565 | 2.620333 | 2.384898 | 0.204531 | 0.061124 | 2.554160 |

In each seed's five largest final rare errors, E2 predicts lower than E1 and
underestimates the already-underestimated target further. Its lower trust
reduces its pair contribution to roughly 23-32%, but does not eliminate it.
For seed 42, routing stops at E1 on two of these rows and continues on three;
for seed 44, all five reach exactly three experts. There is also a missed
opportunity in seed 42: row 7663 improves from E1 absolute error 1.082155 to E2
error 0.298147, but router 1 gives continuation probability 0.013232 and stops.

These results show common-sample dominance of the weighted objective, rare
error tradeoffs, and a concrete routing miss. They do **not** establish gradient
collisions: no gradient-alignment or training-trajectory measurements were
taken, and no models were retrained. The separate expert-1 ranking limits the
selection bias of looking only at the final model's worst cases; these two
seeds are still a selected subset of the five-run experiment.

Validation: all three metric sets reproduce the original saved results for
both seeds within 1e-12. All 8,260 test rows per seed were checked for normalized
weights, reconstructed routed predictions, and router/visit consistency. Six
unit tests cover trust versus mixture weights, skipped experts, one-expert
models, stable rare-only rankings, archived weight accounting/alignment, and
the evaluation-only branch:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s development-tests/11-2026/11-30-2026-Dan -p test_sep_e_diagnostics.py -v
```
