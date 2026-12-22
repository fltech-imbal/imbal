# November 8 Â· SEP-C sequential expert regression

Run `sequential_weighted_kde_ensemble_runner_sep_c.py` in PyCharm with the project interpreter. Edit
`create_settings()` in the runner to change the experiment. The default
reads October 7's pseudolabeled training and testing CSVs, using the 22 normalized
input columns and the logarithmic target `ln_peak_intensity`.

## Training

The settings use seeds 42 through 46, five shuffled folds per seed, and a cap of
five experts. Each fold trains expert 1 with MSE. Each later expert sees every
fold-training row, weighted by the previous prefix mean's squared error. Weights
average one. A perfect fit falls back to uniform weights.

For each candidate, the runner scores its prefix mean on every held-out row once.
A drop of at least 1% in unweighted validation MSE accepts the candidate. The
first rejection ends the search. The runner then fits the accepted sequence on
all training rows using each expert's mean best epoch across folds. It computes
fresh weights after each full-data fit.

Router epoch selection uses the same folds and fold-specific expert predictions.
The final routers train on predictions from the frozen full-data experts. A
positive label means at least one longer prefix improves the individual row's
squared error. At inference, a probability of 0.5 or higher continues to the next
expert. The trust input is always zero.

## Results and reloading

Before accepting or rejecting Expert 2, the runner reports held-out metrics for
Expert 1, the two-expert mean, and the better prediction on each row using the
known label. The last row is an oracle benchmark for selective routing. The
rare-row counts and median absolute-error reduction show how widely the second
expert helps. The acceptance rule still uses unweighted validation MSE.

At the end, the console prints the held-out comparison averaged across seeds,
then one line per mean test metric with routed and full-mean columns. The JSON
stores the same averages and each seed's validation history.

The dated folder's `saved_results/sep_c_sequential_experts.json` records each
seed's attempted and accepted expert counts, routed and full-mean metrics, and
the five-seed mean test metrics. Rare rows have target values at or above ln(10).
AORE averages the overall and rare MAE.

Each seed has a ZIP archive in `saved_models/sep_c_sequential_experts/`.
`median.zip` stores the run ranked third by routed test AORE. Set
`load_saved_model=True` to evaluate that archive directly. Set
`show_visualizations=True` for the existing true-versus-predicted plot.

For predictions on new rows, `SequentialEnsemble.load(path)` in the local
`sep_c_models.py` module returns the ensemble and its metadata. Supply
normalized features in the saved `preprocessing.feature_columns` order to
`ensemble.predict(features)` or `ensemble.predict_full(features)`.

Read `sep_c_training.py` for fold
selection and refitting, `sep_c_models.py` for the networks and routing, and
`sep_c_experiment.py` for the evaluation and median-model workflow.

## Ensemble-validation early stopping

Run `sequential_ensemble_validation_runner_sep_c.py` directly in PyCharm.
Training is enabled by default. This is the direct arithmetic-mean experiment:
later experts keep the original error-weighted MSE training objective, while
checkpoint selection monitors the unweighted validation MSE of the previous
frozen experts plus the current candidate. Expert 1 uses its original validation
loss because it is the entire ensemble.

The monitor uses only the current fold's validation rows and cached predictions
from its previous experts. It runs before early stopping, which restores the
best ensemble checkpoint after 100 epochs without improvement (500-epoch cap).
Ensemble growth still requires a 1% validation-MSE improvement. Router training
still monitors its own binary cross-entropy. Final models use the rounded mean
of the selected fold epochs and refit on all training rows without test-based
selection.

Outputs use the separate run name `sep_c_sequential_ensemble_validation`:
`saved_results/sep_c_sequential_ensemble_validation.json` and
`saved_models/sep_c_sequential_ensemble_validation/`. Each attempted expert's
`validation_history` entry includes `fold_selection` (selected epoch, epochs
run, standalone `val_loss`, and `val_ensemble_mse` curves) and `refit_epochs`
(the proposed refit length, used only if accepted). Existing console tables
report full-average and routed metrics separately. Set `load_saved_model=True`
in this runner to evaluate its saved median after training.
