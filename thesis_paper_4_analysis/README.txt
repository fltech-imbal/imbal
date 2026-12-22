Thesis paper 4 analysis

Start with results_summary.txt. aggregate_results.txt has configuration means,
population SDs, individual seeds, and sequential expert selection history.
The per-sample CSVs, top-five tables, region statistics, and figure files provide
the requested diagnostics for the two selected configuration-level winners.

Reproduce: keep this directory directly under the imbal repository root. Open
run_analysis.py in PyCharm, select the existing project .venv, and press Run.
No arguments or working-directory changes are required. Original experiment
folders, their October data dependencies, saved models, and imbal must be present.
There is no training path. Missing required artifacts or failed numerical checks
raise an exception. Existing experiments are read-only; generated files and the
sibling thesis_paper_4_analysis.zip are overwritten on a successful rerun.
The ZIP is a report package, not a standalone copy of the datasets/models.

Run generate_plots.py to redraw only the two figures from the extracted CSVs,
using imbal.regression.plot_true_vs_predictions. It also refreshes the ZIP.

Numbers and conventions:
- All targets/predictions/errors and Laplace scales use the supplied log units.
- actual_target is the exact float32 target seen by the December experiment;
  original_csv_target also preserves the original float64 CSV value.
- test_sample_index is the original test-file zero-based row index. No upstream
  event identifier exists in the supplied columns. csv_line_number=index+2.
- target_region separates common below zero, elevated, and rare for plotting;
  metric_region keeps elevated in common for all headline MAEs.
- Gate columns are raw post-sigmoid outputs before quality multiplication.
- predicted_log_scale is bounded [-10,10]; raw_log_scale is also supplied.
- Empty density-trust cells in SEP-E mean not applicable, not zero trust.
- Empty seed SD cells mean not estimable from a single seed; missing sequential
  unweighted results have status='no saved results in requested folders'.
- Summary metric columns are means; *_std uses ddof=0, matching the original
  MORE JSON. *_sample_std supplies ddof=1. Seed rows carry their own metrics.
- Aggregate gate common MAE is derived from original saved metrics and verified
  region counts. Prediction verification records directly recomputed values.
- Statistical expert comparisons use 1e-6 absolute tolerance; denominator and
  tie conventions are documented in each expert-analysis file.

Additional reproducibility files:
- sequential_validation_history.csv: every accepted/rejected original expert.
- sequential_additional_inference_modes.csv: clearly labeled full-prefix and
  equal-mean inference modes of the weighted-KDE experiment (not separate runs).
- model_artifact_inventory.json: archive contents and recorded seed identities.
- dataset_verification.json: feature order, data-copy checks, region counts.
- prediction_verification.json: reconstruction and saved-metric checks.
- expert_comparison_statistics.json and *_expert_region_statistics.csv.
- source_manifest.json: SHA-256 of original artifacts and unchanged-file check.
- validation_results.txt: independent reread checks of exported CSV equations,
  metrics, indices, region statistics, required files and PNG export metadata.
  Open verify_outputs.py and Run to repeat these checks without model inference.

Environment used: Python 3.12.10, TensorFlow 2.20.0,
Keras 3.14.0.dev2026012204, NumPy 1.26.4, pandas 2.3.2,
matplotlib 3.10.5. Existing repository dependencies are reused.
