"""Tables, evidence-based diagnostics, and imbal-style publication figures.

Run run_analysis.py to regenerate the complete package. This module contains
reporting only; it never fits or changes a model.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent
THRESHOLD = np.log(10.0)
COMPARISON_TOLERANCE = 1e-6


def write_text(name, text):
    (OUTPUT / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def table(frame, digits=6):
    # Preserve tiny positive gate scores and weights instead of displaying false zeros.
    def format_number(value):
        return f"{value:.6g}" if 0 < abs(value) < 1e-4 else f"{value:.{digits}f}"
    return frame.to_string(index=False, float_format=format_number, na_rep="N/A")


def group_masks(frame):
    return {
        "common (including elevated)": frame.metric_region == "common",
        "rare": frame.metric_region == "rare",
        "elevated (subset of common)": frame.target_region == "elevated",
        "common below zero (excluding elevated)": frame.target_region == "common",
    }


def correlation(x, y):
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def analyze_experts(dataset, frame):
    columns = [f"{expert}_expert_{quantity}" for expert in ("common", "rare")
               for quantity in ("prediction", "absolute_error", "laplace_scale", "uncertainty_trust", "density_trust", "normalized_weight")]
    columns += ["raw_common_gate_output", "raw_rare_gate_output"]
    lines = [f"{dataset.upper().replace('_', '-')} expert and gating analysis",
        "All targets, predictions, errors, and Laplace scales are in the supplied logarithmic target units.",
        "Population standard deviation (ddof=0) describes the observed test samples; it is not seed variability.",
        "Common includes elevated. Elevated and common-below-zero are supplementary subsets, not additional independent samples.",
        "Comparisons use a 1e-6 absolute tolerance. Ties are reported explicitly.",
        "The primary larger-weight percentage uses all samples in that region; an additional percentage excludes expert-error ties.",
        "Density trust N/A means it is absent from this model, not zero. Pearson r describes association, not calibration or causation.", ""]
    summaries, stats_rows = {}, []
    for group, mask in group_masks(frame).items():
        part = frame.loc[mask]
        n = len(part)
        lines += [f"{group}: n={n}", "-" * 74]
        local_rows = []
        for column in columns:
            values = part[column].dropna().to_numpy(dtype="float64")
            row = {"group": group, "sample_count": n, "quantity": column,
                   "mean": float(values.mean()) if len(values) else None,
                   "std_population": float(values.std(ddof=0)) if len(values) else None}
            stats_rows.append(row)
            local_rows.append(row)
        lines += [table(pd.DataFrame(local_rows).drop(columns=["group", "sample_count"])), ""]
        c = part.common_expert_absolute_error.to_numpy(dtype="float64")
        r = part.rare_expert_absolute_error.to_numpy(dtype="float64")
        ensemble = part.absolute_prediction_error.to_numpy(dtype="float64")
        wc = part.common_expert_normalized_weight.to_numpy(dtype="float64")
        wr = part.rare_expert_normalized_weight.to_numpy(dtype="float64")
        tol = COMPARISON_TOLERANCE
        common_better, rare_better = c < r - tol, r < c - tol
        unequal = common_better | rare_better
        aligned = (common_better & (wc > wr + tol)) | (rare_better & (wr > wc + tol))
        conditions = {
            "common_expert_more_accurate": common_better,
            "rare_expert_more_accurate": rare_better,
            "expert_absolute_error_tie": ~unequal,
            "more_accurate_expert_receives_larger_weight": aligned,
            "final_weight_tie": np.abs(wc - wr) <= tol,
            "ensemble_more_accurate_than_both_experts": ensemble < np.minimum(c, r) - tol,
            "ensemble_less_accurate_than_better_expert": ensemble > np.minimum(c, r) + tol,
            "ensemble_ties_better_expert": np.abs(ensemble - np.minimum(c, r)) <= tol,
        }
        summary = {"sample_count": n}
        for name, condition in conditions.items():
            count = int(np.sum(condition))
            percent = 100 * count / n if n else None
            summary[name] = {"count": count, "percent": percent}
            lines.append(f"{name}: {count}/{n} = {percent:.4f}%" if n else f"{name}: N/A")
        denominator = int(np.sum(unequal))
        summary["aligned_weight_percent_excluding_accuracy_ties"] = float(100 * np.sum(aligned) / denominator) if denominator else None
        lines.append(f"Larger weight goes to better expert, excluding accuracy ties: {summary['aligned_weight_percent_excluding_accuracy_ties']}% (n={denominator})")
        for expert, errors in (("common", c), ("rare", r)):
            corr = correlation(part[f"{expert}_expert_laplace_scale"], errors)
            summary[f"{expert}_scale_error_pearson_r"] = corr
            summary[f"{expert}_mae"] = float(np.mean(errors)) if n else None
            summary[f"{expert}_mean_weight"] = float(part[f"{expert}_expert_normalized_weight"].mean()) if n else None
            lines.append(f"Pearson r({expert} Laplace scale, {expert} absolute error): {corr:.6f}" if corr is not None else f"Pearson r({expert} scale, error): N/A (insufficient variation)")
        summary["ensemble_mae"] = float(np.mean(ensemble)) if n else None
        lines += [f"Ensemble MAE: {summary['ensemble_mae']:.6f}", ""]
        summaries[group] = summary
    write_text(f"{dataset}_expert_analysis.txt", "\n".join(lines))
    pd.DataFrame(stats_rows).to_csv(OUTPUT / f"{dataset}_expert_region_statistics.csv", index=False, float_format="%.17g")
    return summaries


def top_rare_errors(dataset, frame):
    top = frame.loc[frame.metric_region == "rare"].sort_values(
        ["absolute_prediction_error", "test_sample_index"], ascending=[False, True]).head(5)
    top.to_csv(OUTPUT / f"{dataset}_top5_rare_errors.csv", index=False, float_format="%.17g")
    columns = ["test_sample_index", "actual_target", "common_expert_prediction", "rare_expert_prediction",
               "final_ensemble_prediction", "signed_prediction_error", "absolute_prediction_error"]
    lines = [f"{dataset.upper().replace('_', '-')} five largest rare-sample ensemble errors",
             "Index is the zero-based row in the original complete test CSV (not the rare subset).",
             "CSV physical line = index + 2, accounting for the header. Values are in logarithmic target units.",
             "The three aligned tables below form one diagnostic table keyed by that index.", "", table(top[columns]), ""]
    for columns in [
        ["test_sample_index", "raw_common_gate_output", "raw_rare_gate_output", "common_expert_density_trust", "rare_expert_density_trust",
         "common_expert_normalized_weight", "rare_expert_normalized_weight"],
        ["test_sample_index", "common_expert_laplace_scale", "rare_expert_laplace_scale", "common_expert_uncertainty_trust",
         "rare_expert_uncertainty_trust", "common_expert_absolute_error", "rare_expert_absolute_error"],
    ]:
        lines += [table(top[columns]), ""]
    lines += ["Numerical interpretation", "No absolute threshold for an 'accurate' expert was specified; accuracy below is relative to the other expert.",
              "Component preferences describe observed multipliers, not proven training causes. Gate outputs are independent sigmoid outputs, not normalized weights.", ""]
    for _, row in top.iterrows():
        index = int(row.test_sample_index)
        errors = {name: row[f"{name}_expert_absolute_error"] for name in ("common", "rare")}
        better = min(errors, key=errors.get)
        worse = "rare" if better == "common" else "common"
        c, r, actual = row.common_expert_prediction, row.rare_expert_prediction, row.actual_target
        lo, hi = min(c, r), max(c, r)
        min_possible = max(lo - actual, actual - hi, 0)
        lines.append(f"Sample {index}: actual={actual:.6f}, common={c:.6f} (AE={errors['common']:.6f}), rare={r:.6f} (AE={errors['rare']:.6f}).")
        lines.append(f"The {better} expert is closer; its final weight is {row[f'{better}_expert_normalized_weight']:.8g}. Ensemble AE={row.absolute_prediction_error:.6f}; excess over the better expert={row.absolute_prediction_error - errors[better]:.6f}.")
        if actual > hi or actual < lo:
            direction = "underpredict" if actual > hi else "overpredict"
            lines.append(f"Both experts {direction}. Any nonnegative normalized mixture of these two predictions has AE >= {min_possible:.6f}; reweighting alone cannot remove that error.")
        else:
            ideal_common = (actual - r) / (c - r) if c != r else np.nan
            lines.append(f"The predictions bracket the target. A hindsight common weight of {ideal_common:.6f} would interpolate the actual target (observed {row.common_expert_normalized_weight:.6f}); this is a diagnostic, not an available inference rule.")
        adverse = []
        for label, common_column, rare_column in [
            ("gate", "raw_common_gate_output", "raw_rare_gate_output"),
            ("uncertainty trust", "common_expert_uncertainty_trust", "rare_expert_uncertainty_trust"),
            ("density trust", "common_expert_density_trust", "rare_expert_density_trust"),
        ]:
            cv, rv = row[common_column], row[rare_column]
            if pd.isna(cv):
                lines.append(f"Density trust is not used in this model.")
                continue
            favored = "common" if cv > rv else "rare" if rv > cv else "tie"
            relation = "less accurate" if favored == worse else "more accurate" if favored == better else "neither"
            lines.append(f"{label.capitalize()}: common={cv:.8g}, rare={rv:.8g}; favors {favored} ({relation} expert).")
            if favored == worse:
                adverse.append(label)
        if row[f"{better}_expert_normalized_weight"] < 0.5:
            lines.append(f"The less accurate expert receives most final weight; the better expert is underweighted relative to choosing it alone. Adverse component preferences: {', '.join(adverse) or 'none individually' }.")
        elif adverse:
            lines.append(f"The better expert receives most final weight despite the opposing preference of {', '.join(adverse)}.")
        else:
            lines.append("The gate and applicable trust factors all favor the closer expert; the remaining expert prediction errors are visible in the values above.")
        lines.append("")
    write_text(f"{dataset}_top5_rare_errors.txt", "\n".join(lines))
    return top


def plot_predictions(dataset, frame):
    """Match the old saved-model scripts using imbal's green-only defaults."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from unittest.mock import patch
    from imbal.regression import plot_true_vs_predictions

    # The October saved-model figure scripts supply no color, marker, size, or
    # axis-label overrides. Preserve that public API's styling and row order.
    # Suppress only the interactive window; the same figure is saved twice.
    with plt.rc_context({"pdf.fonttype": 42}):
        with patch.object(plt, "show"):
            plot_true_vs_predictions(
                frame.actual_target.to_numpy(), frame.final_ensemble_prediction.to_numpy(),
            )
        figure = plt.gcf()
        figure.savefig(OUTPUT / f"{dataset}_pred_vs_actual.png", dpi=300)
        figure.savefig(OUTPUT / f"{dataset}_pred_vs_actual.pdf")
        plt.close(figure)


def write_aggregate_report(results, validation):
    summary = results.loc[results.row_type == "summary"]
    lines = ["Paper 4 aggregate test results: requested November 29-December 10 experiment folders",
             "AORE = (overall MAE + rare MAE) / 2. Common MAE includes elevated samples.",
             "Summary rows average seeds, not predictions. SD uses population ddof=0, matching original MORE JSON summaries.",
             "aggregate_results.csv also includes sample SD (ddof=1). SD is N/A for one seed, not zero.",
             "Five-seed results use seeds 42-46; every uncertainty configuration has only seed 42 saved.",
             "Configurations are ranked using mean test AORE over the available seeds; single-seed results are not evidence of seed stability.",
             "Sequential weighted KDE uses the actual routed result. full_mean is an inference ablation of weighted-KDE-trained experts, not an unweighted KDE experiment.",
             "MORE includes the specialist (full mode); standalone decomposed and general-only modes are excluded.",
             "Gate JSONs omit common MAE. It is derived as (n*overall MAE - n_rare*rare MAE)/n_common, with source float32 rounding.",
             "For the two selected models, prediction_verification.json additionally records directly recomputed common MAE.",
             "Duplicate SEP-C PCC shuffled_audit output is excluded from seed counts (same seed and identical metrics).", ""]
    for dataset, part in summary.groupby("dataset", sort=False):
        lines += [dataset, table(part[["configuration", "seed_count", *[c for metric in ("overall_mae", "common_mae", "rare_mae", "aore") for c in (metric, metric + "_std")], "status"]]), ""]
        seed_rows = results[(results.dataset == dataset) & (results.row_type == "seed")]
        lines += ["Individual seed results", table(seed_rows[["configuration", "seed", "overall_mae", "common_mae", "rare_mae", "aore"]]), ""]
        winner = part.loc[part.aore.idxmin()]
        individual = seed_rows.loc[seed_rows.aore.idxmin()]
        lines += [f"Best available configuration mean: {winner.configuration}, AORE={winner.aore:.9f}, n={int(winner.seed_count)}.",
                  f"Lowest individual seed result: {individual.configuration}, seed {int(individual.seed)}, AORE={individual.aore:.9f}.", ""]
    lines += ["Sequential expert selection (original accepted/rejected history; forced diagnostic experts excluded)",
              "First expert establishes the control; its improvement is N/A. Positive change means lower validation MSE.",
              "Candidate acceptance requires at least 1% relative validation-MSE improvement.",
              table(validation.drop(columns="source_file")), "", "Result provenance"]
    for _, row in summary.iterrows():
        lines.append(f"{row.dataset} | {row.configuration} | {row.source_file} | {row.evaluation_mode}")
    write_text("aggregate_results.txt", "\n".join(lines))


def write_verification(verification, data_evidence, results):
    lines = ["Implementation verification", "", "Region definitions and input handling",
        "All six campaigns define rare as y >= ln(10) and common as y < ln(10), in existing logarithmic target units.",
        "Previous October diagnostics additionally define elevated as 0 <= y < ln(10); elevated is a subset of common.",
        "The prediction CSV target_region is the disjoint plotting label common/elevated/rare. metric_region is common/rare.",
        "SEP-C: ln_peak_intensity, 22 features, pre-normalized pseudolabeled CSVs. No new log or normalization transform.",
        "SEP-E: p16.4_tplus6, 156 features, pre-log-normalized CSVs. Training and validation concatenate in that order; test stays separate.",
        "December gate loaders preserve CSV column order and convert inputs and targets to float32.",
        "MORE loaders preserve targets as float64 and inputs as float32; there are no region-membership differences from that dtype change.",
        "Sequential loaders also cast features and targets to float32; all campaign copies were compared exactly after CSV parsing.",
        "No external preprocessing object is needed: normalized inputs and transformed targets are already in these files.",
        "Original test index means zero-based row index of the supplied test CSV. These CSVs have no upstream record-ID field.", ""]
    for dataset, evidence in data_evidence.items():
        lines.append(dataset.upper().replace("_", "-"))
        for split, info in evidence["splits"].items():
            lines.append(f"{split}: {info['counts']}; file={info['path']}")
        v = verification[dataset]
        lines.append(f"Effective training counts (after any concatenation): {v['training_counts']}")
        lines.append("Sequential/MORE copies: all parsed arrays exactly match the original October CSVs.")
        lines.append("")
    lines += ["Trust and ensemble implementation",
        "Each expert returns [mu, s]. The raw Dense log-scale head is clipped by BoundedLogScale to [-10,10] before it is returned and before the NLL or trust calculation.",
        "Laplace scale b=exp(s); uncertainty trust=exp(-s)=1/b. There is no additional uncertainty clipping or normalization before multiplication.",
        "Thus b and inverse-scale trust lie in [exp(-10),exp(10)] = approximately [0.0000454,22026.4658].",
        "Density is a Gaussian KDE over the corresponding expert's training-region targets, evaluated at that expert's OWN predicted target.",
        "h=max(1.06*sample_std(ddof=1)*n^(-1/5),0.05); a single training row uses h=0.05.",
        "Density normalization divides by the maximum KDE value evaluated at training reference targets; normalized density is clipped to [1e-7,1].",
        "Reference targets, bandwidth, and maximum density are stored inside ensemble.keras. SEP-C inference loads those saved values; it does not refit a KDE.",
        "The verification separately recalculates SEP-C profile parameters with build_density_profile and confirms the saved values and training-reference membership.",
        "The selected SEP-E model has NO density multiplier. Regression training still uses density-related importance weighting, which is different from inference density trust.",
        "Classification gate outputs are a two-class softmax; regression gate outputs are two independent sigmoids, so raw regression gate outputs need not sum to 1.",
        "Uncertainty-only quality q_k=exp(-s_k). Density+uncertainty quality q_k=d_k*exp(-s_k).",
        "Final w_k=(g_k*q_k)/sum_j(g_j*q_j); prediction=sum_k(w_k*mu_k). NormalizeExpertWeights uses divide_no_nan and falls back to [0.5,0.5] if the total is zero.",
        "The normalization does not add epsilon to the denominator. Density epsilon is a floor at the density stage only.",
        "The final ensemble PCC variant keeps experts frozen and trains its gate with weighted MSE + 2*(1-weighted PCC). Nonnegative importance weights are normalized within each batch for both terms. Undefined PCC contributes no penalty (pcc_epsilon=1e-7; gate_selection_metric=AORE).",
        "The PCC shuffled_audit SEP-C record duplicates the main saved PCC seed 42 metrics and is not an independent replication.", "",
        "Sequential and MORE implementation",
        "Sequential experts directly predict the target. Later sample weights are prior full-prefix squared error divided by its mean; expert fitting AND the target KDE use those weights.",
        "Weighted KDE uses sample weights normalized to n and frequency-weighted variance sum(w*(y-weighted_mean)^2)/(n-1), then the same bandwidth floor and normalized-density clipping.",
        "Depth is chosen by out-of-fold full quality-weighted validation MSE with a 1% improvement requirement; stop/continue routers determine the prefix used for each test row.",
        "The three saved inference modes routed/full_quality_weighted/full_mean belong to the same weighted-KDE training configuration.",
        "MORE full mode includes W+BA in its hidden layers. Its MSE is unweighted; the discrepancy between full and general predictions is weighted separately.",
        "MORE + KDE replaces bin-frequency discrepancy weights with raw Gaussian KDE density. The common-only variant zeros those discrepancy weights for rare targets; it does not remove the specialist.",
        "All MORE reported values here use full mode. General-only and standalone parameter-decomposed results were excluded.", "",
        "Availability and discrepancies",
        "No separate unweighted sequential KDE result/model was found inside the six requested folders; both dataset entries are explicitly unavailable.",
        "Original diagnostic second-expert captures and their forced experts are excluded even when saved scripts default to running them.",
        "The original experiment runners were not executed. Only their read/load/predict functions were used, so no model was trained or result file overwritten.",
        "The uncertainty experiments contain one saved seed (42) per variant, not five. Cross-validation folds are not independent experimental seeds.",
        "Baseline, weighted sequential, and MORE configurations contain five seeds (42-46). Seed SD uses ddof=0 to match saved MORE reports; ddof=1 is separately provided.",
        "Expected winners agree when comparing configuration means, but the lowest individual SEP-E seed is different. See aggregate_results.txt and results_summary.txt.",
        "No saved common MAE exists in the gate JSONs; aggregate common MAE is algebraically derived and clearly labeled. Selected-model common MAE is independently recalculated from inference.",
        "This is a retrospective test-score comparison requested for the paper. It does not establish statistical superiority or provide an untouched test set for further model selection.", ""]
    for dataset, v in verification.items():
        lines += [f"{dataset.upper().replace('_', '-')} selected-model verification",
                  f"Saved model: {v['model_file']}",
                  f"Saved metrics: {v['saved_metrics']}", f"Recalculated metrics: {v['recalculated_metrics']}",
                  f"Differences (recalculated minus saved): {v['metric_differences']}",
                  f"CSV reread, float64 arithmetic: {v['csv_float64_recalculated_metrics']}",
                  f"Prediction tolerance: {v['prediction_tolerance']}; metric absolute tolerance: {v['metric_absolute_tolerance']}",
                  f"Max |reconstructed - saved-model prediction|: {v['reconstruction_max_absolute_difference']:.12g}",
                  f"Max |original reporting-cache prediction - saved-model prediction|: {v['reporting_cache_max_absolute_difference']:.12g}",
                  f"Max |cached weight - saved-layer weight|: {v['weight_cache_max_absolute_difference']:.12g}",
                  f"Standalone expert/gate vs embedded components: {v['standalone_component_max_absolute_differences']}",
                  f"Log-scale clipping settings and observed clipping: {v['log_scale_clipping']}",
                  f"Density profile verification: {v['density_profiles'] or 'N/A: density not used'}", ""]
    lines += ["Figure implementation and style",
        "Calls imbal.regression.plot_true_vs_predictions (imbal/regression/plot_true_vs_predictions.py). The existing function creates the scatter, limits, diagonal, and axes.",
        "Historical style references: development-tests/10-2026/oct-2026-Tommy/plot_figures_for_saved_models_sep_c.py and ..._sep_e.py call imbal without color, marker, point-size, or axis-label overrides.",
        "Following the requested green-only correction, all samples use the imbal default translucent green (#00FF0044), in original test-row order. No region colors or region legend are added.",
        "The helper's default circular markers, font sizes, margins, 7 x 6 inch figure, True Label / Predicted Label axes, limits, and black dashed perfect-prediction line are preserved.",
        "No title, metric annotation, threshold line, or additional legend. Region membership remains available in the prediction CSVs and diagnostic reports.",
        "PNG is 2100 x 1800 at 300 DPI; PDF is vector output with embedded TrueType fonts.", "",
        "Source locations for reproduction",
        "For each dataset, December 9/10 sep_*_experiment.py: load_sep_*_dataset, load_saved_ensemble, report_split.",
        "December 9/10 sep_*_models.py: BoundedLogScale, InverseUncertainty, NormalizedGaussianKDE, NormalizeExpertWeights, build_density_profile, combine_expert_outputs, build_ensemble.",
        "December 9/10 sep_*_training.py: create_prediction_cache, mix_cached_predictions, aore_components.",
        "November 29/30 sep_*_training.py and sep_*_kde.py: sequential selection, weighted KDE and routed inference.",
        "December 1/2 sep_*_data.py, sep_*_metrics.py, sep_*_models.py: MORE preprocessing, discrepancy weights, summary SD and specialist inclusion.",
        "October 7/16 gated-ensemble-with-density-trust-sep-*-*.py: previous elevated-region diagnostics.",
        "source_manifest.json records SHA-256 values and confirms original source/data/model/result bytes did not change during the analysis."]
    write_text("implementation_verification.txt", "\n".join(lines))


def write_summary(results, validation, analyses, verification, tops):
    summaries = results[results.row_type == "summary"]
    lines = ["Paper 4 results summary", "", "Best configurations by mean test AORE over available seeds"]
    for dataset in ("sep_c", "sep_e"):
        label = dataset.upper().replace("_", "-")
        part = summaries[summaries.dataset == label]
        winner = part.loc[part.aore.idxmin()]
        expected = "Regression gate + density + uncertainty" if dataset == "sep_c" else "Regression gate + uncertainty"
        assert winner.configuration == expected
        v = verification[dataset]
        lines.append(f"{label}: {winner.configuration}, seed 42; overall MAE={winner.overall_mae:.9f}, common MAE={v['recalculated_metrics']['common_mae']:.9f}, rare MAE={winner.rare_mae:.9f}, AORE={winner.aore:.9f}.")
        lines.append(f"Saved ensemble inference reproduces these results within 2e-6 absolute metric tolerance; maximum reconstruction difference is {v['reconstruction_max_absolute_difference']:.3g}.")
        seed_rows = results[(results.dataset == label) & (results.row_type == "seed")]
        best_seed = seed_rows.loc[seed_rows.aore.idxmin()]
        lines.append(f"Lowest individual result across eligible configurations: {best_seed.configuration}, seed {int(best_seed.seed)}, AORE={best_seed.aore:.9f}.")
    lines += ["The SEP-E single-seed minimum must not be confused with the best configuration mean. The requested gate configurations are the selected diagnostic models.",
              "The gate comparisons have only one seed each; the earlier configurations average five seeds. These observed rankings do not establish across-seed or statistical superiority.", "", "Sequential expert group"]
    for dataset in ("sep_c", "sep_e"):
        label = dataset.upper().replace("_", "-")
        part = summaries.set_index(["dataset", "configuration"])
        seq = part.loc[(label, "Sequential weighted KDE")]
        baseline = part.loc[(label, "Standard regression baseline")]
        counts = validation[validation.dataset == dataset].groupby("seed").accepted_experts.first()
        lines.append(f"{label}: routed weighted-KDE AORE={seq.aore:.6f} +/- {seq.aore_std:.6f} (population SD, five seeds), versus baseline {baseline.aore:.6f} +/- {baseline.aore_std:.6f}; difference={seq.aore - baseline.aore:+.6f}. Accepted experts by seed: {dict(counts)}.")
    lines += ["Every SEP-C run rejected its second expert. SEP-E seeds 42 and 44 accepted five experts; seeds 43, 45 and 46 retained one. Full acceptance/rejection MSE changes are in sequential_validation_history.csv and aggregate_results.txt.",
              "Separate unweighted sequential KDE results were not saved in these folders. Weighted-KDE full_mean outputs are kept only as separately labeled inference ablations.", "", "MORE group (specialist enabled)"]
    for label in ("SEP-C", "SEP-E"):
        part = summaries[summaries.dataset == label].set_index("configuration")
        for name in ("Standard regression baseline", "MORE", "MORE + KDE", "MORE + common-only KDE"):
            row = part.loc[name]
            lines.append(f"{label} {name}: overall MAE={row.overall_mae:.6f}, rare MAE={row.rare_mae:.6f}, AORE={row.aore:.6f} +/- {row.aore_std:.6f} (n=5).")
    lines += ["Common-only KDE gives the lowest SEP-C MORE-family mean AORE; all-target KDE gives the lowest SEP-E MORE-family mean AORE. Their baselines and seed variability are shown above; the pattern is dataset-dependent.",
              "", "Specialized common/rare expert group"]
    for label in ("SEP-C", "SEP-E"):
        part = summaries[(summaries.dataset == label) & summaries.configuration.str.contains("gate")]
        lines.append(table(part[["configuration", "overall_mae", "rare_mae", "aore", "seed_count"]]))
        p = part.set_index("configuration")
        delta_density = p.loc["Regression gate + density + uncertainty", "aore"] - p.loc["Regression gate + uncertainty", "aore"]
        delta_pcc = p.loc["Regression gate + density + uncertainty + ensemble PCC", "aore"] - p.loc["Regression gate + density + uncertainty", "aore"]
        lines.append(f"{label}: adding density to regression-gate uncertainty changes AORE by {delta_density:+.6f}; adding ensemble PCC to density+uncertainty changes it by {delta_pcc:+.6f} (seed 42 comparisons).")
    lines += ["", "Selected-model expert and weighting diagnostics"]
    for dataset, groups in analyses.items():
        lines.append(dataset.upper().replace("_", "-"))
        for group in ("common (including elevated)", "rare", "elevated (subset of common)"):
            g = groups[group]
            lines.append(f"{group}, n={g['sample_count']}: common-expert MAE={g['common_mae']:.6f}, rare-expert MAE={g['rare_mae']:.6f}, ensemble MAE={g['ensemble_mae']:.6f}; mean common/rare weights={g['common_mean_weight']:.6f}/{g['rare_mean_weight']:.6f}.")
            lines.append(f"Common expert closer on {g['common_expert_more_accurate']['percent']:.2f}%; rare expert closer on {g['rare_expert_more_accurate']['percent']:.2f}%; closer expert receives larger weight on {g['more_accurate_expert_receives_larger_weight']['percent']:.2f}% of all group samples.")
            lines.append(f"Ensemble beats both experts on {g['ensemble_more_accurate_than_both_experts']['percent']:.2f}%; is worse than the better expert on {g['ensemble_less_accurate_than_better_expert']['percent']:.2f}%. Pearson scale/error r: common={g['common_scale_error_pearson_r']:.6f}, rare={g['rare_scale_error_pearson_r']:.6f}.")
        top = tops[dataset]
        lines.append("Five largest rare errors (original indices): " + "; ".join(f"{int(r.test_sample_index)}: AE={r.absolute_prediction_error:.6f}" for _, r in top.iterrows()) + ".")
        same_side = ((top.common_expert_prediction - top.actual_target) * (top.rare_expert_prediction - top.actual_target) > 0)
        common_better = top.common_expert_absolute_error < top.rare_expert_absolute_error
        less_accurate_majority = (common_better & (top.common_expert_normalized_weight < .5)) | (~common_better & (top.rare_expert_normalized_weight < .5))
        lines.append(f"Among these five, {int(same_side.sum())} have both experts on the same side of the target; {int(less_accurate_majority.sum())} give most weight to the less accurate expert. Per-sample gate, density, scale and trust values and numerical interpretations are in {dataset}_top5_rare_errors.txt.")
        if dataset == "sep_c":
            sample = top.iloc[0]
            lines.append(f"The most severe weighting failure is sample {int(sample.test_sample_index)}: rare-expert AE={sample.rare_expert_absolute_error:.6f}, but rare weight={sample.rare_expert_normalized_weight:.8g}, giving ensemble AE={sample.absolute_prediction_error:.6f}. Its gate, uncertainty trust, and density trust all favor the less accurate common expert.")
            lines.append("Across rare samples the common expert's scale/error correlation is negative, while the rare expert's correlation is moderately positive. Within this small rare group, common-expert inverse-scale trust does not reliably signal its errors. Elevated samples also show weak weight alignment (30.77%), with ensemble MAE exceeding the common expert's MAE.")
        else:
            lines.append("Rare-region weighting usually favors the closer expert, but the rare expert's scale/error correlation is near zero (-0.0360), offering little evidence of useful linear error ranking within that region. The five largest rare errors already give effectively all weight to the better expert; their remaining underprediction cannot be repaired by mixing these two predictions differently.")
        lines.append("")
    lines += ["Interpretation limits",
        "Scale/error correlation alone does not establish uncertainty calibration. Weight alignment measures how often the closer expert is emphasized, but an interpolated ensemble can beat both when their errors have opposite signs.",
        "Large errors with both predictions on the same side cannot be eliminated by reweighting those predictions. When the better expert gets little weight, the component tables identify which multipliers favor the other expert without inferring an unobserved cause.",
        "SEP-C has only 15 rare test samples; percentages move in increments of 6.67%. SEP-E has 1,340 rare test samples.",
        "No model was retrained; all conclusions use saved results and held-out test inference. All source artifacts were checked for unchanged contents.",
        "For reproduction, open run_analysis.py in PyCharm using the repository .venv. README.txt explains files, units, missing values, and dependencies."]
    write_text("results_summary.txt", "\n".join(lines))


def write_reports(results, validation, frames, verification, data_evidence):
    write_aggregate_report(results, validation)
    analyses, tops = {}, {}
    for dataset, frame in frames.items():
        analyses[dataset] = analyze_experts(dataset, frame)
        tops[dataset] = top_rare_errors(dataset, frame)
        plot_predictions(dataset, frame)
    (OUTPUT / "expert_comparison_statistics.json").write_text(json.dumps(analyses, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_verification(verification, data_evidence, results)
    write_summary(results, validation, analyses, verification, tops)
    import tensorflow as tf
    import matplotlib
    write_text("README.txt", f"""Thesis paper 4 analysis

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

Environment used: Python {sys.version.split()[0]}, TensorFlow {tf.__version__},
Keras {tf.keras.__version__}, NumPy {np.__version__}, pandas {pd.__version__},
matplotlib {matplotlib.__version__}. Existing repository dependencies are reused.
""")
