"""PyCharm Run: best-model test density versus Laplace uncertainty.

Density is evaluated at each expert's prediction, as requested. SEP-C uses
the saved density layers; SEP-E's uncertainty-only model receives a separate
post-hoc density diagnostic using its original training-region KDE functions.
No neural network is trained, changed, or resaved. No arguments are required.
"""
from __future__ import annotations

from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.dont_write_bytecode = True
OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from run_analysis import BEST_RUNS, folder, package_outputs, read_json, relative, sha256, source_snapshot


def save_scatter(density, uncertainty, stem, diagnostic_only):
    """Match imbal's green-only scatter styling without a misleading y=x line.

    imbal has no density-versus-uncertainty plotting function. Its
    plot_true_vs_predictions helper imposes equal axes and a perfect-prediction
    line, which have no meaning for these different quantities. Use the same
    matplotlib defaults, 7x6 inches, and #00FF0044 circles instead.
    """
    with plt.rc_context({"pdf.fonttype": 42}):
        figure, axes = plt.subplots(figsize=(7, 6))
        scatter = axes.scatter(density, uncertainty, color="#00FF0044")
        prefix = "Diagnostic normalized" if diagnostic_only else "Normalized"
        axes.set_xlabel(f"{prefix} density at expert prediction")
        axes.set_ylabel("Uncertainty (Laplace scale)")
        axes.set_xlim(-0.05, 1.05)
        axes.set_ylim(0, float(np.max(uncertainty)) * 1.05)
        # Check the actual plotted coordinates and color before exporting.
        np.testing.assert_allclose(np.asarray(scatter.get_offsets()), np.column_stack((density, uncertainty)))
        np.testing.assert_allclose(scatter.get_facecolors(), [[0, 1, 0, 68 / 255]])
        assert not axes.lines and axes.get_legend() is None
        figure.savefig(OUTPUT / f"{stem}.png", dpi=300)
        figure.savefig(OUTPUT / f"{stem}.pdf")
        plt.close(figure)
    with Image.open(OUTPUT / f"{stem}.png") as image:
        assert image.size == (2100, 1800)
        np.testing.assert_allclose(image.info["dpi"], (300, 300), rtol=0, atol=.01)


def analyze_model(dataset):
    import tensorflow as tf

    directory = folder(dataset, "gate")
    sys.path.insert(0, str(directory))
    experiment = importlib.import_module(f"{dataset}_experiment")
    models = importlib.import_module(f"{dataset}_models")
    assert Path(experiment.__file__).resolve().parent == directory.resolve()
    run_name = f"{dataset}_{BEST_RUNS[dataset]}"
    suffix = "density-uncertainty" if dataset == "sep_c" else "uncertainty"
    runner_path = directory / f"gated-ensemble-regression-gate-{dataset.replace('_', '-')}-{suffix}.py"
    spec = importlib.util.spec_from_file_location(f"density_plot_runner_{dataset}", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    settings = replace(runner.create_settings(), load_saved_model=True, show_visualizations=False)
    assert settings.run_name == run_name and settings.seed == 42

    _, training_targets, test_features, test_targets = getattr(experiment, f"load_{dataset}_dataset")(settings.data_directory)
    ensemble, common_expert, rare_expert, _, _ = experiment.load_saved_ensemble(settings)
    previous = pd.read_csv(OUTPUT / f"{dataset}_best_model_predictions.csv")
    np.testing.assert_array_equal(previous.test_sample_index, np.arange(len(test_targets)))
    np.testing.assert_allclose(previous.actual_target, test_targets.reshape(-1), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(previous.seed, settings.seed)
    model_path = settings.model_directory / "ensemble.keras"
    assert previous.source_model_file.eq(relative(model_path)).all()

    evidence = {"run_name": run_name, "seed": settings.seed, "model_file": relative(model_path),
                "model_sha256": sha256(model_path), "test_sample_count": len(test_targets),
                "density_used_by_model": settings.use_density, "neural_network_retrained": False,
                "density_query": "each expert's own prediction", "uncertainty": "Laplace scale b=exp(bounded log_scale)",
                "experts": {}}
    output_frames = []
    for name, expert in (("common", common_expert), ("rare", rare_expert)):
        print(f"{run_name}: evaluating {name} expert on all {len(test_features)} test samples...", flush=True)
        output = models.predict_in_batches(expert, test_features, settings.prediction_batch_size)
        prediction, log_scale = output[:, 0], output[:, 1]
        uncertainty = np.asarray(tf.exp(log_scale))
        np.testing.assert_allclose(prediction, previous[f"{name}_expert_prediction"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(log_scale, previous[f"{name}_expert_predicted_log_scale"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(uncertainty, previous[f"{name}_expert_laplace_scale"], rtol=1e-6, atol=1e-6)
        training_values = training_targets.reshape(-1)
        region = training_values < experiment.RARE_THRESHOLD if name == "common" else training_values >= experiment.RARE_THRESHOLD
        references = training_values[region]

        if settings.use_density:
            density_layer = ensemble.get_layer(f"{name}_expert_density")
            np.testing.assert_array_equal(density_layer.training_targets_list, references)
            profile = {"training_targets": np.asarray(density_layer.training_targets_list, dtype="float32"),
                       "bandwidth": density_layer.bandwidth, "maximum_density": density_layer.maximum_density}
            source = "saved ensemble density layer"
        else:
            # This model has no density layers. Compute a training-only KDE for
            # this diagnostic, with the exact original experiment functions.
            print(f"Building diagnostic {name} KDE from {len(references)} original training-region targets...", flush=True)
            profile = models.build_density_profile(references, settings)
            density_layer = models.NormalizedGaussianKDE(
                **profile, query_chunk_size=settings.density_query_chunk_size,
                reference_chunk_size=settings.density_reference_chunk_size)
            source = "post-hoc training-region KDE; not used by the saved ensemble"
            assert previous[f"{name}_expert_density_trust"].isna().all()
        density = np.asarray(density_layer(prediction[:, None])).reshape(-1)
        if settings.use_density:
            np.testing.assert_allclose(density, previous[f"{name}_expert_density_trust"], rtol=3e-6, atol=3e-7)
        assert np.isfinite(density).all() and np.isfinite(uncertainty).all()
        assert np.all((density >= models.DENSITY_EPSILON) & (density <= 1))
        assert np.all(uncertainty > 0)

        # Independent NumPy evaluation of a fixed subset checks the serialized/
        # TensorFlow density layer against the original Gaussian KDE routine.
        check_indices = np.unique(np.r_[np.linspace(0, len(prediction) - 1, 16, dtype=int),
                                        np.argmin(density), np.argmax(density)])
        raw_density = models.gaussian_kde_density(prediction[check_indices], profile["training_targets"],
                                                  profile["bandwidth"], settings.density_query_chunk_size,
                                                  settings.density_reference_chunk_size)
        expected = np.clip(raw_density / profile["maximum_density"], models.DENSITY_EPSILON, 1)
        np.testing.assert_allclose(density[check_indices], expected, rtol=5e-6, atol=5e-7)
        qualifier = "diagnostic_density" if not settings.use_density else "density"
        stem = f"{run_name}_seed_{settings.seed}_test_{name}_expert_{qualifier}_vs_uncertainty"
        save_scatter(density, uncertainty, stem, diagnostic_only=not settings.use_density)

        frame = pd.DataFrame({"test_sample_index": previous.test_sample_index,
                              "actual_target": test_targets.reshape(-1), "target_region": previous.target_region,
                              "expert": name, "expert_prediction": prediction, "expert_log_scale": log_scale,
                              "normalized_density_at_prediction": density, "uncertainty_laplace_scale": uncertainty,
                              "density_used_by_model": settings.use_density, "density_source": source,
                              "model_run_name": run_name, "seed": settings.seed})
        output_frames.append(frame)
        evidence["experts"][name] = {"reference_count": len(references), "bandwidth": profile["bandwidth"],
            "maximum_density": profile["maximum_density"], "density_source": source, "plot_stem": stem,
            "density_min": float(density.min()), "density_max": float(density.max()),
            "density_floor_count": int(np.sum(density <= models.DENSITY_EPSILON)),
            "density_ceiling_count": int(np.sum(density >= 1)),
            "uncertainty_min": float(uncertainty.min()), "uncertainty_max": float(uncertainty.max()),
            "pearson_r": float(np.corrcoef(density, uncertainty)[0, 1]),
            "spearman_rho": float(spearmanr(density, uncertainty).statistic),
            "numpy_density_check_count": len(check_indices),
            "numpy_density_check_max_absolute_difference": float(np.max(abs(expected - density[check_indices]))),
            "prediction_max_difference_vs_existing_diagnostics": float(np.max(abs(prediction - previous[f"{name}_expert_prediction"])))}
    csv_path = OUTPUT / f"{run_name}_seed_{settings.seed}_test_density_vs_uncertainty.csv"
    combined = pd.concat(output_frames, ignore_index=True)
    combined.to_csv(csv_path, index=False, float_format="%.17g")
    reread = pd.read_csv(csv_path)
    np.testing.assert_allclose(reread.normalized_density_at_prediction, combined.normalized_density_at_prediction, rtol=0, atol=1e-15)
    np.testing.assert_allclose(reread.uncertainty_laplace_scale, combined.uncertainty_laplace_scale, rtol=0, atol=1e-14)
    evidence["csv_file"] = csv_path.name
    sys.path.remove(str(directory))
    return evidence


def write_notes(evidence):
    lines = ["Best-model density versus uncertainty on the original test sets", "",
        "Model selection follows the existing analysis: best configuration mean AORE, seed 42.",
        "SEP-C: regression gate + density + uncertainty (AORE 0.862631246).",
        "SEP-E: regression gate + uncertainty (AORE 0.320824191).",
        "The SEP-E model is NOT replaced by the density+uncertainty variant.", "",
        "X axis: each expert's Gaussian KDE, evaluated at that expert's predicted target.",
        "Reference targets are from that expert's ORIGINAL TRAINING region: common y < ln(10), rare y >= ln(10).",
        "Density is divided by its maximum at the training reference targets, then clipped to [1e-7,1], exactly as in the original density-trust implementation.",
        "Y axis: expert Laplace scale b = exp(s), with s the saved bounded log-scale output. Larger b means greater predicted uncertainty. This is not inverse-uncertainty trust exp(-s).",
        "Each expert plot includes ALL test samples, including samples outside the expert's own training region. Nothing is filtered, downsampled, or pooled across experts.",
        "There is no single ensemble Laplace scale in these saved models, so common and rare experts are plotted separately.", "",
        "SEP-C densities come directly from the saved ensemble KDE layers and agree with the existing prediction CSV.",
        "SEP-E's best model uses uncertainty alone: it has no saved density-trust layers. Its plotted densities are POST-HOC DIAGNOSTICS computed using the original build_density_profile and NormalizedGaussianKDE functions on that model's training-region targets.",
        "SEP-E training means its original training+validation concatenation. Test targets are never used to fit or normalize a KDE.",
        "The SEP-E diagnostic densities are not ensemble weights and were not used to make the predictions or select the model.",
        "No neural network is trained, modified, or resaved. Existing prediction CSVs and predicted-versus-actual figures remain unchanged.", "",
        "Style: green-only #00FF0044 circles, default matplotlib font and marker sizes, 7 x 6 inches, white background, matching imbal's existing predicted-versus-actual style.",
        "No dedicated imbal function exists for this relationship. A direct matplotlib scatter preserves the style without the unrelated y=x line or identical-axis limits of plot_true_vs_predictions.",
        "Each file is named with dataset, exact run name, seed, test split, and expert. SEP-E names additionally identify diagnostic density.",
        "PNG: 2100 x 1800, 300 DPI. PDF: vector output. Axes use linear scales; no regression line or correlation annotation is added.", "",
        "Descriptive correlations (all test samples, within each expert; not evidence of causation or uncertainty calibration):"]
    for dataset, result in evidence.items():
        lines += ["", f"{dataset.upper().replace('_', '-')}: {result['run_name']}; seed={result['seed']}; test n={result['test_sample_count']}",
                  f"Model source: {result['model_file']}", f"Model SHA-256: {result['model_sha256']}"]
        for expert, info in result["experts"].items():
            lines += [f"{expert}: reference n={info['reference_count']}, h={info['bandwidth']:.10g}, normalization maximum={info['maximum_density']:.10g}.",
                      f"  Pearson r={info['pearson_r']:.6f}; Spearman rho={info['spearman_rho']:.6f}.",
                      f"  Density floor/ceiling counts={info['density_floor_count']}/{info['density_ceiling_count']}; uncertainty range={info['uncertainty_min']:.8g} to {info['uncertainty_max']:.8g}.",
                      f"  Files: {info['plot_stem']}.png and .pdf"]
    lines += ["", "Reproduce: open plot_density_vs_uncertainty.py in PyCharm with the project .venv and press Run. No arguments are needed. The script also refreshes thesis_paper_4_analysis.zip.",
              "Validation: expert predictions/scales match the already verified best-model CSVs; original target rows and model identities match; KDE layers are checked against NumPy evaluation; plotted coordinates, green color and export dimensions are checked."]
    (OUTPUT / "density_vs_uncertainty_notes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    original_sources = source_snapshot()
    protected = [*OUTPUT.glob("*_best_model_predictions.csv"), *OUTPUT.glob("*_pred_vs_actual.*")]
    existing_outputs = {path: sha256(path) for path in protected}
    evidence = {dataset: analyze_model(dataset) for dataset in ("sep_c", "sep_e")}
    assert original_sources == source_snapshot(), "Original artifacts changed"
    assert existing_outputs == {path: sha256(path) for path in protected}, "Existing prediction artifacts changed"
    write_notes(evidence)
    (OUTPUT / "density_vs_uncertainty_verification.json").write_text(
        json.dumps({"original_source_files_unchanged": True, "existing_prediction_outputs_unchanged": True,
                    "datasets": evidence}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    package_outputs()
    print("Four green-only expert plots saved as PDF and 300-DPI PNG; all checks passed.", flush=True)


if __name__ == "__main__":
    main()
