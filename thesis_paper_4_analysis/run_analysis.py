"""Reproduce paper 4 results without training or modifying any experiment.

Open this file in PyCharm and Run with the project's .venv. No arguments or
working-directory changes are needed. Outputs and the ZIP are regenerated.
The original experiment modules, model archives, and CSVs must remain in place.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from dataclasses import replace
from pathlib import Path
import sys
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.dont_write_bytecode = True
OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

THRESHOLD = np.log(10.0)
METRICS = ("overall_mae", "common_mae", "rare_mae", "aore")
CONFIGURATIONS = [
    "Standard regression baseline", "Sequential unweighted KDE", "Sequential weighted KDE",
    "MORE", "MORE + KDE", "MORE + common-only KDE", "Classification gate + uncertainty",
    "Classification gate + density + uncertainty", "Regression gate + uncertainty",
    "Regression gate + density + uncertainty", "Regression gate + density + uncertainty + ensemble PCC",
]
FOLDERS = {
    "sep_c": {"sequential": "11-2026/11-29-2026-Dan", "more": "12-2026/12-1-2026-Dan", "gate": "12-2026/12-9-2026-Dan"},
    "sep_e": {"sequential": "11-2026/11-30-2026-Dan", "more": "12-2026/12-2-2026-Dan", "gate": "12-2026/12-10-2026-Dan"},
}
BEST_RUNS = {"sep_c": "regression_gate_density_uncertainty", "sep_e": "regression_gate_uncertainty"}


def folder(dataset, group):
    return ROOT / "development-tests" / FOLDERS[dataset][group]


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(filename, value):
    (OUTPUT / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_snapshot():
    """Hash source files before/after, including diagnostic files we never run."""
    paths = set()
    for dataset in FOLDERS:
        for group in FOLDERS[dataset]:
            paths.update(p for p in folder(dataset, group).rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts)
    for day in ("10-7-2026-Dan", "10-16-2026-Dan"):
        paths.update((ROOT / "development-tests" / "10-2026" / day).glob("*.csv"))
    paths.add(ROOT / "imbal/regression/plot_true_vs_predictions.py")
    return {relative(p): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(paths)}


def region_counts(targets):
    values = np.asarray(targets).reshape(-1)
    return {"total": len(values), "common_including_elevated": int(np.sum(values < THRESHOLD)),
            "common_below_zero": int(np.sum(values < 0)),
            "elevated": int(np.sum((values >= 0) & (values < THRESHOLD))),
            "rare": int(np.sum(values >= THRESHOLD))}


def collect_dataset_evidence():
    """Verify identical input copies across campaigns, retaining original row order."""
    evidence = {}
    for dataset, day, target, splits in [
        ("sep_c", "10-7-2026-Dan", "ln_peak_intensity", ("training", "testing")),
        ("sep_e", "10-16-2026-Dan", "p16.4_tplus6", ("training", "validation", "test")),
    ]:
        original = ROOT / "development-tests/10-2026" / day
        dataset_info = {"target_column": target, "data_directory": relative(original), "splits": {}, "copies": []}
        for split in splits:
            name = f"sep_10mev_{split}_pseudo_labeled.csv" if dataset == "sep_c" else f"sep_e_log_normalized_{split}.csv"
            path = original / name
            if not path.is_file():
                raise FileNotFoundError(f"Required original data artifact missing: {path}")
            frame = pd.read_csv(path)
            y = frame[target].to_numpy()
            dataset_info["splits"][split] = {"path": relative(path), "sha256": sha256(path),
                "feature_count": len(frame.columns) - 1, "counts": region_counts(y),
                "float32_counts": region_counts(y.astype("float32")), "feature_columns": list(frame.drop(columns=target).columns)}
            assert region_counts(y) == region_counts(y.astype("float32")), "Target dtype changes a region assignment"
            for group in ("sequential", "more"):
                copy = folder(dataset, group) / name
                if not copy.is_file():
                    raise FileNotFoundError(f"Required campaign input missing: {copy}")
                copied = pd.read_csv(copy)
                # Files can have different line endings while representing identical arrays.
                pd.testing.assert_frame_equal(frame, copied, check_exact=True)
                dataset_info["copies"].append({"path": relative(copy), "identical_parsed_data": True,
                                                "identical_bytes": sha256(copy) == sha256(path)})
        evidence[dataset] = dataset_info
    return evidence


def aggregate_results(data_evidence):
    rows, validation_rows, extra_modes, inventory = [], [], [], []

    def add(dataset, configuration, path, runs, mode, reported_summary=None):
        source = relative(path)
        n = len(runs)
        run_rows = []
        for seed, metrics in runs:
            m = dict(metrics)
            common_source = "saved result"
            if "common_mae" not in m:
                split = "testing" if dataset == "sep_c" else "test"
                counts = data_evidence[dataset]["splits"][split]["counts"]
                m["common_mae"] = (counts["total"] * m["overall_mae"] - counts["rare"] * m["rare_mae"]) / counts["common_including_elevated"]
                common_source = "derived from saved overall/rare MAE and verified test counts; float32 rounding applies"
            aore_delta = m["aore"] - (m["overall_mae"] + m["rare_mae"]) / 2
            assert abs(aore_delta) < 2e-7, (source, seed, aore_delta)
            row = {"dataset": dataset.upper().replace("_", "-"), "configuration": configuration,
                   "row_type": "seed", "seed": seed, "seed_count": n, "status": "available",
                   **{key: m[key] for key in METRICS}, "aore_formula_difference": aore_delta,
                   "source_file": source, "evaluation_mode": mode, "common_mae_source": common_source}
            rows.append(row)
            run_rows.append(row)
        summary = {"dataset": dataset.upper().replace("_", "-"), "configuration": configuration,
                   "row_type": "summary", "seed": None, "seed_count": n, "status": "available",
                   "source_file": source, "evaluation_mode": mode, "common_mae_source": run_rows[0]["common_mae_source"]}
        for key in METRICS:
            values = [r[key] for r in run_rows]
            summary[key] = float(np.mean(values))
            # Match the existing MORE reporting convention; no spurious zero SD for one seed.
            summary[key + "_std"] = float(np.std(values, ddof=0)) if n > 1 else None
            summary[key + "_sample_std"] = float(np.std(values, ddof=1)) if n > 1 else None
            if reported_summary is not None:
                saved = reported_summary[key]
                saved_mean = saved["mean"] if isinstance(saved, dict) else saved
                assert np.isclose(summary[key], saved_mean, rtol=0, atol=1e-12)
                if isinstance(saved, dict):
                    assert np.isclose(summary[key + "_std"], saved["std"], rtol=0, atol=1e-12)
        summary["aore_formula_difference"] = summary["aore"] - (summary["overall_mae"] + summary["rare_mae"]) / 2
        rows.append(summary)

    for dataset in FOLDERS:
        sequential_path = folder(dataset, "sequential") / "saved_results" / f"{dataset}_sequential_weighted_kde.json"
        saved = read_json(sequential_path)
        add(dataset, "Sequential weighted KDE", sequential_path,
            [(r["seed"], r["test"]["routed"]) for r in saved["runs"]], "routed", saved["average_test"]["routed"])
        rows.append({"dataset": dataset.upper().replace("_", "-"), "configuration": "Sequential unweighted KDE",
                     "row_type": "summary", "seed_count": 0, "status": "no saved results in requested folders",
                     "evaluation_mode": "unavailable", "source_file": relative(folder(dataset, "sequential"))})
        for run in saved["runs"]:
            previous = None
            for step in run["validation_history"]:
                current = step["validation_mse"]
                change = None if previous is None else previous - current
                relative_change = None if previous is None else change / previous
                if relative_change is not None:
                    assert np.isclose(relative_change, step["relative_improvement"], rtol=0, atol=1e-12)
                validation_rows.append({"dataset": dataset, "seed": run["seed"],
                    "accepted_experts": run["accepted_experts"], "attempted_experts": run["attempted_experts"],
                    "expert_number": step["expert_number"], "accepted": step["accepted"],
                    "previous_accepted_validation_mse": previous, "validation_mse": current,
                    "absolute_mse_improvement": change, "relative_mse_improvement": relative_change,
                    "relative_mse_improvement_percent": None if relative_change is None else relative_change * 100,
                    "source_file": relative(sequential_path)})
                if step["accepted"]:
                    previous = current
            for mode in ("full_quality_weighted", "full_mean"):
                extra_modes.append({"dataset": dataset, "seed": run["seed"], "mode": mode, **run["test"][mode]})
            archive = folder(dataset, "sequential") / "saved_models" / f"{dataset}_sequential_weighted_kde" / f"seed_{run['seed']}.zip"
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                expert_count = sum(n.startswith("expert_") and n.endswith(".keras") for n in names)
                assert expert_count == run["accepted_experts"]
                inventory.append({"dataset": dataset, "path": relative(archive), "seed": run["seed"],
                                  "expert_count": expert_count, "members": names})

        for suffix, method, label in [("more", "baseline", CONFIGURATIONS[0]), ("more", "more", "MORE"),
                                      ("more_kde", "more", "MORE + KDE"), ("more_kde_common_only", "more", "MORE + common-only KDE")]:
            path = folder(dataset, "more") / "saved_results" / f"{dataset}_{suffix}.json"
            result = read_json(path)["methods"][method]
            add(dataset, label, path, [(r["seed"], r["test"]["full"]) for r in result["runs"]],
                "full (specialist enabled for MORE)", result["test_summary"]["full"])
            for run in result["runs"]:
                archive = folder(dataset, "more") / "saved_models" / f"{dataset}_{suffix}" / method / f"seed_{run['seed']}.zip"
                with zipfile.ZipFile(archive) as z:
                    metadata = json.loads(z.read("metadata.json"))
                    assert metadata["seed"] == run["seed"] and metadata["method"] == method
                    inventory.append({"dataset": dataset, "path": relative(archive), "seed": run["seed"],
                                      "method": method, "members": z.namelist()})

        for suffix, label in [
            ("classification_gate_uncertainty", CONFIGURATIONS[6]),
            ("classification_gate_density_uncertainty", CONFIGURATIONS[7]),
            ("regression_gate_uncertainty", CONFIGURATIONS[8]),
            ("regression_gate_density_uncertainty", CONFIGURATIONS[9]),
            ("regression_gate_density_uncertainty_ensemble_pcc", CONFIGURATIONS[10]),
        ]:
            path = folder(dataset, "gate") / "saved_results" / f"{dataset}_{suffix}.json"
            result = read_json(path)
            add(dataset, label, path, [(result["seed"], result["test"])], "complete gated ensemble")
            for component in ("common_expert", "rare_expert", "gate", "ensemble"):
                model = folder(dataset, "gate") / "saved_models" / f"{dataset}_{suffix}" / f"{component}.keras"
                with zipfile.ZipFile(model) as z:
                    config = json.loads(z.read("config.json"))
                    inventory.append({"dataset": dataset, "path": relative(model), "seed": result["seed"],
                                      "model_name": config["config"]["name"], "members": z.namelist()})
    frame = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(CONFIGURATIONS)}
    frame["_order"] = frame.configuration.map(order)
    frame = frame.sort_values(["dataset", "_order", "row_type", "seed"], na_position="first").drop(columns="_order")
    frame.to_csv(OUTPUT / "aggregate_results.csv", index=False, float_format="%.17g")
    pd.DataFrame(validation_rows).to_csv(OUTPUT / "sequential_validation_history.csv", index=False, float_format="%.17g")
    pd.DataFrame(extra_modes).to_csv(OUTPUT / "sequential_additional_inference_modes.csv", index=False, float_format="%.17g")
    write_json("model_artifact_inventory.json", inventory)
    return frame, pd.DataFrame(validation_rows)


def infer_best(dataset):
    """Only invoke original read/load/predict functions; never run_experiment()."""
    import tensorflow as tf
    from tensorflow import keras

    directory = folder(dataset, "gate")
    sys.path.insert(0, str(directory))
    experiment = importlib.import_module(f"{dataset}_experiment")
    models = importlib.import_module(f"{dataset}_models")
    training = importlib.import_module(f"{dataset}_training")
    assert Path(experiment.__file__).resolve().parent == directory.resolve()
    run_name = f"{dataset}_{BEST_RUNS[dataset]}"
    quality_suffix = "density-uncertainty" if dataset == "sep_c" else "uncertainty"
    runner_path = directory / f"gated-ensemble-regression-gate-{dataset.replace('_', '-')}-{quality_suffix}.py"
    spec = importlib.util.spec_from_file_location(f"thesis_original_runner_{dataset}", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)  # Its training entry point is protected by __main__.
    settings = replace(runner.create_settings(), load_saved_model=True, show_visualizations=False)
    assert settings.run_name == run_name
    original = read_json(directory / "saved_results" / f"{run_name}.json")
    loader = getattr(experiment, f"load_{dataset}_dataset")
    x_train, y_train, x_test, y_test = loader(settings.data_directory)
    ensemble, common, rare, gate, profiles = experiment.load_saved_ensemble(settings)
    predict = models.predict_in_batches
    common_output = predict(common, x_test, settings.prediction_batch_size)
    rare_output = predict(rare, x_test, settings.prediction_batch_size)
    gate_output = predict(gate, x_test, settings.prediction_batch_size)
    cache = training.create_prediction_cache(common, rare, x_test, profiles, settings)
    cached_prediction, cached_weights = training.mix_cached_predictions(gate_output, cache)
    saved_prediction = predict(ensemble, x_test, settings.prediction_batch_size).reshape(-1)
    weight_model = keras.Model(ensemble.inputs[0], ensemble.get_layer("normalized_expert_weights").output)
    weights = predict(weight_model, x_test, settings.prediction_batch_size)
    reconstructed = np.sum(np.column_stack([common_output[:, 0], rare_output[:, 0]]) * weights, axis=1)
    tolerance = {"atol": 1e-5, "rtol": 1e-5}
    np.testing.assert_allclose(reconstructed, saved_prediction, **tolerance)
    np.testing.assert_allclose(cached_prediction, saved_prediction, **tolerance)
    np.testing.assert_allclose(cached_weights, weights, **tolerance)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-7, rtol=0)
    assert np.all(weights >= 0)
    target = y_test.reshape(-1)
    test_file = settings.data_directory / ("sep_10mev_testing_pseudo_labeled.csv" if dataset == "sep_c" else "sep_e_log_normalized_test.csv")
    input_frame = pd.read_csv(test_file)
    frame = pd.DataFrame({
        "test_sample_index": input_frame.index.to_numpy(), "csv_line_number": input_frame.index.to_numpy() + 2,
        "actual_target": target, "original_csv_target": input_frame[experiment.TARGET_COLUMN].to_numpy(),
        "target_region": np.where(target >= THRESHOLD, "rare", np.where(target >= 0, "elevated", "common")),
        "metric_region": np.where(target >= THRESHOLD, "rare", "common"),
        "common_expert_prediction": common_output[:, 0], "rare_expert_prediction": rare_output[:, 0],
        "raw_common_gate_output": gate_output[:, 0], "raw_rare_gate_output": gate_output[:, 1],
    })
    density_info, clipping, component_comparisons = {}, {}, {}
    for i, (name, expert, output) in enumerate((("common", common, common_output), ("rare", rare, rare_output))):
        raw_model = keras.Model(expert.inputs[0], expert.get_layer(f"{name}_expert_raw_log_scale").output)
        raw_log_scale = predict(raw_model, x_test, settings.prediction_batch_size).reshape(-1)
        log_scale = output[:, 1]
        inverse_layer = ensemble.get_layer(f"{name}_expert_inverse_uncertainty")
        trust = np.asarray(inverse_layer(log_scale[:, None])).reshape(-1)
        frame[f"{name}_expert_raw_log_scale"] = raw_log_scale
        frame[f"{name}_expert_predicted_log_scale"] = log_scale
        frame[f"{name}_expert_laplace_scale"] = np.asarray(tf.exp(log_scale))
        frame[f"{name}_expert_uncertainty_trust"] = trust
        frame[f"{name}_expert_density_trust"] = np.nan
        if settings.use_density:
            layer = ensemble.get_layer(f"{name}_expert_density")
            density = np.asarray(layer(output[:, :1])).reshape(-1)
            frame[f"{name}_expert_density_trust"] = density
            references = np.asarray(layer.training_targets_list, dtype="float32")
            expected = y_train.reshape(-1)[(y_train.reshape(-1) < THRESHOLD) if i == 0 else (y_train.reshape(-1) >= THRESHOLD)]
            np.testing.assert_array_equal(references, expected)
            # Recheck the original construction rule; inference itself uses serialized artifacts.
            recomputed = models.build_density_profile(expected, settings)
            np.testing.assert_allclose([layer.bandwidth, layer.maximum_density],
                                       [recomputed["bandwidth"], recomputed["maximum_density"]], atol=1e-12, rtol=1e-12)
            density_info[name] = {"reference_count": len(references), "bandwidth": layer.bandwidth,
                "maximum_density": layer.maximum_density, "references_match_training_region": True,
                "construction_rule_matches_saved_profile": True,
                "test_floor_count": int(np.sum(density <= models.DENSITY_EPSILON)),
                "test_ceiling_count": int(np.sum(density >= 1.0))}
        frame[f"{name}_expert_normalized_weight"] = weights[:, i]
        frame[f"{name}_expert_absolute_error"] = np.abs(output[:, 0] - target)
        clip_layer = expert.get_layer(f"{name}_expert_log_scale")
        clipping[name] = {"minimum": clip_layer.minimum, "maximum": clip_layer.maximum,
                         "test_clipped_count": int(np.sum(raw_log_scale != log_scale))}
        standalone = keras.models.load_model(settings.model_directory / f"{name}_expert.keras", compile=False)
        standalone_output = predict(standalone, x_test, settings.prediction_batch_size)
        np.testing.assert_allclose(standalone_output, output, **tolerance)
        component_comparisons[name] = float(np.max(np.abs(standalone_output - output)))
    standalone_gate = keras.models.load_model(settings.model_directory / "gate.keras", compile=False)
    standalone_gate_output = predict(standalone_gate, x_test, settings.prediction_batch_size)
    np.testing.assert_allclose(standalone_gate_output, gate_output, **tolerance)
    component_comparisons["gate"] = float(np.max(np.abs(standalone_gate_output - gate_output)))
    frame["final_ensemble_prediction"] = saved_prediction
    frame["reconstructed_ensemble_prediction"] = reconstructed
    frame["original_reporting_prediction"] = cached_prediction
    frame["signed_prediction_error"] = saved_prediction - target
    frame["absolute_prediction_error"] = np.abs(saved_prediction - target)
    frame["source_test_file"] = relative(test_file)
    frame["source_model_file"] = relative(settings.model_directory / "ensemble.keras")
    frame["seed"] = original["seed"]
    overall, rare_mae, aore = training.aore_components(target, saved_prediction, target >= THRESHOLD)
    metrics = {"overall_mae": overall, "common_mae": float(frame.loc[frame.metric_region == "common", "absolute_prediction_error"].mean()),
               "rare_mae": rare_mae, "aore": aore}
    deltas = {key: metrics[key] - original["test"][key] for key in original["test"]}
    for key, delta in deltas.items():
        assert abs(delta) < 2e-6, (dataset, key, delta)
    csv_path = OUTPUT / f"{dataset}_best_model_predictions.csv"
    frame.to_csv(csv_path, index=False, float_format="%.17g")
    roundtrip = pd.read_csv(csv_path)
    errors64 = np.abs(roundtrip.final_ensemble_prediction - roundtrip.actual_target)
    rare64 = float(errors64[roundtrip.metric_region == "rare"].mean())
    csv_metrics = {"overall_mae": float(errors64.mean()), "rare_mae": rare64, "aore": (float(errors64.mean()) + rare64) / 2}
    for key in csv_metrics:
        assert abs(csv_metrics[key] - original["test"][key]) < 2e-6
    verification = {"run_name": run_name, "seed": original["seed"], "model_file": relative(settings.model_directory / "ensemble.keras"),
        "training_counts": region_counts(y_train), "test_counts": region_counts(target), "input_count": x_test.shape[1],
        "saved_metrics": original["test"], "recalculated_metrics": metrics, "metric_differences": deltas,
        "csv_float64_recalculated_metrics": csv_metrics, "prediction_tolerance": tolerance, "metric_absolute_tolerance": 2e-6,
        "reconstruction_max_absolute_difference": float(np.max(np.abs(reconstructed - saved_prediction))),
        "reporting_cache_max_absolute_difference": float(np.max(np.abs(cached_prediction - saved_prediction))),
        "weight_cache_max_absolute_difference": float(np.max(np.abs(cached_weights - weights))),
        "standalone_component_max_absolute_differences": component_comparisons,
        "density_profiles": density_info, "log_scale_clipping": clipping,
        "gate_activation": gate.layers[-1].get_config()["activation"],
        "density_used": settings.use_density, "preprocessing_artifacts_missing": [], "retraining_performed": False}
    print(dataset, metrics, "max reconstruction difference", verification["reconstruction_max_absolute_difference"], flush=True)
    sys.path.remove(str(directory))
    return frame, verification


def package_outputs():
    destination = OUTPUT.with_suffix(".zip")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, (Path(OUTPUT.name) / path.relative_to(OUTPUT)).as_posix())
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
    print(f"Packaged {destination}", flush=True)


def main():
    from analysis_reports import write_reports
    print("Checking source artifacts and dataset copies...", flush=True)
    before = source_snapshot()
    data_evidence = collect_dataset_evidence()
    results, validation = aggregate_results(data_evidence)
    frames, verification = {}, {}
    for dataset in FOLDERS:
        print(f"Loading and evaluating {dataset} saved ensemble...", flush=True)
        frames[dataset], verification[dataset] = infer_best(dataset)
    write_json("dataset_verification.json", data_evidence)
    write_json("prediction_verification.json", verification)
    write_reports(results, validation, frames, verification, data_evidence)
    after = source_snapshot()
    assert before == after, "Source artifacts changed during analysis"
    write_json("source_manifest.json", {"source_files_unchanged": True, "file_count": len(before), "files": before})
    from verify_outputs import verify_outputs
    verify_outputs()
    package_outputs()


if __name__ == "__main__":
    main()
