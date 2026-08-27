from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import movebench.paths as movebench_paths
from movebench.geometry import LOCAL_GEOMETRY


SPLITS = ("test_temporal", "test_individual")
RESULTS_ROOT = movebench_paths.repo_root() / "results" / "bench"
MAIN_RESULTS_MANIFEST = "main_results__96b65be433e81a6f.json"
BASELINE_SPECS = {
    "baseline_nomove": {
        "method": "baseline_nomove",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
    "baseline_constvel": {
        "method": "baseline_constvel",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
    "baseline_randomwalk": {
        "method": "baseline_randomwalk",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
    "issf_linear_alphaearth_only": {
        "method": "issf_linear",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
    "issf_mlp_alphaearth_only": {
        "method": "issf_mlp",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
    "deepssf_alphaearth_only": {
        "method": "deepssf",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
    "moveformer_alphaearth_only": {
        "method": "moveformer",
        "covariate_set": "alphaearth_only",
        "manifest": MAIN_RESULTS_MANIFEST,
    },
}
BASELINES = tuple(BASELINE_SPECS)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_baseline_runs(results_root, timescales):
    results_root = Path(results_root)
    run_dirs = {key: {} for key in BASELINES}
    sources = {}
    for key, spec in BASELINE_SPECS.items():
        manifest_path = results_root / "manifests" / spec["manifest"]
        manifest = json.loads(manifest_path.read_text())
        shared = {
            run["timescale"]: results_root / "runs" / run["run_key"]
            for run in manifest["planned_runs"]
            if run.get("full_shared_training_run")
        }
        for run in manifest["planned_runs"]:
            if (
                run["method"] != spec["method"]
                or run["covariate_set"] != spec["covariate_set"]
                or run["timescale"] not in timescales
            ):
                continue
            run_dir = results_root / "runs" / run["run_key"]
            if spec.get("shared_predictions"):
                run_dir = (
                    shared[run["timescale"]]
                    / "study_scores"
                    / run["study_id"]
                )
            identity = (run["timescale"], run["study_id"])
            previous = run_dirs[key].setdefault(identity, run_dir)
            if previous != run_dir:
                raise ValueError(f"duplicate MoveBench runs for {key} {identity}")
        sources[key] = {
            **spec,
            "source_manifest": str(manifest_path),
            "source_manifest_sha256": sha256(manifest_path),
        }
    return run_dirs, sources


def read_metric_scores(run_dir, split, *, method, timescale, study_id):
    run_dir = Path(run_dir)
    resolved_path = run_dir / "resolved_run.json"
    summary_path = run_dir / "final_metrics" / split / "summary.json"
    scores_path = run_dir / "final_metrics" / split / "energy_by_step.csv.gz"
    resolved = json.loads(resolved_path.read_text())
    summary = json.loads(summary_path.read_text())
    for name, payload in (("run", resolved), ("metric summary", summary)):
        if payload.get("geometry") != LOCAL_GEOMETRY:
            raise ValueError(
                f"{name} geometry mismatch in {run_dir}: "
                f"{payload.get('geometry')!r} != {LOCAL_GEOMETRY!r}"
            )
    expected = {
        "method": method,
        "timescale": timescale,
        "study_id": study_id,
    }
    for field, value in expected.items():
        if str(resolved[field]) != str(value):
            raise ValueError(
                f"MoveBench run identity mismatch in {run_dir}: "
                f"{field}={resolved[field]!r}, expected {value!r}"
            )
    if summary["split_key"] != split:
        raise ValueError(f"MoveBench metric split mismatch in {summary_path}")

    scores = {}
    with gzip.open(scores_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            point_id = int(row["point_id_start"])
            score = float(row["energy_score"])
            if point_id in scores or not math.isfinite(score):
                raise ValueError(f"invalid MoveBench metric row in {scores_path}")
            scores[point_id] = score
    if len(scores) != int(summary["n_steps_scored"]):
        raise ValueError(f"MoveBench metric row-count mismatch in {scores_path}")
    return scores, {
        "run_dir": str(run_dir),
        "resolved_run_sha256": sha256(resolved_path),
        "summary_sha256": sha256(summary_path),
        "energy_by_step_sha256": sha256(scores_path),
    }


def read_baseline_study_scores(run_dirs, timescale, study_id, split):
    scores = {}
    provenance = {}
    identity = (timescale, study_id)
    for baseline, spec in BASELINE_SPECS.items():
        run_dir = run_dirs[baseline].get(identity)
        if run_dir is None:
            raise FileNotFoundError(
                f"missing MoveBench run for {baseline} {timescale} {study_id}"
            )
        scores[baseline], provenance[baseline] = read_metric_scores(
            run_dir,
            split,
            method=spec["method"],
            timescale=timescale,
            study_id=study_id,
        )
    common_ids = set(scores[BASELINES[0]])
    for method_scores in scores.values():
        common_ids.intersection_update(method_scores)
    return scores, common_ids, provenance
