import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from movebench.geometry import LOCAL_GEOMETRY

from steppy.artifacts import (
    artifact_identities,
    benchmark_manifest,
    identity_hash,
    sha256,
    write_json,
)
from steppy.compiled_data import CompiledDataset
from steppy.config import ROOT, load_config
from steppy.taxonomy import load_taxonomy_vocabulary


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-manifest", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/full_evaluation_normalizers.json",
    )
    args = parser.parse_args()
    config = load_config("configs/models/raw-gaussian-fourier.yaml")
    identities = artifact_identities(config)
    compiled = CompiledDataset(
        config["data"]["evaluation_dataset"],
        load_taxonomy_vocabulary(config["data"]["taxonomy_csv"]),
    )
    benchmark = json.loads(args.benchmark_manifest.read_text())
    runs = {}
    for run in benchmark["planned_runs"]:
        if (
            run["method"] == "baseline_nomove"
            and run["covariate_set"] == "alphaearth_only"
            and run["geometry"] == identities["geometry"]
        ):
            key = run["timescale"], run["study_id"]
            if key in runs and runs[key] != run["run_key"]:
                raise ValueError(f"duplicate no-move runs: {key}")
            runs[key] = run["run_key"]
    groups = {}
    cohort = benchmark_manifest()
    for horizon in config["evaluation"]["horizons"]:
        groups[horizon] = {}
        for split in config["evaluation"]["splits"]:
            records = {}
            for name in compiled.manifest.study_order:
                source = compiled.study(name)
                rows = source.evaluation_rows(split, horizon)
                ids = sorted(
                    int(source.point_ids[row]) for row in ([] if rows is None else rows)
                )
                if len(set(ids)) != len(ids):
                    raise ValueError(f"duplicate compiled identities: {name}")
                record = {
                    "count": len(ids),
                    "identity_sha256": identity_hash([(name, point) for point in ids]),
                    "study_manifest_sha256": compiled.manifest.studies[name][
                        "manifest_sha256"
                    ],
                    "baseline_nomove_mean_energy_m": None,
                    "source": None,
                }
                if ids:
                    run_dir = args.results_root / "runs" / runs[horizon, name]
                    scores, provenance = read_metric_scores(
                        run_dir,
                        split,
                        method="baseline_nomove",
                        timescale=horizon,
                        study_id=name,
                    )
                    if set(scores) != set(ids):
                        raise ValueError(
                            f"no-move coverage mismatch: {horizon} {split} {name}"
                        )
                    mean = sum(scores[point] for point in ids) / len(ids)
                    if not math.isfinite(mean) or mean <= 0:
                        raise ValueError("nonpositive no-move denominator")
                    record.update(baseline_nomove_mean_energy_m=mean, source=provenance)
                records[name] = record
            expected = cohort["groups"][horizon][split]
            if (
                sum(r["count"] for r in records.values()) != expected["count"]
                or sum(bool(r["count"]) for r in records.values())
                != expected["studies"]
            ):
                raise ValueError(f"benchmark coverage mismatch: {horizon} {split}")
            groups[horizon][split] = records
            print(horizon, split, expected["count"], "verified", flush=True)
    payload = {
        "format": "steppy.full-normalizers.v1",
        "evaluation_dataset_sha256": identities["evaluation_dataset"],
        "geometry": identities["geometry"],
        "target_time_tolerance_factor": 2.0,
        "benchmark_manifest": str(args.benchmark_manifest.resolve()),
        "benchmark_manifest_sha256": sha256(args.benchmark_manifest),
        "groups": groups,
    }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
