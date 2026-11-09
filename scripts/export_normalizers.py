"""Export matched no-move denominators without requiring other methods."""

import argparse
import json
import math
from pathlib import Path

from reference.reporting.movebench_results import read_metric_scores
from steppy.artifacts import (
    artifact_identities,
    identity_hash,
    reference_manifest,
    sha256,
    write_json,
)
from steppy.compiled_data import CompiledDataset
from steppy.config import ROOT, load_config
from steppy.taxonomy import load_taxonomy_vocabulary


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
    reference = reference_manifest()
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
            expected = reference["groups"][horizon][split]
            if (
                sum(r["count"] for r in records.values()) != expected["count"]
                or sum(bool(r["count"]) for r in records.values())
                != expected["studies"]
            ):
                raise ValueError(f"reference coverage mismatch: {horizon} {split}")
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
    write_json(
        ROOT / "reference_results/normalizers-verification.json",
        {
            "path": str(args.output.resolve()),
            "sha256": sha256(args.output),
            "groups": reference["groups"],
            "count": 5780416,
        },
    )


if __name__ == "__main__":
    main()
