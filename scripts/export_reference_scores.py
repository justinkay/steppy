"""Export verified, already-computed historical per-study scores for diagnostics."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from steppy.artifacts import ROOT, reference_manifest, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-full-evaluation", type=Path, required=True)
    parser.add_argument(
        "--normalizers",
        type=Path,
        default=ROOT / "artifacts/full_evaluation_normalizers.json",
    )
    args = parser.parse_args()
    reference = reference_manifest()
    normalizers = json.loads(args.normalizers.read_text())
    groups, sources = {}, {}
    for horizon, splits in reference["groups"].items():
        directory = args.historical_full_evaluation / horizon / "step_180000"
        summary_path, metrics_path = (
            directory / "summary.json",
            directory / "study_metrics.csv.gz",
        )
        summary = json.loads(summary_path.read_text())
        if (
            summary["checkpoint_sha256"] != reference["sha256"]["checkpoint"]
            or summary["evaluation_dataset_sha256"]
            != reference["sha256"]["evaluation_dataset"]
            or summary["geometry"] != reference["geometry"]
            or summary["timescale"] != horizon
            or summary["study_metrics_sha256"] != sha256(metrics_path)
        ):
            raise ValueError("historical score provenance mismatch")
        groups[horizon] = {split: {} for split in splits}
        with gzip.open(metrics_path, "rt", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["method"] != "steppy" or row["cohort"] != "common":
                    continue
                split, study = row["split"], row["study_id"]
                record = normalizers["groups"][horizon][split][study]
                if int(row["num_points"]) != record["count"] or not math.isclose(
                    float(row["no_move_mean_energy_score_m"]),
                    record["baseline_nomove_mean_energy_m"],
                    rel_tol=1e-12,
                    abs_tol=1e-8,
                ):
                    raise ValueError("historical normalizer or case count differs")
                if study in groups[horizon][split]:
                    raise ValueError("duplicate historical study")
                groups[horizon][split][study] = {
                    "count": record["count"],
                    "identity_sha256": record["identity_sha256"],
                    "mean_energy_m": float(row["mean_energy_score_m"]),
                    "normalized_energy": float(row["normalized_energy_score"]),
                }
        for split, expected in splits.items():
            records = groups[horizon][split]
            assert (
                len(records) == expected["studies"]
                and sum(r["count"] for r in records.values()) == expected["count"]
            )
            assert math.isclose(
                sum(r["normalized_energy"] for r in records.values()) / len(records),
                expected["score"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        sources[horizon] = {
            "summary": str(summary_path.resolve()),
            "summary_sha256": sha256(summary_path),
            "study_metrics_sha256": sha256(metrics_path),
        }
    write_json(
        ROOT / "reference_results/historical-study-metrics.json",
        {
            "source_checkpoint_sha256": reference["sha256"]["checkpoint"],
            "evaluation_dataset_sha256": reference["sha256"]["evaluation_dataset"],
            "normalizers_sha256": sha256(args.normalizers),
            "geometry": reference["geometry"],
            "sources": sources,
            "groups": groups,
        },
    )
    print("Verified historical per-study metrics for all eight complete groups")


if __name__ == "__main__":
    main()
