from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import movebench.paths as movebench_paths
import torch
from movebench import Study
from movebench.bench import config as bench_config
from movebench.geometry import LOCAL_GEOMETRY
from movebench.study import resolve_study_selection

from step_lvm.movebench_results import (
    BASELINES,
    RESULTS_ROOT,
    SPLITS,
    read_baseline_study_scores,
    resolve_baseline_runs,
)


TIMESCALES = tuple(bench_config.TIMESCALES)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select fixed validation cohorts from native MoveBench metrics."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--timescales",
        nargs="+",
        choices=TIMESCALES,
        default=list(TIMESCALES),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/archive/vision/beery/movebench"),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
    )
    return parser.parse_args()


def selection_sha256(rows):
    identities = [(row["study_id"], row["point_id_start"]) for row in rows]
    return hashlib.sha256(
        json.dumps(identities, separators=(",", ":")).encode()
    ).hexdigest()


def study_rows(study_id, timescale, split, run_dirs):
    try:
        method_scores, common_ids, provenance = read_baseline_study_scores(
            run_dirs, timescale, study_id, split
        )
    except FileNotFoundError:
        return [], {}
    if not common_ids:
        return [], provenance

    study = Study(study_id)
    config = bench_config.resolve_timescale(timescale, study_id=study_id)
    chips = study.chip_dataset(
        split=split,
        selected_splits=["train", split],
        layers_config=str(movebench_paths.repo_root() / config["layers_config"]),
        output_hw=tuple(config["output_hw"]),
        normalize=False,
        mode="steps",
    )
    steps = chips.step_starts_df.set_index("point_id_start", verify_integrity=True)
    rows = []
    for point_id in sorted(common_ids & set(int(value) for value in steps.index)):
        row = steps.loc[point_id]
        rows.append(
            {
                "study_id": study_id,
                "point_id_start": int(point_id),
                "point_id_end": int(row["point_id_end"]),
                "timestamp_ns": int(row["timestamp"].value),
                "timestamp_end_ns": int(row["timestamp_end"].value),
                "energy_score_m": {
                    baseline: method_scores[baseline][point_id]
                    for baseline in BASELINES
                },
            }
        )
    return rows, provenance


def select_rows(rows, count, seed):
    rows = sorted(rows, key=lambda row: (row["study_id"], row["point_id_start"]))
    if len(rows) < count:
        raise ValueError(
            f"requested {count} validation rows from an eligible pool of {len(rows)}"
        )
    order = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(seed)
    )[:count]
    return [rows[index] for index in order.tolist()]


def source_metrics_sha256(provenance):
    digest = hashlib.sha256()
    for study_id, methods in sorted(provenance.items()):
        for method, source in sorted(methods.items()):
            digest.update(
                json.dumps(
                    (study_id, method, source),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            )
            digest.update(b"\n")
    return digest.hexdigest()


def main():
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to replace fixed manifest: {args.output}")
    os.environ["MOVEBENCH_DATA_ROOT"] = str(args.data_root)
    run_dirs, sources = resolve_baseline_runs(
        args.results_root, tuple(args.timescales)
    )
    studies = list(resolve_study_selection("all"))
    manifest = {
        "version": 4,
        "cohort_version": "4",
        "seed": args.seed,
        "num_samples_per_split": args.num_samples,
        "splits": list(SPLITS),
        "geometry": LOCAL_GEOMETRY,
        "baselines": sources,
        "selection": (
            "torch.randperm(seed) over lexicographically sorted identities "
            "with native finite metrics for every baseline"
        ),
        "timescales": {},
    }

    for timescale in args.timescales:
        manifest["timescales"][timescale] = {}
        for split in SPLITS:
            eligible = []
            provenance = {}
            for study_id in studies:
                rows, sources_by_method = study_rows(
                    study_id, timescale, split, run_dirs
                )
                eligible.extend(rows)
                if sources_by_method:
                    provenance[study_id] = sources_by_method
            selected = select_rows(eligible, args.num_samples, args.seed)
            manifest["timescales"][timescale][split] = {
                "eligible_count": len(eligible),
                "source_metrics_sha256": source_metrics_sha256(provenance),
                "selection_sha256": selection_sha256(selected),
                "samples": selected,
            }
            print(
                f"{timescale} {split}: selected {len(selected)} "
                f"from {len(eligible)} eligible rows"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
