from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from movebench import Study
from movebench.geometry import LOCAL_GEOMETRY
from movebench.study import resolve_study_selection
from movebench.trajectories import (
    SET_COL,
    fit_interval_step_support,
    load_trajectories_csv,
    select_step_starts_with_support,
)
import torch

from reference.reporting.movebench_results import (
    BASELINES,
    RESULTS_ROOT,
    SPLITS,
    read_baseline_study_scores,
    resolve_baseline_runs,
)
from reference.preparation.timescales import (
    MOVEMENT_TIMESCALES,
    resolve_movement_timescale,
)


TIMESCALES = tuple(MOVEMENT_TIMESCALES)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select fixed validation cohorts from native MoveBench metrics."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=5000)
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
    trajectories = load_trajectories_csv(study.trajectories_path)
    spec = resolve_movement_timescale(timescale)
    support = fit_interval_step_support(
        trajectories[trajectories[SET_COL] == "train"],
        step_time_s=spec.step_time_s,
        gap_q=spec.gap_q,
        step_q=spec.step_q,
        max_step_q=spec.max_step_q,
        step_multiplier=spec.step_multiplier,
    )
    steps = select_step_starts_with_support(
        trajectories[trajectories[SET_COL].isin(("train", split))].copy(),
        step_time_s=spec.step_time_s,
        gap_q=spec.gap_q,
        support=support,
    )
    steps = steps[steps[SET_COL] == split].set_index(
        "point_id_start", verify_integrity=True
    )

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
    rows_by_study = {}
    for row in rows:
        rows_by_study.setdefault(row["study_id"], []).append(row)
    if len(rows_by_study) > count:
        raise ValueError(
            f"requested {count} validation rows for {len(rows_by_study)} studies"
        )

    sample_counts = {study_id: 0 for study_id in rows_by_study}
    remaining = count
    while remaining:
        for study_id, study_rows in rows_by_study.items():
            if sample_counts[study_id] < len(study_rows):
                sample_counts[study_id] += 1
                remaining -= 1
                if not remaining:
                    break

    generator = torch.Generator().manual_seed(seed)
    selected = []
    for study_id, study_rows in rows_by_study.items():
        order = torch.randperm(len(study_rows), generator=generator)
        selected.extend(
            study_rows[index]
            for index in order[: sample_counts[study_id]].tolist()
        )
    order = torch.randperm(len(selected), generator=generator)
    return [selected[index] for index in order.tolist()]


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
        "version": 5,
        "cohort_version": "5",
        "seed": args.seed,
        "num_samples_per_split": args.num_samples,
        "splits": list(SPLITS),
        "geometry": LOCAL_GEOMETRY,
        "baselines": sources,
        "selection": (
            "equalized study quotas with torch.randperm(seed) within each study "
            "over identities with native finite metrics for every baseline"
        ),
        "timescales": {},
    }

    for timescale in args.timescales:
        manifest["timescales"][timescale] = {}
        for split in SPLITS:
            eligible = []
            eligible_by_study = {}
            provenance = {}
            for study_id in studies:
                rows, sources_by_method = study_rows(
                    study_id, timescale, split, run_dirs
                )
                eligible.extend(rows)
                if rows:
                    eligible_by_study[study_id] = rows
                if sources_by_method:
                    provenance[study_id] = sources_by_method
            selected = select_rows(eligible, args.num_samples, args.seed)
            sample_counts = Counter(row["study_id"] for row in selected)
            manifest["timescales"][timescale][split] = {
                "eligible_count": len(eligible),
                "eligible_study_count": len(eligible_by_study),
                "source_metrics_sha256": source_metrics_sha256(provenance),
                "selection_sha256": selection_sha256(selected),
                "studies": {
                    study_id: {
                        "eligible_count": len(rows),
                        "sample_count": sample_counts[study_id],
                        "baseline_nomove_mean_energy_m": sum(
                            row["energy_score_m"]["baseline_nomove"]
                            for row in rows
                        )
                        / len(rows),
                    }
                    for study_id, rows in eligible_by_study.items()
                },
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
