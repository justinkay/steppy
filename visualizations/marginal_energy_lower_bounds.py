from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from movebench import Study
from movebench.bench import config as bench_config
from movebench.geometry import LOCAL_GEOMETRY, local_xy_m_from_lonlat
from movebench.trajectories import (
    SET_COL,
    fit_interval_step_support,
    load_trajectories_csv,
    select_step_starts_with_support,
)

from full_evaluate import read_scores
from step_lvm.movebench_results import (
    BASELINES,
    SPLITS,
    read_baseline_study_scores,
    resolve_baseline_runs,
)
from step_lvm.training import write_json


TIMESCALES = tuple(bench_config.TIMESCALES)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate marginal energy lower bounds on full-evaluation cohorts."
    )
    parser.add_argument("summaries", nargs=4, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/archive/vision/beery/movebench")
    )
    return parser.parse_args()


def lower_bound(xy, max_pairs, seed):
    count = len(xy)
    if count < 2:
        return None
    num_pairs = count * (count - 1) // 2
    if num_pairs <= max_pairs:
        distances = pdist(xy)
        standard_error = 0.0
        estimator = "exact"
    else:
        generator = np.random.default_rng(seed)
        left = generator.integers(count, size=max_pairs)
        right = (left + generator.integers(1, count, size=max_pairs)) % count
        differences = xy[left] - xy[right]
        distances = np.hypot(differences[:, 0], differences[:, 1])
        standard_error = float(distances.std(ddof=1) / math.sqrt(max_pairs))
        num_pairs = max_pairs
        estimator = "monte_carlo"
    return {
        "energy_m": float(distances.mean() / 2.0),
        "monte_carlo_standard_error_m": standard_error / 2.0,
        "num_pairs": num_pairs,
        "estimator": estimator,
    }


def metric_rows(path):
    rows = {split: {} for split in SPLITS}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["cohort"] == "common" and row["method"] == "baseline_nomove":
                rows[row["split"]][row["study_id"]] = {
                    "num_points": int(row["num_points"]),
                    "no_move_energy_m": float(row["mean_energy_score_m"]),
                }
    return rows


def score_study(task):
    timescale, study_id, split_configs, max_pairs = task
    study = Study(study_id)
    plan = bench_config.resolve_timescale(timescale, study_id=study_id)["plan"]
    trajectories = load_trajectories_csv(study.trajectories_path)
    spec = plan.step_spec
    support = fit_interval_step_support(
        trajectories[trajectories[SET_COL] == "train"],
        step_time_s=int(spec.step_time_s),
        gap_q=float(spec.gap_q),
        step_q=float(spec.step_q),
        max_step_q=float(spec.max_step_q),
        step_multiplier=float(spec.step_multiplier),
    )
    results = {}
    for split, config in split_configs.items():
        steps = select_step_starts_with_support(
            trajectories[trajectories[SET_COL].isin(("train", split))].copy(),
            step_time_s=int(spec.step_time_s),
            gap_q=float(spec.gap_q),
            support=support,
        )
        steps = steps[steps[SET_COL] == split].set_index(
            "point_id_start", verify_integrity=True
        )
        model_ids = set(read_scores(Path(config["model_scores"]), study_id))
        run_dirs = {
            baseline: {
                (timescale, study_id): Path(config["baseline_run_dirs"][baseline])
            }
            for baseline in BASELINES
        }
        _, baseline_ids, _ = read_baseline_study_scores(
            run_dirs, timescale, study_id, split
        )
        common_ids = sorted(model_ids & baseline_ids)
        if len(common_ids) != config["num_points"]:
            raise ValueError(f"common cohort mismatch: {timescale} {split} {study_id}")
        if len(common_ids) < 2:
            results[split] = None
            continue
        selected = steps.loc[common_ids]
        x_m, y_m = local_xy_m_from_lonlat(
            selected["start_lon"].to_numpy(),
            selected["start_lat"].to_numpy(),
            selected["end_lon"].to_numpy(),
            selected["end_lat"].to_numpy(),
        )
        xy = np.column_stack((x_m, y_m))
        seed = int.from_bytes(
            hashlib.sha256(f"{timescale}\0{split}\0{study_id}".encode()).digest()[:8],
            "little",
        )
        result = lower_bound(xy, max_pairs, seed)
        result["num_points"] = len(common_ids)
        result["normalized_energy"] = (
            result["energy_m"] / config["no_move_energy_m"]
        )
        result["normalized_monte_carlo_standard_error"] = (
            result["monte_carlo_standard_error_m"] / config["no_move_energy_m"]
        )
        results[split] = result
    return timescale, study_id, results


def main():
    args = parse_args()
    os.environ["MOVEBENCH_DATA_ROOT"] = str(args.data_root)
    panels = {}
    tasks = []
    for timescale, summary_path in zip(TIMESCALES, args.summaries):
        summary = json.loads(summary_path.read_text())
        if summary["timescale"] != timescale:
            raise ValueError(f"expected {timescale}, got {summary['timescale']}")
        output_dir = summary_path.parent
        baseline_runs, _ = resolve_baseline_runs(
            args.data_root / "results/bench", (timescale,)
        )
        rows = metric_rows(output_dir / "study_metrics.csv.gz")
        panels[timescale] = {split: {} for split in SPLITS}
        studies = sorted(set().union(*(set(rows[split]) for split in SPLITS)))
        for study_id in studies:
            configs = {}
            for split in SPLITS:
                if study_id not in rows[split]:
                    continue
                configs[split] = {
                    **rows[split][study_id],
                    "model_scores": str(output_dir / split / f"{study_id}.csv.gz"),
                    "baseline_run_dirs": {
                        baseline: str(
                            baseline_runs[baseline][(timescale, study_id)]
                        )
                        for baseline in BASELINES
                    },
                }
            tasks.append((timescale, study_id, configs, args.max_pairs))

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for timescale, study_id, results in executor.map(score_study, tasks):
            for split, result in results.items():
                panels[timescale][split][study_id] = result

    output = {
        "version": 2,
        "definition": "0.5 * E[d(X, X')] for distinct ground-truth steps",
        "geometry": LOCAL_GEOMETRY,
        "max_pairs_per_study": args.max_pairs,
        "timescales": {},
    }
    for timescale in TIMESCALES:
        output["timescales"][timescale] = {"splits": {}}
        for split in SPLITS:
            studies = panels[timescale][split]
            included = {study: value for study, value in studies.items() if value}
            normalized = [value["normalized_energy"] for value in included.values()]
            errors = [
                value["normalized_monte_carlo_standard_error"]
                for value in included.values()
            ]
            output["timescales"][timescale]["splits"][split] = {
                "normalized_study_macro_energy": float(np.mean(normalized)),
                "normalized_monte_carlo_standard_error": float(
                    np.linalg.norm(errors) / len(errors)
                ),
                "raw_study_macro_energy_m": float(
                    np.mean([value["energy_m"] for value in included.values()])
                ),
                "num_studies": len(included),
                "excluded_fewer_than_two_points": sorted(
                    study for study, value in studies.items() if value is None
                ),
                "studies": included,
            }
    write_json(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
