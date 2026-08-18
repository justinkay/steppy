from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from movebench import Study
from movebench.bench import config as bench_config
from movebench.geometry import LOCAL_GEOMETRY, local_xy_m_from_lonlat
from movebench.trajectories import (
    INDIVIDUAL_COL,
    POINT_ID_COL,
    SET_COL,
    fit_interval_gap_cutoffs,
    fit_interval_step_support,
    load_trajectories_csv,
    prepare_interval_step_starts,
    select_step_starts_with_support,
)

from full_evaluate import read_scores
from step_lvm.movebench_results import (
    BASELINES,
    SPLITS,
    read_baseline_study_scores,
    resolve_baseline_runs,
)
from step_lvm.data import (
    TAXON_COL,
    _incoming_movement_metadata,
    time_features,
)
from step_lvm.training import write_json
from visualizations.marginal_energy_lower_bounds import TIMESCALES, metric_rows


SEQUENCE_LENGTHS = {"1h": 128, "12h": 64, "1d": 16, "7d": 8}
SCHEMES = ("velocity", "velocity_time")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate model-free contextual energy oracles."
    )
    parser.add_argument("summaries", nargs=4, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/archive/vision/beery/movebench")
    )
    return parser.parse_args()


def canonical_steps(xy, bearings, valid):
    output = xy.copy()
    x = xy[valid, 0]
    y = xy[valid, 1]
    angle = bearings[valid]
    output[valid, 0] = x * np.cos(angle) - y * np.sin(angle)
    output[valid, 1] = x * np.sin(angle) + y * np.cos(angle)
    return output


def matched_energy(
    outcomes,
    features,
    individuals,
    bursts,
    timestamps_ns,
    context_span_ns,
    neighbors,
):
    count = len(outcomes)
    values = {k: np.full(count, np.nan) for k in neighbors}
    if count < 2:
        return values
    tree = cKDTree(features)
    max_neighbors = max(neighbors)
    search_count = min(count, max(256, 8 * max_neighbors))
    _, candidates = tree.query(features, k=search_count)
    if search_count == 1:
        candidates = candidates[:, None]

    for index in range(count):
        choices = candidates[index]
        eligible = (
            (choices != index)
            & (
                (individuals[choices] != individuals[index])
                | (bursts[choices] != bursts[index])
                | (
                    np.abs(timestamps_ns[choices] - timestamps_ns[index])
                    > context_span_ns
                )
            )
        )
        choices = choices[eligible]
        if len(choices) < min(max_neighbors, count - 1) and search_count < count:
            _, choices = tree.query(features[index], k=count)
            eligible = (
                (choices != index)
                & (
                    (individuals[choices] != individuals[index])
                    | (bursts[choices] != bursts[index])
                    | (
                        np.abs(timestamps_ns[choices] - timestamps_ns[index])
                        > context_span_ns
                    )
                )
            )
            choices = choices[eligible]
        distances = np.linalg.norm(outcomes[choices] - outcomes[index], axis=1)
        for k in neighbors:
            if len(distances) >= k:
                values[k][index] = float(distances[:k].mean() / 2.0)
    return values


def standardized_velocity(previous_length, interval, valid):
    features = np.column_stack((np.log1p(previous_length), interval))
    features[~valid, 0] = 0.0
    for column in range(features.shape[1]):
        scale = features[:, column].std()
        if scale > 0:
            features[:, column] = (
                features[:, column] - features[:, column].mean()
            ) / scale
    return features


def score_split(
    timescale,
    study_id,
    split,
    config,
    trajectories,
    plan,
    support,
    neighbors,
):
    step_time_s = int(plan.step_spec.step_time_s)
    gap_q = float(plan.step_spec.gap_q)
    context = trajectories[trajectories[SET_COL].isin(("train", split))].copy()
    gap_cutoffs = fit_interval_gap_cutoffs(
        trajectories[trajectories[SET_COL] == "train"], gap_q=gap_q
    )
    prepared = prepare_interval_step_starts(
        context,
        step_time_s=step_time_s,
        gap_q=gap_q,
        gap_cutoffs=gap_cutoffs,
    )
    steps = select_step_starts_with_support(
        context,
        step_time_s=step_time_s,
        gap_q=gap_q,
        support=support,
    )
    steps = steps[steps[SET_COL] == split].reset_index(drop=True)
    metadata = _incoming_movement_metadata(
        prepared,
        steps,
        step_time_s=step_time_s,
        max_step_length_m=support.max_step_length_m,
    )
    steps["_row_index"] = np.arange(len(steps))
    taxon_by_point = (
        trajectories.drop_duplicates(POINT_ID_COL)
        .set_index(POINT_ID_COL)[TAXON_COL]
        .astype(str)
        .str.strip()
    )
    steps["taxon_name"] = steps["point_id_start"].map(taxon_by_point)
    steps = steps.set_index("point_id_start", verify_integrity=True)

    model_ids = set(read_scores(Path(config["model_scores"]), study_id))
    run_dirs = {
        baseline: {
            (timescale, study_id): Path(config["baseline_run_dirs"][baseline])
        }
        for baseline in BASELINES
    }
    baseline_scores, baseline_ids, _ = read_baseline_study_scores(
        run_dirs, timescale, study_id, split
    )
    no_move_scores = baseline_scores["baseline_nomove"]
    common_ids = sorted(model_ids & baseline_ids)
    if len(common_ids) != config["num_points"]:
        raise ValueError(f"common cohort mismatch: {timescale} {split} {study_id}")
    selected = steps.loc[common_ids]
    row_indices = selected["_row_index"].to_numpy(dtype=np.int64)
    valid = metadata["incoming_valid"][row_indices].numpy()
    bearings = metadata["start_bearing"][row_indices].numpy().astype(np.float64)
    previous_length = (
        metadata["previous_step_length_m"][row_indices].numpy().astype(np.float64)
    )
    interval = (
        metadata["incoming_interval_feature"][row_indices].numpy().astype(np.float64)
    )

    x_m, y_m = local_xy_m_from_lonlat(
        selected["start_lon"].to_numpy(),
        selected["start_lat"].to_numpy(),
        selected["end_lon"].to_numpy(),
        selected["end_lat"].to_numpy(),
    )
    xy = np.column_stack((x_m, y_m))
    outcomes = canonical_steps(xy, bearings, valid)
    velocity = standardized_velocity(previous_length, interval, valid)
    time = time_features(selected["timestamp"], selected["start_lon"]).numpy()
    scheme_features = {
        "velocity": velocity,
        "velocity_time": np.column_stack((velocity, time)),
    }
    individuals = selected[INDIVIDUAL_COL].astype(str).to_numpy()
    bursts = selected["burst_id"].to_numpy(dtype=np.int64)
    timestamps_ns = (
        selected["timestamp"]
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64, copy=False)
    )
    taxa = selected["taxon_name"].astype(str).to_numpy()
    no_move = np.asarray([no_move_scores[point] for point in common_ids])
    context_span_ns = (
        SEQUENCE_LENGTHS[timescale] * step_time_s * 1_000_000_000
    )

    output = {}
    for scheme, features in scheme_features.items():
        values = {k: np.full(len(selected), np.nan) for k in neighbors}
        for taxon in np.unique(taxa):
            for incoming_valid in (False, True):
                indices = np.flatnonzero((taxa == taxon) & (valid == incoming_valid))
                if not len(indices):
                    continue
                matched = matched_energy(
                    outcomes[indices],
                    features[indices],
                    individuals[indices],
                    bursts[indices],
                    timestamps_ns[indices],
                    context_span_ns,
                    neighbors,
                )
                for k in neighbors:
                    values[k][indices] = matched[k]
        output[scheme] = {}
        for k in neighbors:
            included = np.isfinite(values[k])
            if not included.any():
                output[scheme][str(k)] = {
                    "normalized_energy": None,
                    "energy_m": None,
                    "no_move_energy_m": None,
                    "num_points": 0,
                    "total_points": len(selected),
                }
                continue
            output[scheme][str(k)] = {
                "normalized_energy": float(
                    values[k][included].mean() / no_move[included].mean()
                ),
                "energy_m": float(values[k][included].mean()),
                "no_move_energy_m": float(no_move[included].mean()),
                "num_points": int(included.sum()),
                "total_points": len(selected),
            }
    return output


def score_study(task):
    timescale, study_id, split_configs, neighbors = task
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
    results = {
        split: score_split(
            timescale,
            study_id,
            split,
            config,
            trajectories,
            plan,
            support,
            neighbors,
        )
        for split, config in split_configs.items()
    }
    return timescale, study_id, results


def bootstrap_interval(values, seed, draws=10_000):
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(draws, len(values)), replace=True)
    return np.quantile(samples.mean(axis=1), (0.025, 0.975)).tolist()


def main():
    args = parse_args()
    os.environ["MOVEBENCH_DATA_ROOT"] = str(args.data_root)
    neighbors = sorted(set(args.neighbors))
    studies = {timescale: {split: {} for split in SPLITS} for timescale in TIMESCALES}
    tasks = []
    for timescale, summary_path in zip(TIMESCALES, args.summaries):
        summary = json.loads(summary_path.read_text())
        if summary["timescale"] != timescale:
            raise ValueError(f"expected {timescale}, got {summary['timescale']}")
        output_dir = summary_path.parent.resolve()
        baseline_runs, _ = resolve_baseline_runs(
            args.data_root / "results/bench", (timescale,)
        )
        rows = metric_rows(output_dir / "study_metrics.csv.gz")
        study_ids = sorted(set().union(*(set(rows[split]) for split in SPLITS)))
        for study_id in study_ids:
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
            tasks.append((timescale, study_id, configs, neighbors))

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for timescale, study_id, results in executor.map(score_study, tasks):
            for split, result in results.items():
                studies[timescale][split][study_id] = result

    output = {
        "version": 2,
        "definition": "0.5 * matched ground-truth step distance",
        "conditioning": {
            "exact": ["study", "taxon", "incoming_valid"],
            "velocity": ["log previous step length", "incoming interval"],
            "alignment": "target step rotated into incoming-heading frame",
            "time": ["local solar hour", "day of year"],
            "donor_exclusion": "different individual/burst or beyond full context span",
        },
        "neighbors": neighbors,
        "geometry": LOCAL_GEOMETRY,
        "timescales": {},
    }
    for timescale in TIMESCALES:
        output["timescales"][timescale] = {"splits": {}}
        for split in SPLITS:
            panel = {"schemes": {}, "studies": studies[timescale][split]}
            for scheme in SCHEMES:
                panel["schemes"][scheme] = {}
                for k in neighbors:
                    key = str(k)
                    all_records = [
                        result[scheme][key]
                        for result in studies[timescale][split].values()
                    ]
                    records = [
                        record
                        for record in all_records
                        if record["num_points"]
                    ]
                    values = np.asarray(
                        [record["normalized_energy"] for record in records]
                    )
                    seed = int.from_bytes(
                        hashlib.sha256(
                            f"{timescale}\0{split}\0{scheme}\0{k}".encode()
                        ).digest()[:8],
                        "little",
                    )
                    panel["schemes"][scheme][key] = {
                        "normalized_study_macro_energy": float(values.mean()),
                        "bootstrap_95_interval": bootstrap_interval(values, seed),
                        "num_studies": len(records),
                        "num_points": sum(
                            record["num_points"] for record in records
                        ),
                        "total_points": sum(
                            record["total_points"] for record in all_records
                        ),
                    }
            output["timescales"][timescale]["splits"][split] = panel
    write_json(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
