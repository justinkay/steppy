from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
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
    StepRecord,
    _incoming_movement_metadata,
    predecessors_for_records,
    time_features,
)
from step_lvm.training import write_json
from visualizations.contextual_energy_oracle import canonical_steps
from visualizations.marginal_energy_lower_bounds import TIMESCALES, metric_rows


SEQUENCE_LENGTHS = {"1h": 128, "12h": 64, "1d": 16, "7d": 8}
SCHEMES = ("history", "individual_history")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate full-history matched energy references."
    )
    parser.add_argument("summaries", nargs=4, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument(
        "--separation-multipliers", nargs="+", type=int, default=[1, 2, 4]
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/archive/vision/beery/movebench")
    )
    return parser.parse_args()


def history_bands(sequence_length):
    maximum = sequence_length - 1
    ends = []
    end = 1
    while end < maximum:
        ends.append(end)
        end *= 2
    ends.append(maximum)
    return list(zip((0, *ends[:-1]), ends))


def history_signatures(current, causal, previous, targets, sequence_length):
    bands = history_bands(sequence_length)
    signatures = np.zeros((len(targets), current.shape[1] + 17 * len(bands)))
    signatures[:, : current.shape[1]] = current[targets]
    for output_index, target in enumerate(targets):
        history = []
        prior = previous[target]
        while prior >= 0 and len(history) < sequence_length - 1:
            history.append(prior)
            prior = previous[prior]
        offset = current.shape[1]
        for start, stop in bands:
            rows = history[start:stop]
            if rows:
                values = causal[rows]
                signatures[output_index, offset : offset + 13] = values.mean(axis=0)
                signatures[output_index, offset + 13 : offset + 16] = values[
                    :, 9:12
                ].std(axis=0)
                signatures[output_index, offset + 16] = len(rows) / (stop - start)
            offset += 17
    return signatures


def compress_context(features, components=24):
    scale = features.std(axis=0)
    keep = scale > 1e-8
    features = (features[:, keep] - features[:, keep].mean(axis=0)) / scale[keep]
    if min(features.shape) <= components:
        return features
    return PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=0,
    ).fit_transform(features)


def matched_energy(
    outcomes,
    features,
    individuals,
    timestamps_ns,
    separation_ns,
    neighbors,
    same_individual,
):
    count = len(outcomes)
    values = {k: np.full(count, np.nan) for k in neighbors}
    context_distances = {k: np.full(count, np.nan) for k in neighbors}
    if count < 2:
        return values, context_distances
    tree = cKDTree(features)
    maximum = max(neighbors)
    search_count = min(count, max(256, 8 * maximum))
    tree_distances, candidates = tree.query(features, k=search_count)
    if search_count == 1:
        tree_distances = tree_distances[:, None]
        candidates = candidates[:, None]

    for index in range(count):
        choices = candidates[index]
        distances = tree_distances[index]
        time_separated = (
            np.abs(timestamps_ns[choices] - timestamps_ns[index]) > separation_ns
        )
        if same_individual:
            eligible = (
                (choices != index)
                & (individuals[choices] == individuals[index])
                & time_separated
            )
        else:
            eligible = (choices != index) & (
                (individuals[choices] != individuals[index]) | time_separated
            )
        choices = choices[eligible]
        distances = distances[eligible]
        if len(choices) < maximum and search_count < count:
            distances, choices = tree.query(features[index], k=count)
            time_separated = (
                np.abs(timestamps_ns[choices] - timestamps_ns[index])
                > separation_ns
            )
            if same_individual:
                eligible = (
                    (choices != index)
                    & (individuals[choices] == individuals[index])
                    & time_separated
                )
            else:
                eligible = (choices != index) & (
                    (individuals[choices] != individuals[index]) | time_separated
                )
            choices = choices[eligible]
            distances = distances[eligible]
        outcome_distances = np.linalg.norm(
            outcomes[choices] - outcomes[index], axis=1
        )
        for k in neighbors:
            if len(choices) >= k:
                values[k][index] = outcome_distances[:k].mean() / 2.0
                context_distances[k][index] = distances[:k].mean()
    return values, context_distances


def summarize_matches(values, context_distances, no_move, neighbors):
    output = {}
    for k in neighbors:
        included = np.isfinite(values[k])
        output[str(k)] = {
            "normalized_energy": (
                float(values[k][included].mean() / no_move[included].mean())
                if included.any()
                else None
            ),
            "energy_m": float(values[k][included].mean()) if included.any() else None,
            "no_move_energy_m": (
                float(no_move[included].mean()) if included.any() else None
            ),
            "mean_context_distance": (
                float(context_distances[k][included].mean())
                if included.any()
                else None
            ),
            "num_points": int(included.sum()),
            "total_points": len(no_move),
        }
    return output


def predecessor_indices(steps, step_time_ns):
    records = [
        StepRecord(
            chip_idx=0,
            row_idx=index,
            point_id_start=int(row.point_id_start),
            point_id_end=int(row.point_id_end),
            timestamp_ns=int(pd.Timestamp(row.timestamp).value),
            timestamp_end_ns=int(pd.Timestamp(row.timestamp_end).value),
            burst_id=int(row.burst_id),
        )
        for index, row in enumerate(steps.itertuples(index=False))
    ]
    previous = np.full(len(records), -1, dtype=np.int64)
    for indices in steps.groupby(INDIVIDUAL_COL, sort=False).indices.values():
        group = [records[index] for index in indices]
        for record, prior in predecessors_for_records(
            group, step_time_ns=step_time_ns
        ).items():
            if prior is not None:
                previous[record.row_idx] = prior.row_idx
    return previous


def score_split(
    timescale,
    study_id,
    split,
    config,
    trajectories,
    plan,
    support,
    neighbors,
    separation_multipliers,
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
    ).reset_index(drop=True)
    metadata = _incoming_movement_metadata(
        prepared,
        steps,
        step_time_s=step_time_s,
        max_step_length_m=support.max_step_length_m,
    )
    taxon_by_point = (
        trajectories.drop_duplicates(POINT_ID_COL)
        .set_index(POINT_ID_COL)[TAXON_COL]
        .astype(str)
        .str.strip()
    )
    steps["taxon_name"] = steps["point_id_start"].map(taxon_by_point)
    steps["_row_index"] = np.arange(len(steps))
    split_steps = steps[steps[SET_COL] == split].set_index(
        "point_id_start", verify_integrity=True
    )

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
    selected = split_steps.loc[common_ids]
    targets = selected["_row_index"].to_numpy(dtype=np.int64)

    valid_all = metadata["incoming_valid"].numpy()
    bearings_all = metadata["start_bearing"].numpy().astype(np.float64)
    previous_length = metadata["previous_step_length_m"].numpy().astype(np.float64)
    interval = metadata["incoming_interval_feature"].numpy().astype(np.float64)
    turns = metadata["turn_angle_rad"].numpy().astype(np.float64)
    times = time_features(steps["timestamp"], steps["start_lon"]).numpy()
    movement = np.column_stack(
        (
            np.where(valid_all, np.sin(bearings_all), 0.0),
            np.where(valid_all, np.cos(bearings_all), 0.0),
            np.where(valid_all, np.log1p(previous_length), 0.0),
            valid_all,
            interval,
        )
    )
    next_location = np.column_stack(
        (
            np.log1p(steps["step_length_m"].to_numpy(dtype=np.float64)),
            np.where(valid_all, np.sin(turns), 0.0),
            np.where(valid_all, np.cos(turns), 0.0),
        )
    )
    duration = np.log(
        (
            steps["timestamp_end"].to_numpy(dtype="datetime64[ns]")
            - steps["timestamp"].to_numpy(dtype="datetime64[ns]")
        ).astype(np.float64)
        / (step_time_s * 1e9)
    )[:, None]
    previous = predecessor_indices(steps, step_time_s * 1_000_000_000)
    signatures = history_signatures(
        np.column_stack((times, movement)),
        np.column_stack((times, movement, next_location, duration)),
        previous,
        targets,
        SEQUENCE_LENGTHS[timescale],
    )
    features = compress_context(signatures)

    x_m, y_m = local_xy_m_from_lonlat(
        selected["start_lon"].to_numpy(),
        selected["start_lat"].to_numpy(),
        selected["end_lon"].to_numpy(),
        selected["end_lat"].to_numpy(),
    )
    xy = np.column_stack((x_m, y_m))
    valid = valid_all[targets]
    outcomes = canonical_steps(xy, bearings_all[targets], valid)
    individuals = selected[INDIVIDUAL_COL].astype(str).to_numpy()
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

    output = {scheme: {} for scheme in SCHEMES}
    for multiplier in separation_multipliers:
        values = {
            scheme: {k: np.full(len(selected), np.nan) for k in neighbors}
            for scheme in SCHEMES
        }
        context_distances = {
            scheme: {k: np.full(len(selected), np.nan) for k in neighbors}
            for scheme in SCHEMES
        }
        for taxon in np.unique(taxa):
            for incoming_valid in (False, True):
                indices = np.flatnonzero((taxa == taxon) & (valid == incoming_valid))
                if not len(indices):
                    continue
                matched, matched_context = matched_energy(
                    outcomes[indices],
                    features[indices],
                    individuals[indices],
                    timestamps_ns[indices],
                    multiplier * context_span_ns,
                    neighbors,
                    same_individual=False,
                )
                for k in neighbors:
                    values["history"][k][indices] = matched[k]
                    context_distances["history"][k][indices] = matched_context[k]
                for individual in np.unique(individuals[indices]):
                    individual_indices = indices[individuals[indices] == individual]
                    matched, matched_context = matched_energy(
                        outcomes[individual_indices],
                        features[individual_indices],
                        individuals[individual_indices],
                        timestamps_ns[individual_indices],
                        multiplier * context_span_ns,
                        neighbors,
                        same_individual=True,
                    )
                    for k in neighbors:
                        values["individual_history"][k][individual_indices] = matched[k]
                        context_distances["individual_history"][k][
                            individual_indices
                        ] = matched_context[k]
        for scheme in SCHEMES:
            output[scheme][str(multiplier)] = summarize_matches(
                values[scheme], context_distances[scheme], no_move, neighbors
            )
    return output


def score_study(task):
    (
        timescale,
        study_id,
        split_configs,
        neighbors,
        separation_multipliers,
    ) = task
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
            separation_multipliers,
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
    multipliers = sorted(set(args.separation_multipliers))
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
            tasks.append(
                (timescale, study_id, configs, neighbors, multipliers)
            )

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, (timescale, study_id, results) in enumerate(
            executor.map(score_study, tasks), start=1
        ):
            for split, result in results.items():
                studies[timescale][split][study_id] = result
            print(f"{completed}/{len(tasks)} {timescale} {study_id}", flush=True)

    output = {
        "version": 2,
        "definition": "0.5 * distance to a nearest full-history-matched outcome",
        "interpretation": (
            "nonparametric reference, not a mathematical lower bound; remaining "
            "context mismatch is upward bias and residual dependence is downward bias"
        ),
        "history": (
            "current observed token plus dyadic summaries of every causal pre-target "
            "movement token; standardized and compressed by outcome-free PCA"
        ),
        "schemes": {
            "history": "different individual or separated same-individual donor",
            "individual_history": (
                "same-individual donor, a privileged identity-conditioned reference"
            ),
        },
        "separation": (
            "same-individual target times differ by more than multiplier times the "
            "full model context span"
        ),
        "neighbors": neighbors,
        "separation_multipliers": multipliers,
        "geometry": LOCAL_GEOMETRY,
        "timescales": {},
    }
    for timescale in TIMESCALES:
        output["timescales"][timescale] = {"splits": {}}
        for split in SPLITS:
            panel = {"schemes": {}, "studies": studies[timescale][split]}
            for scheme in SCHEMES:
                panel["schemes"][scheme] = {}
                for multiplier in multipliers:
                    multiplier_key = str(multiplier)
                    panel["schemes"][scheme][multiplier_key] = {}
                    for key in (str(k) for k in neighbors):
                        all_records = [
                            result[scheme][multiplier_key][key]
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
                                (
                                    f"{timescale}\0{split}\0{scheme}\0"
                                    f"{multiplier}\0{key}"
                                ).encode()
                            ).digest()[:8],
                            "little",
                        )
                        panel["schemes"][scheme][multiplier_key][key] = {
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
    print(args.output)


if __name__ == "__main__":
    main()
