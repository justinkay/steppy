import argparse
import math
import os
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from movebench import Study, paths
from movebench.bench import config as bench_config
from movebench.geometry import geodesic_distance_m
from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.study import resolve_study_selection
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    SET_COL,
    TIME_COL,
    arrival_bearing_rad,
    bearing_rad,
    fit_interval_step_support,
    load_trajectories_csv,
    prepare_interval_step_starts,
)

from step_lvm.data import StepRecord, predecessors_for_records
from step_lvm.defaults import MOVEBENCH_DATA_ROOT


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare recent conditional and individual-marginal movement "
            "distributions."
        )
    )
    parser.add_argument("--studies", nargs="+", default=["all"])
    parser.add_argument(
        "--horizons", nargs="+", default=["1h", "12h", "1d", "7d"]
    )
    parser.add_argument("--windows", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--target-split", default="test_temporal")
    parser.add_argument("--length-bins", type=int, default=5)
    parser.add_argument("--angle-bins", type=int, default=8)
    parser.add_argument("--prior-strength", type=float, default=16.0)
    parser.add_argument("--min-train-steps", type=int, default=64)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--data-root", type=Path, default=Path(MOVEBENCH_DATA_ROOT)
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("visualizations/output"),
    )
    return parser.parse_args()


def horizon_aligned_steps(study_id, horizon, train_split, target_split):
    study = Study(study_id)
    df = load_trajectories_csv(study.trajectories_path)
    timescale = bench_config.resolve_timescale(horizon, study_id=study_id)
    config = load_layers_config(paths.repo_root() / timescale["layers_config"])
    step = REGISTRY.resolve(config).step_spec
    train = df[df[SET_COL] == train_split]
    support = fit_interval_step_support(
        train,
        step_time_s=step.step_time_s,
        gap_q=step.gap_q,
        step_q=step.step_q,
        max_step_q=step.max_step_q,
        step_multiplier=step.step_multiplier,
    )
    source = df[df[SET_COL].isin([train_split, target_split])].copy()
    prepared = prepare_interval_step_starts(
        source,
        step_time_s=step.step_time_s,
        gap_q=step.gap_q,
        gap_cutoffs=support.gap_cutoffs,
        max_step_length_m=support.max_step_length_m,
    )

    incoming_bearing = np.full(len(prepared), np.nan)
    step_ns = int(step.step_time_s) * 1_000_000_000
    tolerance_ns = step_ns // 2
    for _, group in prepared.groupby([INDIVIDUAL_COL, "burst_id"], sort=False):
        positions = group.sort_values(TIME_COL).index.to_numpy(dtype=np.int64)
        times = (
            prepared.loc[positions, TIME_COL]
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64)
        )
        relative = np.arange(len(positions))
        target_times = times - step_ns
        right = np.searchsorted(times, target_times, side="left")
        left = right - 1
        right_valid = (right >= 0) & (right < relative)
        left_valid = (left >= 0) & (left < relative)
        choose_right = right_valid & ~left_valid
        both = right_valid & left_valid
        choose_right[both] = (
            np.abs(times[right[both]] - target_times[both])
            <= np.abs(times[left[both]] - target_times[both])
        )
        previous = np.full(len(positions), -1)
        previous[choose_right] = right[choose_right]
        choose_left = left_valid & (previous < 0)
        previous[choose_left] = left[choose_left]

        selected = np.flatnonzero(previous >= 0)
        if not len(selected):
            continue
        current_rows = positions[selected]
        previous_rows = positions[previous[selected]]
        elapsed = times[selected] - times[previous[selected]]
        distance = geodesic_distance_m(
            prepared.loc[previous_rows, LAT_COL],
            prepared.loc[previous_rows, LON_COL],
            prepared.loc[current_rows, LAT_COL],
            prepared.loc[current_rows, LON_COL],
        )
        previous_bearing = arrival_bearing_rad(
            prepared.loc[previous_rows, LAT_COL],
            prepared.loc[previous_rows, LON_COL],
            prepared.loc[current_rows, LAT_COL],
            prepared.loc[current_rows, LON_COL],
        )
        valid = (
            (np.abs(elapsed - step_ns) <= tolerance_ns)
            & np.isfinite(distance)
            & (distance > 0)
            & (distance <= support.max_step_length_m)
        )
        current_rows = current_rows[valid]
        previous_rows = previous_rows[valid]
        incoming_bearing[current_rows] = previous_bearing[valid]

    starts = prepared[
        prepared["valid_step_start"] & prepared["step_end_index"].notna()
    ].copy()
    start_rows = starts.index.to_numpy(dtype=np.int64)
    end_rows = starts["step_end_index"].astype(int).to_numpy()
    ends = prepared.loc[end_rows]
    outgoing_bearing = bearing_rad(
        starts[LAT_COL],
        starts[LON_COL],
        ends[LAT_COL],
        ends[LON_COL],
    )
    turn = (outgoing_bearing - incoming_bearing[start_rows] + np.pi) % (
        2 * np.pi
    ) - np.pi
    return (
        pd.DataFrame(
            {
                "point_id_start": starts[POINT_ID_COL].to_numpy(dtype=np.int64),
                "point_id_end": ends[POINT_ID_COL].to_numpy(dtype=np.int64),
                "timestamp": starts[TIME_COL].to_numpy(),
                "timestamp_end": ends[TIME_COL].to_numpy(),
                "step_length_m": starts["step_length_m"].to_numpy(float),
                "turn_angle_rad": turn,
                "burst_id": starts["burst_id"].to_numpy(dtype=np.int64),
                "start_split": starts[SET_COL].astype(str).to_numpy(),
                "end_split": ends[SET_COL].astype(str).to_numpy(),
                "individual": starts[INDIVIDUAL_COL].astype(str).to_numpy(),
            }
        ),
        step_ns,
    )


def bin_movements(steps, train_mask, length_bins, angle_bins):
    log_length = np.log1p(steps["step_length_m"].to_numpy())
    train_length = log_length[train_mask]
    edges = np.quantile(
        train_length, np.linspace(0, 1, length_bins + 1)[1:-1]
    )
    length_bin = np.searchsorted(edges, log_length, side="right")
    turn = steps["turn_angle_rad"].to_numpy()
    angle_bin = np.full(len(turn), -1, dtype=int)
    valid = np.isfinite(turn)
    angle_bin[valid] = np.floor(
        ((turn[valid] + np.pi) % (2 * np.pi))
        * angle_bins
        / (2 * np.pi)
    ).astype(int)
    return length_bin, angle_bin, length_bin * angle_bins + angle_bin


def marginal_probability(values, bins):
    counts = np.bincount(values, minlength=bins)
    return (counts + 0.5) / (len(values) + 0.5 * bins)


def conditional_gain(counts, marginal, target, prior_strength):
    conditional = (counts + prior_strength * marginal) / (
        counts.sum() + prior_strength
    )
    midpoint = 0.5 * (conditional + marginal)
    js = 0.5 * np.sum(
        conditional * np.log(conditional / midpoint)
        + marginal * np.log(marginal / midpoint)
    )
    return math.log(conditional[target] / marginal[target]), js


def individual_scores(
    steps,
    study_id,
    horizon,
    step_ns,
    args,
):
    steps = steps.sort_values(["timestamp", "point_id_start"]).reset_index(
        drop=True
    )
    valid_turn = np.isfinite(steps["turn_angle_rad"])
    train_mask = (
        (steps["start_split"] == args.train_split)
        & (steps["end_split"] == args.train_split)
        & valid_turn
    ).to_numpy()
    if train_mask.sum() < args.min_train_steps:
        return [], None

    length_bin, angle_bin, joint_bin = bin_movements(
        steps,
        train_mask,
        args.length_bins,
        args.angle_bins,
    )
    bins_by_metric = {
        "step length": (length_bin, args.length_bins),
        "turn angle": (angle_bin, args.angle_bins),
        "joint": (joint_bin, args.length_bins * args.angle_bins),
    }
    marginal = {
        metric: marginal_probability(values[train_mask], bins)
        for metric, (values, bins) in bins_by_metric.items()
    }

    records = [
        StepRecord(
            chip_idx=0,
            row_idx=i,
            point_id_start=int(row.point_id_start),
            point_id_end=int(row.point_id_end),
            timestamp_ns=int(pd.Timestamp(row.timestamp).value),
            timestamp_end_ns=int(pd.Timestamp(row.timestamp_end).value),
            burst_id=int(row.burst_id),
        )
        for i, row in enumerate(steps.itertuples(index=False))
    ]
    previous = predecessors_for_records(records, step_time_ns=step_ns)
    previous_idx = {
        record.row_idx: None if prior is None else prior.row_idx
        for record, prior in previous.items()
    }

    windows = sorted(set(args.windows))
    max_window = max(windows)
    totals = {
        (metric, window): [0.0, 0.0, 0]
        for metric in bins_by_metric
        for window in windows
    }
    last_target = None
    targets = np.flatnonzero(
        ((steps["start_split"] == args.target_split).to_numpy()) & valid_turn
    )
    for target in targets:
        history = []
        prior = previous_idx[target]
        while prior is not None and len(history) < max_window:
            if valid_turn[prior]:
                history.append(prior)
            prior = previous_idx[prior]
        if len(history) < max_window:
            continue
        last_target = target
        counts = {
            metric: np.zeros(bins, dtype=np.int64)
            for metric, (_, bins) in bins_by_metric.items()
        }
        for position, history_idx in enumerate(history, start=1):
            for metric, (values, _) in bins_by_metric.items():
                counts[metric][values[history_idx]] += 1
            if position not in windows:
                continue
            for metric, (values, _) in bins_by_metric.items():
                gain, js = conditional_gain(
                    counts[metric],
                    marginal[metric],
                    values[target],
                    args.prior_strength,
                )
                total = totals[metric, position]
                total[0] += gain
                total[1] += js
                total[2] += 1

    rows = []
    for (metric, window), (gain, js, count) in totals.items():
        if count:
            rows.append(
                {
                    "study_id": study_id,
                    "individual": steps["individual"].iat[0],
                    "horizon": horizon,
                    "window": window,
                    "metric": metric,
                    "mean_log_score_gain": gain / count,
                    "mean_js_divergence": js / count,
                    "n_targets": count,
                }
            )

    example = None
    if last_target is not None:
        chain = [last_target]
        prior = previous_idx[last_target]
        while prior is not None:
            if valid_turn[prior]:
                chain.append(prior)
            prior = previous_idx[prior]
        chain.reverse()
        example = {
            "study_id": study_id,
            "individual": steps["individual"].iat[0],
            "n_targets": totals["joint", max_window][2],
            "time": steps.loc[chain, "timestamp"].to_numpy(),
            "length_bin": length_bin[chain],
            "angle_bin": angle_bin[chain],
        }
    return rows, example


def summarize(individual, args):
    rng = np.random.default_rng(args.seed)
    rows = []
    for keys, group in individual.groupby(
        ["horizon", "window", "metric"], sort=False
    ):
        values = group["mean_log_score_gain"].to_numpy()
        boot = rng.choice(
            values,
            size=(args.bootstrap_samples, len(values)),
            replace=True,
        ).mean(axis=1)
        rows.append(
            {
                "horizon": keys[0],
                "window": keys[1],
                "metric": keys[2],
                "mean_log_score_gain": values.mean(),
                "ci_low": np.quantile(boot, 0.025),
                "ci_high": np.quantile(boot, 0.975),
                "fraction_individuals_positive": (values > 0).mean(),
                "mean_js_divergence": group["mean_js_divergence"].mean(),
                "n_individuals": len(group),
                "n_targets": group["n_targets"].sum(),
            }
        )
    return pd.DataFrame(rows)


def plot_summary(summary, horizons, windows, output_dir):
    sns.set_theme(style="white", context="talk")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    metrics = ["step length", "turn angle", "joint"]
    for ax, metric in zip(axes.flat[:3], metrics):
        data = summary[summary["metric"] == metric]
        values = data.pivot(
            index="horizon", columns="window", values="mean_log_score_gain"
        ).reindex(index=horizons, columns=windows)
        low = data.pivot(index="horizon", columns="window", values="ci_low").reindex(
            index=horizons, columns=windows
        )
        high = data.pivot(
            index="horizon", columns="window", values="ci_high"
        ).reindex(index=horizons, columns=windows)
        labels = values.copy().astype(object)
        for row in range(len(horizons)):
            for col in range(len(windows)):
                value = values.iat[row, col]
                if pd.isna(value):
                    labels.iat[row, col] = ""
                    continue
                significant = low.iat[row, col] > 0 or high.iat[row, col] < 0
                labels.iat[row, col] = f"{value:+.3f}{'*' if significant else ''}"
        limit = max(0.01, np.nanmax(np.abs(values.to_numpy())))
        sns.heatmap(
            values,
            annot=labels,
            fmt="",
            center=0,
            vmin=-limit,
            vmax=limit,
            cmap="vlag",
            ax=ax,
            cbar_kws={"label": "conditional − marginal log score"},
        )
        ax.set_title(metric)
        ax.set_xlabel("recent completed movements")
        ax.set_ylabel("nominal horizon")

    joint = summary[summary["metric"] == "joint"]
    drift = joint.pivot(
        index="horizon", columns="window", values="mean_js_divergence"
    ).reindex(index=horizons, columns=windows)
    sns.heatmap(
        drift,
        annot=True,
        fmt=".3f",
        vmin=0,
        cmap="mako",
        ax=axes.flat[3],
        cbar_kws={"label": "Jensen–Shannon divergence"},
    )
    axes.flat[3].set_title("joint distribution drift")
    axes.flat[3].set_xlabel("recent completed movements")
    axes.flat[3].set_ylabel("nominal horizon")
    fig.suptitle(
        "Do recent within-individual movement distributions beat the marginal?\n"
        "Positive log-score gain favors conditioning; "
        "* = individual-bootstrap 95% CI excludes zero",
        fontsize=20,
    )
    fig.savefig(output_dir / "conditional_vs_marginal.png", dpi=200)
    fig.savefig(output_dir / "conditional_vs_marginal.pdf")
    plt.close(fig)


def rolling_probabilities(values, bins, window):
    one_hot = np.eye(bins)[values]
    cumulative = np.vstack([np.zeros((1, bins)), np.cumsum(one_hot, axis=0)])
    return (cumulative[window:] - cumulative[:-window]).T / window


def plot_examples(examples, horizons, args):
    fig, axes = plt.subplots(
        2,
        len(horizons),
        figsize=(5 * len(horizons), 8),
        constrained_layout=True,
    )
    images = []
    window = max(args.windows)
    for column, horizon in enumerate(horizons):
        example = examples.get(horizon)
        if example is None or len(example["time"]) < window:
            axes[0, column].set_axis_off()
            axes[1, column].set_axis_off()
            continue
        times = pd.to_datetime(example["time"])[window - 1 :]
        extent = [
            mdates.date2num(times[0]),
            mdates.date2num(times[-1]),
            -0.5,
            args.length_bins - 0.5,
        ]
        image = axes[0, column].imshow(
            rolling_probabilities(
                example["length_bin"], args.length_bins, window
            ),
            origin="lower",
            aspect="auto",
            extent=extent,
            vmin=0,
            vmax=1,
            cmap="mako",
        )
        images.append(image)
        axes[0, column].set_yticks(range(args.length_bins))
        axes[0, column].set_yticklabels(
            [f"Q{i + 1}" for i in range(args.length_bins)]
        )
        axes[0, column].set_ylabel("step-length bin")
        axes[0, column].set_title(
            f"{horizon}: {example['study_id']}\n{example['individual'][:36]}"
        )

        extent[2:] = [-180, 180]
        axes[1, column].imshow(
            rolling_probabilities(
                example["angle_bin"], args.angle_bins, window
            ),
            origin="lower",
            aspect="auto",
            extent=extent,
            vmin=0,
            vmax=1,
            cmap="mako",
        )
        axes[1, column].set_yticks([-180, -90, 0, 90, 180])
        axes[1, column].set_ylabel("turn angle (degrees)")
        axes[1, column].set_xlabel("forecast start time")
        for row in range(2):
            axes[row, column].xaxis_date()
            axes[row, column].xaxis.set_major_formatter(
                mdates.ConciseDateFormatter(axes[row, column].xaxis.get_major_locator())
            )

    if images:
        fig.colorbar(
            images[0],
            ax=axes,
            label=f"probability in trailing {window}-movement window",
            shrink=0.8,
        )
    fig.suptitle(
        "Rolling movement distributions for the most-observed eligible "
        "individual at each horizon",
        fontsize=20,
    )
    fig.savefig(args.output_dir / "rolling_distributions.png", dpi=200)
    fig.savefig(args.output_dir / "rolling_distributions.pdf")
    plt.close(fig)


def main():
    args = parse_args()
    os.environ["MOVEBENCH_DATA_ROOT"] = str(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    studies = resolve_study_selection(args.studies)
    rows = []
    examples = {}
    skipped = []
    for horizon in args.horizons:
        for number, study_id in enumerate(studies, start=1):
            print(f"[{horizon} {number}/{len(studies)}] {study_id}", flush=True)
            try:
                steps, step_ns = horizon_aligned_steps(
                    study_id,
                    horizon,
                    args.train_split,
                    args.target_split,
                )
            except ValueError as exc:
                skipped.append((study_id, horizon, str(exc)))
                continue
            for _, individual_steps in steps.groupby("individual", sort=False):
                individual_rows, example = individual_scores(
                    individual_steps,
                    study_id,
                    horizon,
                    step_ns,
                    args,
                )
                rows.extend(individual_rows)
                if example is not None and (
                    horizon not in examples
                    or example["n_targets"] > examples[horizon]["n_targets"]
                ):
                    examples[horizon] = example

    individual = pd.DataFrame(rows)
    if individual.empty:
        raise ValueError("No eligible individual/horizon combinations")
    summary = summarize(individual, args)
    individual.to_csv(args.output_dir / "individual_scores.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    pd.DataFrame(
        skipped, columns=["study_id", "horizon", "reason"]
    ).to_csv(args.output_dir / "skipped.csv", index=False)
    plot_summary(summary, args.horizons, sorted(set(args.windows)), args.output_dir)
    plot_examples(examples, args.horizons, args)
    print(
        f"wrote {len(individual)} individual/window/metric rows to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
