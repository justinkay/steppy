"""Render context ablations using current EMA weights and explicit MoveFormer data."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from movebench.geometry import local_xy_m_from_lonlat

from steppy.artifacts import sha256, write_json
from steppy.compiled_data import CompiledDataset
from steppy.data import EvaluationCases, collate
from steppy.evaluation import load_evaluation_model, load_validation_manifest, score_dataset
from steppy.metrics import grid_energy_scores
from steppy.training import model_batch

COUNTS = (1, 2, 4, 8, 16, 32, 64)
KEYS = ["timescale", "split", "study_id", "point_id_start"]
GROUPS = KEYS[:-1]
METHODS = (("steppy", "STEPPY", "#2171b5"), ("moveformer_full", "MoveFormer", "#d95f02"))
EXAMPLE = ("1h", "test_individual", "Isbell_5f9fad19_raw_merged", 29289)


def baseline_group(frame, horizon, split, count, samples, studies):
    """Require exactly the selected cases, with the pinned normalization."""
    selected = frame[
        (frame.timescale == horizon) & (frame.split == split)
        & (frame.requested_context_steps == count)
    ].set_index(KEYS[2:])
    if selected.index.has_duplicates:
        raise ValueError("duplicate MoveFormer cases")
    expected = pd.MultiIndex.from_tuples(
        [(s["study_id"], s["point_id_start"]) for s in samples], names=KEYS[2:]
    )
    if set(selected.index) != set(expected):
        raise ValueError("MoveFormer cohort differs from the validation manifest")
    selected = selected.reindex(expected).copy()
    denominators = np.array([
        studies[name]["baseline_nomove_mean_energy_m"] for name, _ in expected
    ])
    if not np.allclose(selected.denominator_m, denominators, rtol=1e-12, atol=0):
        raise ValueError("MoveFormer normalizers differ from the validation manifest")
    if not (
        np.isfinite(selected.energy_m).all() and (selected.energy_m >= 0).all()
        and selected.context_steps.between(1, count).all()
        and (selected.context_steps == np.floor(selected.context_steps)).all()
    ):
        raise ValueError("invalid MoveFormer energies or context lengths")
    selected["method"] = "moveformer_full"
    return selected.reset_index()[KEYS + [
        "requested_context_steps", "context_steps", "energy_m", "denominator_m", "method"
    ]]


def evaluate_context(model, compiled, manifest, config, device, baseline_root, output,
                     *, sample_limit, num_workers):
    frames = []
    sources = {}
    for horizon in config["evaluation"]["horizons"]:
        path = baseline_root / f"{horizon}_scores.parquet"
        sources[str(path.resolve())] = sha256(path)
        baseline = pd.read_parquet(path)
        for split in config["evaluation"]["splits"]:
            section = manifest["timescales"][horizon][split]
            samples = section["samples"][:sample_limit]
            dataset = EvaluationCases(compiled, horizon, split, COUNTS[0], samples=samples)
            for count in COUNTS:
                # Check the full saved cohort even when computing a small diagnostic.
                reference = baseline_group(
                    baseline, horizon, split, count, section["samples"], section["studies"]
                )
                dataset.context_length = count
                rows = list(score_dataset(model, dataset, config, device, num_workers=num_workers))
                if [(r["study_id"], r["point_id_start"]) for r in rows] != [
                    (s["study_id"], s["point_id_start"]) for s in samples
                ]:
                    raise ValueError("STEPPY evaluation coverage changed")
                current = pd.DataFrame(rows).rename(columns={"energy_score_m": "energy_m"})
                current["timescale"], current["split"] = horizon, split
                current["requested_context_steps"] = count
                current["context_steps"] = [
                    min(count, row - int(dataset.sources[name].individual_starts[row]) + 1)
                    for name, row, _ in dataset.cases
                ]
                current["denominator_m"] = [
                    section["studies"][name]["baseline_nomove_mean_energy_m"]
                    for name in current.study_id
                ]
                current["method"] = "steppy"
                frames.extend([current[reference.columns], reference.iloc[:len(samples)]])
            print(f"Scored {horizon} {split} at all seven context lengths", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    scores.to_parquet(output / "context_scores.parquet", index=False)
    return scores, sources


def summarize(scores):
    """Equal study means within each split/horizon, then equal group means."""
    normalized = scores.assign(normalized=scores.energy_m / scores.denominator_m)
    rows = []
    for (method, count), frame in normalized.groupby(["method", "requested_context_steps"]):
        cells = frame.groupby(GROUPS).normalized.mean().unstack(["timescale", "split"])
        values = cells.to_numpy()
        rng = np.random.default_rng(20260912)
        draws = rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=5000)
        mass = draws @ np.isfinite(values)
        valid = (mass > 0).all(axis=1)
        if not valid.any():
            raise ValueError("insufficient study coverage for bootstrap")
        means = ((draws[valid] @ np.nan_to_num(values)) / mass[valid]).mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        rows.append(dict(method=method, context_steps=int(count), cases=len(frame),
                         score=float(cells.mean().mean()), score_lower=float(low), score_upper=float(high)))
    return pd.DataFrame(rows)


def qualitative(model, compiled, device, cases_path, maps_path):
    cases = pd.read_parquet(cases_path).set_index(KEYS)
    row = cases.loc[EXAMPLE]
    sample = {key: int(row[key]) for key in ("point_id_end", "timestamp_ns", "timestamp_end_ns")}
    sample.update(study_id=EXAMPLE[2], point_id_start=EXAMPLE[3])
    dataset = EvaluationCases(compiled, EXAMPLE[0], EXAMPLE[1], 64,
                              study_id=EXAMPLE[2], samples=[sample])
    full = dataset[0]
    source = dataset.sources[EXAMPLE[2]]
    origin = int(full["query_rows"][-1])
    x, y = local_xy_m_from_lonlat(
        source.longitudes[origin], source.latitudes[origin],
        source.longitudes[full["context_rows"]], source.latitudes[full["context_rows"]],
    )
    history = np.column_stack([x, y])
    truth = full["target_xy_m"].numpy()
    if not (
        np.array_equal(source.point_ids[full["context_rows"]], row.history_point_ids[-64:])
        and np.allclose(history, np.column_stack([row.history_x_m, row.history_y_m])[-64:], atol=1e-5, rtol=0)
        and np.allclose(truth, [row.truth_x_m, row.truth_y_m], atol=1e-5, rtol=0)
        and np.isclose(full["pixel_size_m"], row.pixel_size_m, atol=1e-6, rtol=0)
    ):
        raise ValueError("MoveFormer example history or geometry differs from the compiled case")
    panels, probabilities = [], {}
    with np.load(maps_path) as baseline, torch.inference_mode():
        for count in (1, 16, 64):
            dataset.context_length = count
            batch = collate([dataset[0]])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(model_batch(batch, device))[:, 0]
            current = logits.double().softmax(-1).reshape(101, 101).cpu().numpy()
            for method, _, _ in METHODS:
                p = current if method == "steppy" else baseline[f"{EXAMPLE[1]}_{EXAMPLE[3]}_n{count}"].astype(np.float64)
                if p.shape != (101, 101) or not (
                    np.isfinite(p).all() and (p >= 0).all() and np.isclose(p.sum(), 1, atol=1e-6, rtol=0)
                ):
                    raise ValueError("invalid example probabilities")
                p = p / p.sum()
                # Match the maintained scorer's float32 log-scale round trip.
                pixels = batch["log_meters_per_pixel"].exp().reshape(-1)
                energy = grid_energy_scores(torch.from_numpy(p[None]), batch["target_xy_m"], pixels).item()
                probabilities[f"{method}_{count}"] = p
                panels.append(dict(method=method, context_steps=count, energy_m=energy))
    return probabilities, panels, history, truth, full["pixel_size_m"]


def render(summary, scores, probabilities, panels, history, truth, pixel_size, output, diagnostic):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(14, 5.8))
    curve = fig.add_axes([.065, .47, .34, .39])
    for method, label, color in METHODS:
        values = summary[summary.method == method].sort_values("context_steps")
        curve.plot(values.context_steps, values.score, "o-", color=color, label=label, lw=2, ms=4)
        curve.fill_between(values.context_steps, values.score_lower, values.score_upper, color=color, alpha=.12)
    curve.set_xscale("log", base=2)
    curve.set_xticks(COUNTS, [str(n) for n in COUNTS])
    curve.set(xlabel="(a) Maximum observations in context", ylabel="Normalized energy score", title="Energy score with increasing context ↓")
    curve.spines[["top", "right"]].set_visible(False)
    curve.grid(axis="y", alpha=.2)
    curve.legend(frameon=False)
    for index, count in enumerate((8, 32, 64)):
        ax = fig.add_axes([.065 + index * .12, .20, .10, .13])
        bins = np.linspace(.5, count + .5, 9)
        for method, label, color in METHODS:
            group = scores[(scores.method == method) & (scores.requested_context_steps == count)]
            ax.hist(group.context_steps, bins=bins, color=color, alpha=.35,
                    edgecolor=color, hatch="//" if method == "moveformer_full" else None)
        ax.set(xticks=[1, count // 2, count], yticks=[], title=f"max={count}")
        ax.tick_params(axis="x", labelsize=9)
    fig.text(.235, .10, "(b) Actual observations in context", ha="center")
    grid = fig.add_gridspec(2, 3, left=.48, right=.93, bottom=.20, top=.88, wspace=.06, hspace=.06)
    maximum = max(p.max() for p in probabilities.values())
    norm = LogNorm(vmin=max(1e-7, maximum * 1e-4), vmax=maximum)
    energy = {(p["method"], p["context_steps"]): p["energy_m"] for p in panels}
    extent = np.array([-50.5, 50.5, -50.5, 50.5]) * pixel_size / 1000
    for column, count in enumerate((1, 16, 64)):
        for index, (method, label, _) in enumerate(METHODS):
            ax = fig.add_subplot(grid[index, column])
            im = ax.imshow(probabilities[f"{method}_{count}"], origin="upper", extent=extent,
                           cmap="Blues", norm=norm, interpolation="nearest")
            track = history[-count:] / 1000
            ax.plot(*track.T, ".-", color="#8856a7", lw=.8, ms=3)
            ax.scatter(0, 0, s=30, c="black", edgecolors="white", zorder=3)
            ax.scatter(*(truth / 1000), s=65, marker="X", c="#e31a1c", edgecolors="white", zorder=4)
            ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), xticks=[], yticks=[])
            ax.text(.04, .95, f"ES {energy[method, count]:,.0f} m", transform=ax.transAxes, va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=2))
            if column == 0:
                ax.set_ylabel(label, fontsize=12)
            if index == 0:
                ax.set_title(f"{count} {'observation' if count == 1 else 'observations'}", fontsize=11)
    fig.text(.705, .96, r"Olive baboon ($\mathit{Papio\ anubis}$) · 1h", ha="center", fontsize=13)
    bar = fig.colorbar(im, cax=fig.add_axes([.945, .30, .012, .49]))
    bar.set_label("Predicted movement probability")
    fig.legend(handles=[
        Line2D([], [], color="#8856a7", marker=".", label="Past locations"),
        Line2D([], [], color="black", marker="o", linestyle="none", label="Start"),
        Line2D([], [], color="#e31a1c", marker="X", linestyle="none", label="Observed end"),
    ], loc="center", bbox_to_anchor=(.71, .10), ncol=3, frameon=False, fontsize=10)
    fig.text(.46, .10, "(c)")
    if diagnostic:
        fig.suptitle("DIAGNOSTIC — sampled CPU or partial-cohort results", fontsize=12, color="#b2182b", y=1.02)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"fig4.{extension}", dpi=180, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--moveformer-scores", type=Path, required=True, help="Directory containing HORIZON_scores.parquet")
    parser.add_argument("--example-cases", type=Path, required=True, help="Parquet with case endpoints, geometry and history")
    parser.add_argument("--moveformer-maps", type=Path, required=True, help="NPZ with the selected example's probability maps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--sample-limit", type=int, help="Cases per group for diagnostics")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.sample_limit is not None and args.sample_limit <= 0:
        parser.error("--sample-limit must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.device == "cpu" and args.sample_limit is None:
        parser.error("CPU diagnostics require --sample-limit")
    device = torch.device(args.device)
    checkpoint_sha = sha256(args.checkpoint)
    model, taxonomy, metadata = load_evaluation_model(args.checkpoint, device)
    if sha256(args.checkpoint) != checkpoint_sha:
        raise ValueError("checkpoint changed while loading")
    config = metadata["config"]
    config["training"]["pin_memory"] = device.type == "cuda"
    if config["evaluation"]["horizons"] != ["1h", "12h", "1d", "7d"]:
        parser.error("Figure 4 requires the four-horizon benchmark")
    manifest = load_validation_manifest(config["data"]["validation_manifest"])
    compiled = CompiledDataset(config["data"]["evaluation_dataset"], taxonomy)
    args.output.mkdir(parents=True, exist_ok=True)
    probabilities, panels, history, truth, pixels = qualitative(
        model, compiled, device, args.example_cases, args.moveformer_maps
    )
    scores, inputs = evaluate_context(
        model, compiled, manifest, config, device, args.moveformer_scores, args.output,
        sample_limit=args.sample_limit, num_workers=args.num_workers,
    )
    summary = summarize(scores)
    summary.to_csv(args.output / "context_summary.csv", index=False)
    np.savez_compressed(args.output / "example_maps.npz", **probabilities)
    diagnostic = args.device == "cpu" or args.sample_limit is not None
    render(summary, scores, probabilities, panels, history, truth, pixels, args.output, diagnostic)
    for path in (args.example_cases, args.moveformer_maps):
        inputs[str(path.resolve())] = sha256(path)
    write_json(args.output / "fig4.json", dict(
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
        step=metadata["step"], model_weights="ema", identities=metadata["identities"],
        source_sha256={str(path): sha256(path) for path in [
            Path(__file__), *sorted(Path(__file__).resolve().parents[2].joinpath("steppy").glob("*.py"))
        ]},
        inputs_sha256=inputs, complete=not diagnostic, sample_limit_per_group=args.sample_limit,
        precision="cuda-bfloat16-autocast" if args.device == "cuda" else "cpu-float32",
        context_rule="latest min(requested observations, available observations)",
        bootstrap="5000 paired whole-study resamples, seed 20260912, 95% percentile intervals",
        example=list(EXAMPLE), panels=panels,
    ))
    print(args.output / "fig4.pdf", flush=True)


if __name__ == "__main__":
    main()
