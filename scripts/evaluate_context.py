"""Prepare Figure 4 inputs using current EMA weights and explicit MoveFormer data."""

import argparse
from pathlib import Path

import json
import shutil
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
from visualizations._common import INPUTS, inputs as validate_inputs

COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
BASELINE_COUNTS = COUNTS[:7]
KEYS = ["timescale", "split", "study_id", "point_id_start"]
GROUPS = KEYS[:-1]
METHODS = ("steppy", "moveformer_full")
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
                    baseline, horizon, split, min(count, 64), section["samples"], section["studies"]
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
                frames.append(current[reference.columns])
                if count in BASELINE_COUNTS:
                    frames.append(reference.iloc[:len(samples)])
            print(f"Scored {horizon} {split} at all context lengths", flush=True)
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
            for method in METHODS:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--moveformer-scores", type=Path, required=True, help="Directory containing HORIZON_scores.parquet")
    parser.add_argument("--example-cases", type=Path, required=True, help="Parquet with case endpoints, geometry and history")
    parser.add_argument("--moveformer-maps", type=Path, required=True, help="NPZ with the selected example's probability maps")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the figure input bundle")
    parser.add_argument("--run", required=True, help="Run name used in the output directory")
    parser.add_argument("--figure-data", type=Path, default=INPUTS / "fig4", help="Reference layout and terrain sources")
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
    reference_inputs = validate_inputs(args.figure_data)
    layout = json.loads((args.figure_data / "layout.json").read_text())
    layout = {key: layout[key] for key in ("key", "extent_m", "probability_norm", "layout", "observation_histograms")}
    if Path(args.run).name != args.run or args.run in (".", ".."):
        parser.error("--run must be a single directory name")
    args.output.mkdir(parents=True, exist_ok=False)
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
    probabilities, panels, history, truth, pixels = qualitative(
        model, compiled, device, args.example_cases, args.moveformer_maps
    )
    scores, inputs = evaluate_context(
        model, compiled, manifest, config, device, args.moveformer_scores, args.output,
        sample_limit=args.sample_limit, num_workers=args.num_workers,
    )
    summary = summarize(scores)
    summary = summary.rename(columns={"context_steps": "requested_context_steps"}).assign(timescale="all")
    summary.to_csv(args.output / "summary.csv", index=False)
    np.savez_compressed(args.output / "probabilities.npz", **probabilities)
    layout["panels"] = panels
    for distribution in layout["observation_histograms"]["distributions"]:
        selected = scores[(scores.method == distribution["method"])
                          & (scores.requested_context_steps == distribution["maximum_context_steps"])]
        counts, _ = np.histogram(selected.context_steps, bins=distribution["bin_edges"])
        distribution.update(bin_counts=counts.tolist(), cases=len(selected),
                            actual_min=int(selected.context_steps.min()), actual_max=int(selected.context_steps.max()))
    write_json(args.output / "layout.json", layout)
    pd.read_parquet(args.example_cases).set_index(KEYS).loc[[EXAMPLE]].reset_index().to_parquet(args.output / "case.parquet", index=False)
    shutil.copy2(args.figure_data / "rasters.json", args.output / "rasters.json")
    diagnostic = args.device == "cpu" or args.sample_limit is not None
    for path in (args.example_cases, args.moveformer_maps):
        inputs[str(path.resolve())] = sha256(path)
    write_json(args.output / "evaluation.json", dict(
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
        step=metadata["step"], model_weights="ema", identities=metadata["identities"],
        source_sha256={str(path): sha256(path) for path in [
            Path(__file__), *sorted(Path(__file__).resolve().parents[1].joinpath("steppy").glob("*.py"))
        ]},
        inputs_sha256=inputs, complete=not diagnostic, sample_limit_per_group=args.sample_limit,
        precision="cuda-bfloat16-autocast" if args.device == "cuda" else "cpu-float32",
        context_rule="latest min(requested observations, available observations)",
        bootstrap="5000 paired whole-study resamples, seed 20260912, 95% percentile intervals",
        example=list(EXAMPLE), panels=panels,
    ))
    write_json(args.output / "inputs.json", dict(
        run=args.run, complete=not diagnostic, layout_inputs=reference_inputs,
        files={str(path.relative_to(args.output)): sha256(path) for path in sorted(args.output.iterdir()) if path.is_file()},
    ))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
