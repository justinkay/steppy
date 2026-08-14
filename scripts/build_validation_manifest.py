from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from pyproj import Transformer

from movebench import Study, paths
from movebench.bench import config as bench_config
from movebench.datasets.chips import ChipDataset
from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.study import resolve_study_selection
from step_lvm.metrics import grid_energy_scores


EARTH_RADIUS_M = 6_371_000.0
OUTPUT_HW = (101, 101)
SPLITS = ("test_temporal", "test_individual")
TIMESCALES = ("1h", "12h", "1d", "7d")
BASELINES = {
    "baseline_nomove": {
        "method": "baseline_nomove",
        "covariate_set": "all",
        "manifest": "main_results__711cbc564738bb88.json",
    },
    "baseline_randomwalk": {
        "method": "baseline_randomwalk",
        "covariate_set": "all",
        "manifest": "main_results__711cbc564738bb88.json",
    },
    "baseline_meanmove": {
        "method": "baseline_randomwalk",
        "covariate_set": "all",
        "manifest": "main_results__711cbc564738bb88.json",
        "derived": "corrected_grid_mean",
    },
    "issf_linear_alphaearth_only": {
        "method": "issf_linear",
        "covariate_set": "alphaearth_only",
        "manifest": "main_results_v2__cea542879bbfd2f3.json",
    },
    "deepssf_alphaearth_only": {
        "method": "deepssf",
        "covariate_set": "alphaearth_only",
        "manifest": "main_results_v2__cea542879bbfd2f3.json",
    },
    "moveformer_alphaearth_only": {
        "method": "moveformer",
        "covariate_set": "alphaearth_only",
        "manifest": "main_results_v2__25c90d076890aa92.json",
    },
    "moveformer_full_alphaearth_only": {
        "method": "moveformer-full",
        "covariate_set": "alphaearth_only",
        "manifest": "main_results_v2__e0468319d3a57a9c.json",
        "shared_predictions": True,
    },
}
PREDICTION_BASELINES = tuple(
    key for key, baseline in BASELINES.items() if "derived" not in baseline
)
GRID_BASELINES = tuple(
    key
    for key, baseline in BASELINES.items()
    if key != "baseline_nomove" and "derived" not in baseline
)
TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
FROM_3857 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create fixed validation sets with coordinate-corrected baseline scores."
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
        default=Path("/archive/vision/beery/movebench/results/bench"),
    )
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run_dirs(results_root, timescales=TIMESCALES):
    run_dirs = {key: {} for key in BASELINES}
    metadata = {}
    for key, baseline in BASELINES.items():
        manifest_path = results_root / "manifests" / baseline["manifest"]
        manifest = json.loads(manifest_path.read_text())
        shared = {
            run["timescale"]: results_root / "runs" / run["run_key"]
            for run in manifest["planned_runs"]
            if run.get("full_shared_training_run")
        }
        for run in manifest["planned_runs"]:
            if (
                run["method"] == baseline["method"]
                and run["covariate_set"] == baseline["covariate_set"]
                and run["timescale"] in timescales
            ):
                run_dir = results_root / "runs" / run["run_key"]
                if baseline.get("shared_predictions"):
                    run_dir = (
                        shared[run["timescale"]]
                        / "study_scores"
                        / run["study_id"]
                    )
                run_dirs[key][(run["timescale"], run["study_id"])] = run_dir
        source = {
            **baseline,
            "source_manifest_sha256": sha256(manifest_path),
        }
        if baseline.get("shared_predictions"):
            digest = hashlib.sha256()
            for (timescale, study_id), run_dir in sorted(run_dirs[key].items()):
                for split in SPLITS:
                    path = run_dir / "predictions" / f"{split}.pt"
                    digest.update(f"{timescale}\0{study_id}\0{split}\0".encode())
                    if path.exists():
                        stat = path.stat()
                        digest.update(f"{stat.st_size}\0{stat.st_mtime_ns}".encode())
            source["source_predictions_sha256"] = digest.hexdigest()
        metadata[key] = source
    return run_dirs, metadata


def study_plan(study, timescale):
    config = bench_config.resolve_timescale(timescale, study_id=study.study_id)
    layers = load_layers_config(paths.repo_root() / str(config["layers_config"]))
    plan = REGISTRY.resolve(replace(layers, layers=["alphaearth_embeddings"]))
    tile_dir = (
        study.study_dir
        / "rasters"
        / str(plan.rasters_hash)
        / "tiles"
        / "alphaearth_embeddings"
    )
    return plan if any(tile_dir.glob("index*.json")) else None


def load_steps(study, split, plan):
    try:
        return ChipDataset(
            study_dir=study.study_dir,
            trajectories_path=study.trajectories_path,
            split=split,
            selected_splits=["train", split],
            plan=plan,
            output_hw=OUTPUT_HW,
            normalize=False,
            mode="steps",
        )
    except ValueError as exc:
        if any(
            text in str(exc)
            for text in (
                "No valid step starts",
                "No rows found",
                "requires a non-empty train split",
                "No valid interval step lengths computed",
            )
        ):
            return None
        raise


def prediction_path(run_dirs, baseline, timescale, study_id, split):
    run_dir = run_dirs[baseline].get((timescale, study_id))
    return None if run_dir is None else run_dir / "predictions" / f"{split}.pt"


def eligible_rows(timescale, studies, run_dirs):
    eligible = {split: [] for split in SPLITS}
    for index, study_id in enumerate(studies, 1):
        study = Study(study_id)
        plan = study_plan(study, timescale)
        if plan is None:
            continue
        for split in SPLITS:
            prediction_paths = [
                prediction_path(run_dirs, key, timescale, study_id, split)
                for key in PREDICTION_BASELINES
            ]
            if any(path is None or not path.exists() for path in prediction_paths):
                continue
            chips = load_steps(study, split, plan)
            if chips is None:
                continue
            common = set(int(x) for x in chips.step_starts_df["point_id_start"])
            for path in prediction_paths:
                artifact = torch.load(
                    path, map_location="cpu", weights_only=True, mmap=True
                )
                common.intersection_update(
                    int(x) for x in artifact["point_id_start"].tolist()
                )
            eligible[split].extend((study_id, point_id) for point_id in common)
        if index % 25 == 0:
            counts = ", ".join(
                f"{split}={len(rows)}" for split, rows in eligible.items()
            )
            print(f"{timescale}: scanned {index}/{len(studies)} studies ({counts})")
    return {split: sorted(set(rows)) for split, rows in eligible.items()}


def shuffled_rows(rows, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(rows), generator=generator).tolist()
    return [rows[index] for index in indices]


def target_transformer(start_lon, start_lat):
    crs = (
        f"+proj=aeqd +lat_0={start_lat:.17g} +lon_0={start_lon:.17g} "
        f"+R={EARTH_RADIUS_M:.17g} +units=m +no_defs +type=crs"
    )
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def transform_relative_coordinates(transformer, start_lon, start_lat, dx_m, dy_m):
    start_x_m, start_y_m = TO_3857.transform(start_lon, start_lat)
    lon, lat = FROM_3857.transform(start_x_m + dx_m, start_y_m + dy_m)
    return transformer.transform(lon, lat)


def grid_geometry(height, width, pixel_size_m):
    x_coords = (
        torch.arange(width, dtype=torch.float64) - width // 2
    ) * pixel_size_m
    y_coords = (
        height // 2 - torch.arange(height, dtype=torch.float64)
    ) * pixel_size_m
    grid_x = x_coords.view(1, -1).expand(height, width)
    grid_y = y_coords.view(-1, 1).expand(height, width)
    return grid_x, grid_y


def grid_mean_energy_scores(probs, truth_xy_m, pixel_size_m):
    height, width = probs.shape[-2:]
    grid_x, grid_y = grid_geometry(height, width, pixel_size_m)
    means = torch.stack(
        (
            (probs * grid_x).sum(dim=(-2, -1)),
            (probs * grid_y).sum(dim=(-2, -1)),
        ),
        dim=1,
    )
    return torch.linalg.vector_norm(means - truth_xy_m, dim=1)


def rebin_probabilities(probs, transformed_x, transformed_y, pixel_size_m):
    methods, height, width = probs.shape
    cols = np.clip(
        np.asarray(transformed_x) / pixel_size_m + width // 2,
        0.0,
        width - 1.0,
    )
    rows = np.clip(
        height // 2 - np.asarray(transformed_y) / pixel_size_m,
        0.0,
        height - 1.0,
    )
    col0 = np.floor(cols).astype(np.int64)
    row0 = np.floor(rows).astype(np.int64)
    col1 = np.minimum(col0 + 1, width - 1)
    row1 = np.minimum(row0 + 1, height - 1)
    dc = cols - col0
    dr = rows - row0
    output = torch.zeros((methods, height * width), dtype=torch.float64)
    flat_probs = probs.reshape(methods, -1)
    for row, col, weight in (
        (row0, col0, (1.0 - dr) * (1.0 - dc)),
        (row0, col1, (1.0 - dr) * dc),
        (row1, col0, dr * (1.0 - dc)),
        (row1, col1, dr * dc),
    ):
        indices = torch.from_numpy(row * width + col).view(1, -1)
        weights = torch.from_numpy(weight).view(1, -1)
        output.scatter_add_(1, indices.expand(methods, -1), flat_probs * weights)
    output /= output.sum(dim=1, keepdim=True)
    return output.reshape(methods, height, width)


def score_rows(timescale, split, selected, run_dirs, batch_size=16):
    grouped = defaultdict(list)
    for output_index, (study_id, point_id) in enumerate(selected):
        grouped[study_id].append((output_index, point_id))
    output = [None] * len(selected)

    for study_index, (study_id, requested) in enumerate(grouped.items(), 1):
        study = Study(study_id)
        chips = load_steps(study, split, study_plan(study, timescale))
        rows = chips.step_starts_df.set_index("point_id_start", drop=False)
        artifacts = {
            key: torch.load(
                prediction_path(run_dirs, key, timescale, study_id, split),
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            for key in PREDICTION_BASELINES
        }
        requested_ids = {point_id for _, point_id in requested}
        artifact_indices = {
            key: {
                int(point_id): index
                for index, point_id in enumerate(artifact["point_id_start"].tolist())
                if int(point_id) in requested_ids
            }
            for key, artifact in artifacts.items()
        }
        grid_shapes = {
            tuple(int(x) for x in artifacts[key]["scores"].shape[1:])
            for key in GRID_BASELINES
        }
        source_pixel_sizes = {
            float(artifacts[key]["pixel_size_m"]) for key in GRID_BASELINES
        }
        if grid_shapes != {OUTPUT_HW} or len(source_pixel_sizes) != 1:
            raise ValueError(f"incompatible grid artifacts for {timescale} {study_id}")
        source_pixel_size_m = source_pixel_sizes.pop()
        target_pixel_size_m = float(chips.pixel_size_m)
        height, width = OUTPUT_HW
        geometry = grid_geometry(height, width, source_pixel_size_m)
        source_dx = geometry[0].numpy().reshape(-1)
        source_dy = geometry[1].numpy().reshape(-1)

        for offset in range(0, len(requested), batch_size):
            corrected = []
            truths = []
            metadata = []
            for output_index, point_id in requested[offset : offset + batch_size]:
                row = rows.loc[point_id]
                start_lon = float(row["start_lon"])
                start_lat = float(row["start_lat"])
                transformer = target_transformer(start_lon, start_lat)
                truth_x, truth_y = transformer.transform(
                    float(row["end_lon"]), float(row["end_lat"])
                )

                no_move_index = artifact_indices["baseline_nomove"][point_id]
                no_move = artifacts["baseline_nomove"]
                pred_x, pred_y = transform_relative_coordinates(
                    transformer,
                    start_lon,
                    start_lat,
                    float(no_move["dx_m"][no_move_index]),
                    float(no_move["dy_m"][no_move_index]),
                )
                no_move_score = math.hypot(
                    float(pred_x) - truth_x, float(pred_y) - truth_y
                )
                if not math.isfinite(no_move_score):
                    continue

                logits = torch.stack(
                    [
                        artifacts[key]["scores"][artifact_indices[key][point_id]]
                        for key in GRID_BASELINES
                    ]
                ).to(dtype=torch.float64)
                if not bool(torch.isfinite(logits).all()):
                    continue
                probs = torch.softmax(logits.reshape(len(GRID_BASELINES), -1), dim=1)
                probs = probs.reshape(len(GRID_BASELINES), height, width)
                transformed_x, transformed_y = transform_relative_coordinates(
                    transformer,
                    start_lon,
                    start_lat,
                    source_dx,
                    source_dy,
                )
                corrected.append(
                    rebin_probabilities(
                        probs,
                        transformed_x,
                        transformed_y,
                        target_pixel_size_m,
                    )
                )
                truths.append((truth_x, truth_y))
                metadata.append((output_index, point_id, row, no_move_score))

            if not corrected:
                continue
            corrected_probs = torch.stack(corrected)
            truth_xy_m = torch.tensor(truths, dtype=torch.float64)
            energy_scores = grid_energy_scores(
                corrected_probs.reshape(-1, height, width),
                truth_xy_m.repeat_interleave(len(GRID_BASELINES), dim=0),
                target_pixel_size_m,
            ).reshape(-1, len(GRID_BASELINES))
            meanmove_scores = grid_mean_energy_scores(
                corrected_probs[:, GRID_BASELINES.index("baseline_randomwalk")],
                truth_xy_m,
                target_pixel_size_m,
            )
            for (
                output_index,
                point_id,
                row,
                no_move_score,
            ), scores, meanmove_score in zip(
                metadata, energy_scores, meanmove_scores
            ):
                if not bool(torch.isfinite(scores).all()):
                    continue
                output[output_index] = {
                    "study_id": study_id,
                    "point_id_start": int(point_id),
                    "point_id_end": int(row["point_id_end"]),
                    "timestamp_ns": int(row["timestamp"].value),
                    "timestamp_end_ns": int(row["timestamp_end"].value),
                    "energy_score_m": {
                        "baseline_nomove": no_move_score,
                        **{
                            key: float(score)
                            for key, score in zip(GRID_BASELINES, scores)
                        },
                        "baseline_meanmove": float(meanmove_score),
                    },
                }
        if study_index % 10 == 0 or study_index == len(grouped):
            print(
                f"{timescale} {split}: scored "
                f"{study_index}/{len(grouped)} selected studies"
            )
    return output


def select_and_score(timescale, split, rows, num_samples, seed, run_dirs):
    if len(rows) < num_samples:
        raise ValueError(
            f"requested {num_samples} validation rows from an eligible pool of {len(rows)}"
        )
    candidates = shuffled_rows(rows, seed)
    selected = []
    cursor = 0
    while len(selected) < num_samples:
        count = num_samples - len(selected)
        batch = candidates[cursor : cursor + count]
        if not batch:
            raise ValueError(
                f"only {len(selected)} candidates have finite baseline scores"
            )
        selected.extend(
            row
            for row in score_rows(timescale, split, batch, run_dirs)
            if row is not None
        )
        cursor += len(batch)
    identities = [(row["study_id"], row["point_id_start"]) for row in selected]
    encoded = json.dumps(identities, separators=(",", ":")).encode()
    return selected, hashlib.sha256(encoded).hexdigest(), cursor - len(selected)


def main():
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to replace fixed manifest: {args.output}")
    os.environ["MOVEBENCH_DATA_ROOT"] = str(args.data_root)
    run_dirs, baseline_metadata = load_run_dirs(args.results_root)
    studies = list(resolve_study_selection("all"))
    manifest = {
        "version": 1,
        "seed": args.seed,
        "num_samples_per_split": args.num_samples,
        "splits": list(SPLITS),
        "timescales": {},
        "baselines": baseline_metadata,
        "selection": (
            "torch.randperm(seed) over lexicographically sorted "
            "common identities; take the first rows with finite baseline scores"
        ),
        "coordinate_adapter": {
            "source": "EPSG:3857 offsets relative to each step start",
            "target": "spherical AEQD centered on each step start",
            "earth_radius_m": EARTH_RADIUS_M,
            "grid_rebin": "mass-conserving bilinear splat onto the Step grid",
        },
    }

    for timescale in args.timescales:
        pools = eligible_rows(timescale, studies, run_dirs)
        manifest["timescales"][timescale] = {}
        for split in SPLITS:
            selected, selection_sha256, rejected = select_and_score(
                timescale,
                split,
                pools[split],
                args.num_samples,
                args.seed,
                run_dirs,
            )
            print(
                f"{timescale} {split}: selected {len(selected)} "
                f"from {len(pools[split])} eligible rows"
            )
            manifest["timescales"][timescale][split] = {
                "eligible_count": len(pools[split]),
                "rejected_nonfinite_count": rejected,
                "selection_sha256": selection_sha256,
                "samples": selected,
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
