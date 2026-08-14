from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from movebench.geometry import METRIC_GEOMETRY

from full_evaluate import (
    RESULTS_ROOT,
    atomic_csv,
    empty_dataset_error,
    identity_sha256,
    read_scores,
)
from launch_slurm import (
    MOVEBENCH2_ENV,
    load_slurm_defaults,
    render_script,
    submit_script,
)
from step_lvm.alphaearth import AlphaEarthGPUCache
from step_lvm.data import collate_step_sequences, load_dataset
from step_lvm.metrics import grid_energy_scores
from step_lvm.movebench_results import (
    SPLITS,
    read_baseline_study_scores,
    resolve_baseline_runs,
)
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import (
    build_model,
    forward_batch,
    load_checkpoint,
    restore_checkpoint,
    write_json,
)
from visualizations.marginal_energy_lower_bounds import TIMESCALES, metric_rows


VERSION = 2
FIELDS = ("study_id", "point_id_start", "self_dispersion_m")
DEFAULT_ROOT = Path("visualizations/output/full_energy_scores/model_implied_oracle")


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Ours-implied energy oracles.")
    commands = parser.add_subparsers(dest="command", required=True)
    study = commands.add_parser("study")
    study.add_argument("--summary", type=Path, required=True)
    study.add_argument("--study-id")
    study.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    aggregate = commands.add_parser("aggregate")
    aggregate.add_argument("summaries", nargs=4, type=Path)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    launch = commands.add_parser("launch")
    launch.add_argument("summaries", nargs="+", type=Path)
    launch.add_argument(
        "--slurm-config", type=Path, default=Path("configs/slurm/shared.yaml")
    )
    launch.add_argument("--max-parallel", type=int, default=16)
    launch.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    launch.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def expected_distances(probs, truth_xy_m, pixel_size_m):
    probs = probs.to(dtype=torch.float64)
    batch_size, height, width = probs.shape
    device = probs.device
    truth = torch.as_tensor(
        truth_xy_m, dtype=torch.float64, device=device
    ).reshape(-1, 2)
    truth = truth.expand(batch_size, -1)
    pixel_size = torch.as_tensor(
        pixel_size_m, dtype=torch.float64, device=device
    ).reshape(-1)
    pixel_size = pixel_size.expand(batch_size)
    x = (
        torch.arange(width, dtype=torch.float64, device=device) - width // 2
    ).view(1, 1, width) * pixel_size.view(-1, 1, 1)
    y = (
        height // 2
        - torch.arange(height, dtype=torch.float64, device=device)
    ).view(1, height, 1) * pixel_size.view(-1, 1, 1)
    return torch.sum(
        probs
        * torch.sqrt(
            (x - truth[:, 0].view(-1, 1, 1)) ** 2
            + (y - truth[:, 1].view(-1, 1, 1)) ** 2
        ),
        dim=(-2, -1),
    )


def self_dispersion_scores(probs, truth_xy_m, pixel_size_m):
    return expected_distances(probs, truth_xy_m, pixel_size_m) - grid_energy_scores(
        probs, truth_xy_m, pixel_size_m
    )


def common_studies(summary_path):
    rows = metric_rows(summary_path.parent / "study_metrics.csv.gz")
    return rows, sorted(set().union(*(set(rows[split]) for split in SPLITS)))


def read_self_scores(path, study_id):
    scores = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["study_id"] != study_id:
                raise ValueError(f"unexpected study in {path}: {row['study_id']}")
            point_id = int(row["point_id_start"])
            score = float(row["self_dispersion_m"])
            if point_id in scores or not math.isfinite(score):
                raise ValueError(f"invalid self-dispersion row in {path}: {point_id}")
            scores[point_id] = score
    return scores


def status_valid(path, checkpoint_sha256, output):
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    return (
        status.get("version") == VERSION
        and status.get("metric_geometry") == METRIC_GEOMETRY
        and status["checkpoint_sha256"] == checkpoint_sha256
        and status["num_points"] > 0
        and output.exists()
    )


def score_study(summary_path, study_id, output_root):
    summary = json.loads(summary_path.read_text())
    if summary.get("metric_geometry") != METRIC_GEOMETRY:
        raise ValueError(f"summary metric geometry mismatch: {summary_path}")
    rows, studies = common_studies(summary_path)
    if study_id is None:
        study_id = studies[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    if study_id not in studies:
        raise ValueError(f"study is not in the common cohort: {study_id}")
    run_dir = Path(summary["run_dir"])
    checkpoint_path = run_dir / "checkpoints" / f"step_{summary['step']}.pt"
    _, checkpoint = load_checkpoint(checkpoint_path)
    output_dir = output_root / summary["timescale"]
    outputs = {
        split: output_dir / split / f"{study_id}.csv.gz"
        for split in SPLITS
        if study_id in rows[split]
    }
    statuses = {
        split: output_dir / "status" / split / f"{study_id}.json"
        for split in outputs
    }
    pending = [
        split
        for split in outputs
        if not status_valid(
            statuses[split], summary["checkpoint_sha256"], outputs[split]
        )
    ]
    if not pending:
        print(
            f"model-implied oracle already complete: "
            f"{summary['timescale']} {study_id}"
        )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("model-implied oracle evaluation requires CUDA")

    config = dict(checkpoint["config"])
    config["run_dir"] = str(run_dir)
    config["studies"] = [study_id]
    args = argparse.Namespace(**config)
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    device = torch.device("cuda")
    model = None
    alphaearth_cache = None
    baseline_runs, _ = resolve_baseline_runs(
        RESULTS_ROOT, (summary["timescale"],)
    )

    for split in pending:
        model_scores = read_scores(
            summary_path.parent / split / f"{study_id}.csv.gz", study_id
        )
        _, baseline_ids, _ = read_baseline_study_scores(
            baseline_runs, summary["timescale"], study_id, split
        )
        common_ids = set(model_scores) & baseline_ids
        if len(common_ids) != rows[split][study_id]["num_points"]:
            raise ValueError(
                f"common cohort mismatch: "
                f"{summary['timescale']} {split} {study_id}"
            )
        try:
            dataset = load_dataset(args, taxonomy, split, [args.train_split, split])
        except ValueError as exc:
            if empty_dataset_error(exc, split):
                raise ValueError(
                    f"missing common-cohort dataset: {study_id} {split}"
                ) from exc
            raise
        indices = [
            index
            for index, record in enumerate(dataset.windows)
            if record.point_id_start in common_ids
        ]
        point_ids = [dataset.windows[index].point_id_start for index in indices]
        if set(point_ids) != common_ids or len(point_ids) != len(common_ids):
            raise ValueError(
                f"dataset cohort mismatch: "
                f"{summary['timescale']} {split} {study_id}"
            )
        loader_kwargs = {
            "batch_size": args.batch_size,
            "shuffle": False,
            "num_workers": args.num_workers,
            "collate_fn": collate_step_sequences,
            "pin_memory": args.pin_memory,
        }
        if args.num_workers:
            loader_kwargs["prefetch_factor"] = args.prefetch_factor
            loader_kwargs["persistent_workers"] = False
        loader = DataLoader(Subset(dataset, indices), **loader_kwargs)
        if args.alphaearth_gpu_cache:
            if alphaearth_cache is None:
                alphaearth_cache = AlphaEarthGPUCache(
                    dataset.alphaearth_catalog, device, load_workers=16
                )
            elif dataset.alphaearth_catalog != alphaearth_cache.catalog:
                raise ValueError("AlphaEarth catalogs differ between splits")
        if model is None:
            model = build_model(dataset, taxonomy, args, device)
            restore_checkpoint(checkpoint, model)
            model.eval()

        count = 0
        total = 0.0
        scored_ids = []
        with atomic_csv(outputs[split], FIELDS) as writer, torch.no_grad():
            for batch in loader:
                n = int(batch["real_mask"].shape[0])
                if alphaearth_cache is not None:
                    batch = alphaearth_cache.materialize(batch)
                out = forward_batch(
                    model, batch, device, use_amp=True, loss_last_n=1
                )
                logits = out["next_step_logits"][out["loss_mask"]]
                probs = torch.softmax(logits.double(), dim=-1).reshape(
                    n, *dataset.output_hw
                )
                scores = (
                    self_dispersion_scores(
                        probs,
                        batch["target_xy_m"].to(device),
                        batch["scale_features"].exp().squeeze(-1).to(device),
                    )
                    .cpu()
                    .tolist()
                )
                for current_study, point_id, score in zip(
                    batch["study_id"], batch["point_id_start"].tolist(), scores
                ):
                    if (
                        current_study != study_id
                        or not math.isfinite(score)
                        or score < 0
                    ):
                        raise ValueError(
                            f"invalid model-implied oracle: {current_study}/{point_id}"
                        )
                    writer.writerow(
                        {
                            "study_id": study_id,
                            "point_id_start": point_id,
                            "self_dispersion_m": repr(float(score)),
                        }
                    )
                    scored_ids.append(int(point_id))
                    total += float(score)
                count += n
        if count != len(common_ids) or set(scored_ids) != common_ids:
            raise ValueError(
                f"scored cohort mismatch: "
                f"{summary['timescale']} {split} {study_id}"
            )
        write_json(
            statuses[split],
            {
                "version": VERSION,
                "metric_geometry": METRIC_GEOMETRY,
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "timescale": summary["timescale"],
                "split": split,
                "study_id": study_id,
                "num_points": count,
                "identity_sha256": identity_sha256(
                    [(study_id, point_id) for point_id in scored_ids]
                ),
                "self_dispersion_sum_m": total,
                "mean_self_dispersion_m": total / count,
            },
        )
        print(
            f"model-implied oracle {summary['timescale']} {split} "
            f"{study_id}: {count} points"
        )


def bootstrap_interval(values, seed, draws=10_000):
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(draws, len(values)), replace=True)
    return np.quantile(samples.mean(axis=1), (0.025, 0.975)).tolist()


def aggregate(summaries, output_root, output):
    result = {
        "version": 1,
        "definition": "0.5 * E[d(X, X') | context], X and X' iid from Ours",
        "interpretation": "equals the conditional oracle only if Ours predicts Q=P",
        "metric_geometry": METRIC_GEOMETRY,
        "timescales": {},
    }
    for expected_timescale, summary_path in zip(TIMESCALES, summaries):
        summary = json.loads(summary_path.read_text())
        timescale = summary["timescale"]
        if timescale != expected_timescale:
            raise ValueError(f"expected {expected_timescale}, got {timescale}")
        if summary.get("metric_geometry") != METRIC_GEOMETRY:
            raise ValueError(f"summary metric geometry mismatch: {summary_path}")
        rows, _ = common_studies(summary_path)
        baseline_runs, _ = resolve_baseline_runs(RESULTS_ROOT, (timescale,))
        panels = {}
        for split in SPLITS:
            ratios = []
            studies = {}
            for study_id, config in rows[split].items():
                status_path = (
                    output_root
                    / timescale
                    / "status"
                    / split
                    / f"{study_id}.json"
                )
                score_path = (
                    output_root / timescale / split / f"{study_id}.csv.gz"
                )
                if not status_valid(
                    status_path, summary["checkpoint_sha256"], score_path
                ):
                    raise FileNotFoundError(
                        f"missing model-implied oracle: "
                        f"{timescale} {split} {study_id}"
                    )
                scores = read_self_scores(score_path, study_id)
                baseline_scores, _, _ = read_baseline_study_scores(
                    baseline_runs, timescale, study_id, split
                )
                no_move = baseline_scores["baseline_nomove"]
                if (
                    not set(scores).issubset(no_move)
                    or len(scores) != config["num_points"]
                ):
                    raise ValueError(
                        f"aggregate cohort mismatch: "
                        f"{timescale} {split} {study_id}"
                    )
                score_mean = float(np.mean(list(scores.values())))
                no_move_mean = float(
                    np.mean([no_move[point_id] for point_id in scores])
                )
                ratio = score_mean / no_move_mean
                ratios.append(ratio)
                studies[study_id] = {
                    "normalized_energy": ratio,
                    "mean_self_dispersion_m": score_mean,
                    "no_move_energy_m": no_move_mean,
                    "num_points": len(scores),
                }
            values = np.asarray(ratios)
            seed = int.from_bytes(
                hashlib.sha256(f"{timescale}\0{split}".encode()).digest()[:8], "little"
            )
            panels[split] = {
                "normalized_study_macro_energy": float(values.mean()),
                "bootstrap_95_interval": bootstrap_interval(values, seed),
                "num_studies": len(studies),
                "num_points": sum(study["num_points"] for study in studies.values()),
                "studies": studies,
            }
        result["timescales"][timescale] = {"splits": panels}
    write_json(output, result)
    print(json.dumps(result, indent=2))


def launch(summaries, slurm_config, max_parallel, output_root, dry_run):
    defaults = load_slurm_defaults(slurm_config)
    jobs = []
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text())
        _, studies = common_studies(summary_path)
        current = dict(defaults)
        current["array"] = f"0-{len(studies) - 1}%{max_parallel}"
        logs = output_root / summary["timescale"] / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        script = render_script(
            Path.cwd(),
            current,
            f"ours-oracle-{summary['timescale']}",
            [
                MOVEBENCH2_ENV / "bin/python",
                "-m",
                "visualizations.model_implied_oracle",
                "study",
                "--summary",
                summary_path.resolve(),
                "--output-root",
                output_root.resolve(),
            ],
            logs.resolve() / "%A_%a.out",
        )
        if dry_run:
            print(script)
        else:
            jobs.append(submit_script(script).split(";")[0])
    if jobs:
        print("jobs: " + ", ".join(jobs))


def main():
    args = parse_args()
    if args.command == "study":
        score_study(args.summary, args.study_id, args.output_root)
    elif args.command == "aggregate":
        aggregate(args.summaries, args.output_root, args.output)
    else:
        launch(
            args.summaries,
            args.slurm_config,
            args.max_parallel,
            args.output_root,
            args.dry_run,
        )


if __name__ == "__main__":
    main()
