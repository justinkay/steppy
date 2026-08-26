from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from movebench.bench import config as bench_config
from movebench.geometry import LOCAL_GEOMETRY
from torch.utils.data import DataLoader

from step_lvm import defaults
from step_lvm.alphaearth import AlphaEarthGPUCache
from step_lvm.data import (
    collate_aligned_horizon_sequences,
    collate_step_sequences,
    load_aligned_dataset,
    load_dataset,
)
from step_lvm.metrics import grid_energy_scores
from step_lvm.movebench_results import (
    BASELINES,
    RESULTS_ROOT,
    SPLITS,
    read_baseline_study_scores,
    resolve_baseline_runs,
    sha256,
)
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import (
    aligned_horizon_view,
    atomic_file,
    build_model,
    forward_aligned_batch,
    forward_batch,
    load_checkpoint,
    restore_checkpoint,
    timescale_args,
    write_json,
)
from step_lvm.wandb_logging import log_full_evaluation_result


VERSION = 3
REPO_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path("/archive/vision/beery/movebench")
os.environ.setdefault("MOVEBENCH_DATA_ROOT", str(DATA_ROOT))
MODEL_METHOD = "step_lvm"
SCORE_FIELDS = ("study_id", "point_id_start", "energy_score_m")
METRIC = {
    "name": "energy_score",
    "geometry": LOCAL_GEOMETRY,
    "precision": "float64",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Score and aggregate full Step-LVM test-set energy metrics."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    model = commands.add_parser("model-study")
    model.add_argument("--run-dir", type=Path, required=True)
    model.add_argument("--step", type=int)
    model.add_argument("--timescale", choices=defaults.TIMESCALES)
    model.add_argument("--study-id")

    model_aggregate = commands.add_parser("model-aggregate")
    model_aggregate.add_argument("--run-dir", type=Path, required=True)
    model_aggregate.add_argument("--step", type=int, required=True)
    model_aggregate.add_argument("--timescale", choices=defaults.TIMESCALES)
    return parser.parse_args()


def identity_sha256(rows):
    digest = hashlib.sha256()
    for row in sorted(rows):
        digest.update(json.dumps(row, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


@contextmanager
def atomic_csv(path, fields):
    with atomic_file(path, mode="w+b") as raw:
        with gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0
        ) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(text, fieldnames=fields)
                writer.writeheader()
                yield writer


def read_scores(path, study_id):
    scores = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["study_id"] != study_id:
                raise ValueError(f"unexpected study in {path}: {row['study_id']}")
            point_id = int(row["point_id_start"])
            score = float(row["energy_score_m"])
            if point_id in scores or not math.isfinite(score):
                raise ValueError(f"invalid score row in {path}: {point_id}")
            scores[point_id] = score
    return scores


def selected_study(study_id, studies):
    studies = list(studies)
    if study_id is not None:
        if study_id not in studies:
            raise ValueError(f"study is not in the configured selection: {study_id}")
        return study_id
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    return studies[index]


def resolve_model_timescale(config, timescale):
    configured = tuple(config.get("timescales") or (config["timescale"],))
    if timescale is None:
        if len(configured) != 1:
            raise ValueError("--timescale is required for unified model evaluation")
        return configured[0]
    if timescale not in configured:
        raise ValueError(f"timescale is not configured for this model: {timescale}")
    return timescale


def evaluation_output_dir(run_dir, step, config, timescale):
    output_dir = Path(run_dir).resolve() / "full_evaluation"
    if config.get("timescales"):
        output_dir /= timescale
    return output_dir / f"step_{step}"


def model_output_dir(manifest):
    output_dir = Path(manifest["run_dir"]) / "full_evaluation"
    if manifest.get("unified"):
        output_dir /= manifest["timescale"]
    return output_dir / f"step_{manifest['step']}"


def prepare_model(run_dir, step=None, timescale=None):
    run_dir = Path(run_dir).resolve()
    requested = run_dir / "checkpoints" / (f"step_{step}.pt" if step else "best.pt")
    _, checkpoint = load_checkpoint(requested)
    step = int(checkpoint["step"])
    checkpoint_path = run_dir / "checkpoints" / f"step_{step}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    if requested.name == "best.pt" and not requested.samefile(checkpoint_path):
        raise ValueError(f"best.pt is not the selected step hardlink: {run_dir}")
    config = dict(checkpoint["config"])
    timescale = resolve_model_timescale(config, timescale)
    resolved_timescale = bench_config.resolve_timescale(timescale)
    if resolved_timescale["geometry"] != LOCAL_GEOMETRY:
        raise ValueError(f"unsupported timescale geometry: {timescale}")
    validation = json.loads(
        (run_dir / "validation" / f"step_{step}.json").read_text()
    )
    if validation.get("geometry") != LOCAL_GEOMETRY:
        raise ValueError(f"validation geometry mismatch: {run_dir}")
    validation_section = (
        validation["timescales"][timescale]
        if config.get("timescales")
        else validation
    )
    output_dir = evaluation_output_dir(run_dir, step, config, timescale)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        return load_model_manifest(run_dir, step, timescale)
    manifest = {
        "version": VERSION,
        "run_dir": str(run_dir),
        "step": step,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_size": checkpoint_path.stat().st_size,
        "timescale": timescale,
        "unified": bool(config.get("timescales")),
        "geometry": LOCAL_GEOMETRY,
        "mean_loss": float(validation_section["mean_loss"]),
        "validation_manifest_sha256": validation["validation_manifest_sha256"],
        "splits": list(config["validation_splits"]),
        "studies": list(config["studies"]),
    }
    write_json(manifest_path, manifest)
    print(f"prepared {manifest_path}")
    return manifest


def load_model_manifest(run_dir, step, timescale=None):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "config.json").read_text())
    timescale = resolve_model_timescale(config, timescale)
    path = evaluation_output_dir(run_dir, step, config, timescale) / "manifest.json"
    if not path.exists():
        return prepare_model(run_dir, step, timescale)
    manifest = json.loads(path.read_text())
    if (
        manifest.get("version") != VERSION
        or manifest.get("geometry") != LOCAL_GEOMETRY
        or manifest.get("timescale") != timescale
    ):
        raise ValueError(f"model manifest geometry mismatch: {path}")
    return manifest


def model_status_valid(path, manifest, output):
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    return (
        status.get("version") == VERSION
        and status.get("geometry") == LOCAL_GEOMETRY
        and status["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        and (status["num_points"] == 0 or output.exists())
    )


def empty_dataset_error(exc, split):
    return str(exc).startswith(f"No '{split}' sequence windows found")


def score_model_study(run_dir, step=None, study_id=None, timescale=None):
    manifest = (
        prepare_model(run_dir, step, timescale)
        if step is None
        else load_model_manifest(run_dir, step, timescale)
    )
    study_id = selected_study(study_id, manifest["studies"])
    output_dir = model_output_dir(manifest)
    outputs = {split: output_dir / split / f"{study_id}.csv.gz" for split in SPLITS}
    statuses = {split: output_dir / split / f"{study_id}.json" for split in SPLITS}
    if all(
        model_status_valid(statuses[split], manifest, outputs[split])
        for split in SPLITS
    ):
        print(f"model study already complete: {study_id}")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("full model evaluation requires CUDA")

    _, checkpoint = load_checkpoint(Path(manifest["checkpoint"]))
    config = dict(checkpoint["config"])
    config["run_dir"] = manifest["run_dir"]
    config["studies"] = [study_id]
    model_args = argparse.Namespace(**config)
    aligned = bool(getattr(model_args, "aligned_horizons", False))
    args = timescale_args(model_args, manifest["timescale"])
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    device = torch.device("cuda")
    model = None
    alphaearth_cache = None

    for split in SPLITS:
        if model_status_valid(statuses[split], manifest, outputs[split]):
            continue
        try:
            dataset = (
                load_aligned_dataset(
                    model_args,
                    taxonomy,
                    split,
                    [args.train_split, split],
                    reference_horizon=manifest["timescale"],
                    all_endpoints=False,
                )
                if aligned
                else load_dataset(
                    args, taxonomy, split, [args.train_split, split]
                )
            )
        except ValueError as exc:
            if not empty_dataset_error(exc, split):
                raise
            write_json(
                statuses[split],
                {
                    "version": VERSION,
                    "geometry": LOCAL_GEOMETRY,
                    "checkpoint_sha256": manifest["checkpoint_sha256"],
                    "split": split,
                    "study_id": study_id,
                    "num_points": 0,
                    "identity_sha256": identity_sha256([]),
                    "energy_sum_m": 0.0,
                    "mean_energy_score_m": None,
                    "skip_reason": str(exc),
                },
            )
            print(f"model {split} {study_id}: 0 points")
            continue
        if args.alphaearth_gpu_cache:
            if alphaearth_cache is None:
                alphaearth_cache = AlphaEarthGPUCache(
                    dataset.alphaearth_catalog, device, load_workers=16
                )
            elif dataset.alphaearth_catalog != alphaearth_cache.catalog:
                raise ValueError("AlphaEarth catalogs differ between splits")
        if model is None:
            model = build_model(dataset, taxonomy, model_args, device)
            restore_checkpoint(checkpoint, model)
            model.eval()

        output_hw = dataset.output_hw
        loader_kwargs = {
            "batch_size": args.batch_size,
            "shuffle": False,
            "num_workers": args.num_workers,
            "collate_fn": (
                collate_aligned_horizon_sequences
                if aligned
                else collate_step_sequences
            ),
            "pin_memory": args.pin_memory,
        }
        if args.num_workers:
            loader_kwargs["prefetch_factor"] = args.prefetch_factor
            loader_kwargs["persistent_workers"] = False
        loader = DataLoader(dataset, **loader_kwargs)
        point_ids = []
        total = 0.0
        count = 0
        with atomic_csv(outputs[split], SCORE_FIELDS) as writer, torch.no_grad():
            for batch in loader:
                if aligned:
                    out = forward_aligned_batch(
                        model, batch, device, use_amp=True, loss_last_n=1
                    )
                    eval_batch, eval_out = aligned_horizon_view(
                        batch, out, manifest["timescale"]
                    )
                else:
                    if alphaearth_cache is not None:
                        batch = alphaearth_cache.materialize(batch)
                    eval_batch = batch
                    eval_out = forward_batch(
                        model, batch, device, use_amp=True, loss_last_n=1
                    )
                n = int(eval_batch["real_mask"].shape[0])
                logits = eval_out["next_step_logits"][eval_out["loss_mask"]]
                probs = torch.softmax(logits.double(), dim=-1).reshape(
                    n, *output_hw
                )
                scores = (
                    grid_energy_scores(
                        probs,
                        eval_batch["target_xy_m"].to(device),
                        eval_batch["scale_features"]
                        .exp()
                        .squeeze(-1)
                        .to(device),
                    )
                    .cpu()
                    .tolist()
                )
                for current_study, point_id, score in zip(
                    eval_batch["study_id"],
                    eval_batch["point_id_start"].tolist(),
                    scores,
                ):
                    if current_study != study_id or not math.isfinite(score):
                        raise ValueError(
                            f"invalid model score: {current_study}/{point_id}"
                        )
                    writer.writerow(
                        {
                            "study_id": study_id,
                            "point_id_start": point_id,
                            "energy_score_m": repr(float(score)),
                        }
                    )
                    point_ids.append(int(point_id))
                    total += float(score)
                count += n
        if count != len(dataset) or len(set(point_ids)) != count:
            raise ValueError(f"model coverage mismatch: {split} {study_id}")
        write_json(
            statuses[split],
            {
                "version": VERSION,
                "geometry": LOCAL_GEOMETRY,
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "split": split,
                "study_id": study_id,
                "num_points": count,
                "identity_sha256": identity_sha256(
                    [(study_id, point_id) for point_id in point_ids]
                ),
                "energy_sum_m": total,
                "mean_energy_score_m": total / count,
                "skip_reason": None,
            },
        )
        print(f"model {split} {study_id}: {count} points")


def aggregate_model(run_dir, step, timescale=None):
    manifest = load_model_manifest(run_dir, step, timescale)
    run_dir = Path(manifest["run_dir"])
    output_dir = model_output_dir(manifest)
    run_dirs, baseline_sources = resolve_baseline_runs(
        RESULTS_ROOT, (manifest["timescale"],)
    )
    study_rows = []
    result = {
        "version": VERSION,
        "run_dir": str(run_dir),
        "step": step,
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "timescale": manifest["timescale"],
        "metric": METRIC,
        "geometry": LOCAL_GEOMETRY,
        "mean_loss": manifest["mean_loss"],
        "validation_manifest_sha256": manifest["validation_manifest_sha256"],
        "baseline_sources": baseline_sources,
        "splits": {},
    }

    for split in SPLITS:
        full_rows = []
        common_rows = []
        method_ratios = {MODEL_METHOD: [], **{method: [] for method in BASELINES}}
        zero_nomove_studies = []
        missing_baseline_studies = []
        source_digest = hashlib.sha256()
        for study_id in sorted(manifest["studies"]):
            status_path = output_dir / split / f"{study_id}.json"
            if not status_path.exists():
                raise FileNotFoundError(f"missing model status: {status_path}")
            status = json.loads(status_path.read_text())
            if (
                status.get("version") != VERSION
                or status.get("geometry") != LOCAL_GEOMETRY
                or status["checkpoint_sha256"] != manifest["checkpoint_sha256"]
            ):
                raise ValueError(f"stale model status: {status_path}")
            if status["num_points"] == 0:
                continue
            model_scores = read_scores(
                output_dir / split / f"{study_id}.csv.gz", study_id
            )
            if len(model_scores) != status["num_points"]:
                raise ValueError(f"model row-count mismatch: {split} {study_id}")
            mean_full = sum(model_scores.values()) / len(model_scores)
            full_rows.extend((study_id, point_id) for point_id in model_scores)
            study_rows.append(
                {
                    "split": split,
                    "cohort": "full",
                    "study_id": study_id,
                    "method": MODEL_METHOD,
                    "num_points": len(model_scores),
                    "mean_energy_score_m": mean_full,
                    "no_move_mean_energy_score_m": "",
                    "normalized_energy_score": "",
                }
            )

            try:
                baseline_scores, common_ids, provenance = (
                    read_baseline_study_scores(
                        run_dirs,
                        manifest["timescale"],
                        study_id,
                        split,
                    )
                )
            except FileNotFoundError:
                missing_baseline_studies.append(study_id)
                continue
            for method, source in provenance.items():
                source_digest.update(
                    json.dumps(
                        (study_id, method, source),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                )
                source_digest.update(b"\n")

            common_ids.intersection_update(model_scores)
            if not common_ids:
                continue
            means = {
                MODEL_METHOD: sum(model_scores[point_id] for point_id in common_ids)
                / len(common_ids),
                **{
                    method: sum(scores[point_id] for point_id in common_ids)
                    / len(common_ids)
                    for method, scores in baseline_scores.items()
                },
            }
            no_move = means["baseline_nomove"]
            if no_move <= 0:
                zero_nomove_studies.append(study_id)
                continue
            common_rows.extend((study_id, point_id) for point_id in common_ids)
            for method, mean in means.items():
                ratio = mean / no_move
                method_ratios[method].append(ratio)
                study_rows.append(
                    {
                        "split": split,
                        "cohort": "common",
                        "study_id": study_id,
                        "method": method,
                        "num_points": len(common_ids),
                        "mean_energy_score_m": mean,
                        "no_move_mean_energy_score_m": no_move,
                        "normalized_energy_score": ratio,
                    }
                )

        full_means = [
            row["mean_energy_score_m"]
            for row in study_rows
            if row["split"] == split
            and row["cohort"] == "full"
            and row["method"] == MODEL_METHOD
        ]
        methods = {
            method: {
                "normalized_study_macro_energy": sum(ratios) / len(ratios),
                "num_studies": len(ratios),
            }
            for method, ratios in method_ratios.items()
            if ratios
        }
        if MODEL_METHOD not in methods:
            raise ValueError(
                f"no common native MoveBench baseline cohort for "
                f"{manifest['timescale']} {split}"
            )
        result["splits"][split] = {
            "full": {
                "num_points": len(full_rows),
                "num_studies": len(full_means),
                "cohort_sha256": identity_sha256(full_rows),
                "raw_study_macro_energy_m": sum(full_means) / len(full_means),
            },
            "common": {
                "num_points": len(common_rows),
                "num_studies": methods[MODEL_METHOD]["num_studies"],
                "cohort_sha256": identity_sha256(common_rows),
                "source_metrics_sha256": source_digest.hexdigest(),
                "excluded_missing_baseline_studies": missing_baseline_studies,
                "excluded_zero_nomove_studies": zero_nomove_studies,
                "methods": methods,
            },
        }

    fields = (
        "split",
        "cohort",
        "study_id",
        "method",
        "num_points",
        "mean_energy_score_m",
        "no_move_mean_energy_score_m",
        "normalized_energy_score",
    )
    with atomic_csv(output_dir / "study_metrics.csv.gz", fields) as writer:
        writer.writerows(study_rows)
    write_json(output_dir / "summary.json", result)

    config = json.loads((run_dir / "config.json").read_text())
    config["run_dir"] = str(run_dir)
    log_full_evaluation_result(config, result, output_dir / "wandb.lock")
    print(json.dumps(result, indent=2))
    return result


def main():
    args = parse_args()
    if args.command == "model-study":
        score_model_study(
            args.run_dir, args.step, args.study_id, args.timescale
        )
    else:
        aggregate_model(args.run_dir, args.step, args.timescale)


if __name__ == "__main__":
    main()
