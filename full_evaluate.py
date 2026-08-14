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
from torch.utils.data import DataLoader

from step_lvm.alphaearth import AlphaEarthGPUCache
from step_lvm.data import collate_step_sequences, load_dataset
from step_lvm.defaults import OUTPUT_HW
from step_lvm.metrics import grid_energy_scores
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.wandb_logging import log_full_evaluation_result
from step_lvm.training import (
    CHECKPOINT_VERSION,
    atomic_file,
    build_model,
    forward_batch,
    restore_checkpoint,
    write_json,
)
from scripts.build_validation_manifest import (
    BASELINES,
    SPLITS,
    TIMESCALES,
    eligible_rows,
    load_run_dirs,
    prediction_path,
    score_rows,
    sha256,
)
from movebench.study import resolve_study_selection


VERSION = 1
REPO_DIR = Path(__file__).resolve().parent
FULL_ROOT = REPO_DIR / "runs/full_evaluation"
BASELINE_ROOT = FULL_ROOT / "baselines"
DATA_ROOT = Path("/archive/vision/beery/movebench")
RESULTS_ROOT = DATA_ROOT / "results/bench"
os.environ.setdefault("MOVEBENCH_DATA_ROOT", str(DATA_ROOT))
MODEL_METHOD = "step_lvm"
SCORE_FIELDS = ("study_id", "point_id_start", "energy_score_m")
METRIC = {
    "name": "energy_score",
    "coordinates": "spherical AEQD centered on each step start",
    "earth_radius_m": 6_371_000.0,
    "grid_rebin": "mass-conserving bilinear splat onto the Step grid",
    "precision": "float64",
}


def load_evaluation_checkpoint(path):
    path = Path(path).resolve()
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if checkpoint.get("checkpoint_version") not in (7, CHECKPOINT_VERSION):
        raise ValueError(f"unsupported checkpoint format: {path}")
    if (
        checkpoint["checkpoint_version"] == 7
        and checkpoint["config"]["decoder"] == "movement"
    ):
        checkpoint["config"] = dict(checkpoint["config"])
        checkpoint["config"]["movement_filter_bank"] = [
            f"gamma/von_mises={checkpoint['config']['num_filters']}"
        ]
    return path, checkpoint


def parse_args():
    parser = argparse.ArgumentParser(
        description="Score and aggregate full Step-LVM test-set energy metrics."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    baseline = commands.add_parser("baseline-study")
    baseline.add_argument("--timescale", required=True, choices=TIMESCALES)
    baseline.add_argument("--study-id")

    baseline_aggregate = commands.add_parser("baseline-aggregate")
    baseline_aggregate.add_argument("--timescale", required=True, choices=TIMESCALES)

    model = commands.add_parser("model-study")
    model.add_argument("--run-dir", type=Path, required=True)
    model.add_argument("--step", type=int)
    model.add_argument("--study-id")

    model_aggregate = commands.add_parser("model-aggregate")
    model_aggregate.add_argument("--run-dir", type=Path, required=True)
    model_aggregate.add_argument("--step", type=int, required=True)
    return parser.parse_args()


def json_sha256(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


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


def write_scores(path, rows, method=None):
    with atomic_csv(path, SCORE_FIELDS) as writer:
        for row in rows:
            score = (
                row["energy_score_m"]
                if method is None
                else row["energy_score_m"][method]
            )
            writer.writerow(
                {
                    "study_id": row["study_id"],
                    "point_id_start": row["point_id_start"],
                    "energy_score_m": repr(float(score)),
                }
            )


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


def baseline_context(timescale):
    run_dirs, metadata = load_run_dirs(RESULTS_ROOT, (timescale,))
    source = {
        "version": VERSION,
        "timescale": timescale,
        "baselines": metadata,
    }
    key = json_sha256(source)
    return run_dirs, source, key, BASELINE_ROOT / timescale / f".{key}.staging"


def find_baseline_result(timescale, source_key):
    root = BASELINE_ROOT / timescale
    index_path = root / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index["source_sha256"] == source_key:
            path = root / index["result_sha256"]
            if path.exists():
                return path
    for summary_path in root.glob("*/summary.json"):
        if summary_path.parent.name.startswith("."):
            continue
        summary = json.loads(summary_path.read_text())
        if summary["source_sha256"] == source_key:
            return summary_path.parent
    return None


def baseline_status_valid(path, source_key, files):
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    return (
        status["version"] == VERSION
        and status["source_sha256"] == source_key
        and (status["num_points"] == 0 or all(path.exists() for path in files))
    )


def score_baseline_study(timescale, study_id=None):
    studies = list(resolve_study_selection("all"))
    study_id = selected_study(study_id, studies)
    run_dirs, source, source_key, staging = baseline_context(timescale)
    result = find_baseline_result(timescale, source_key)
    if result is not None:
        print(f"baseline result already complete: {result}")
        return

    statuses = {
        split: staging / "status" / split / f"{study_id}.json" for split in SPLITS
    }
    outputs = {
        split: [
            staging / split / method / f"{study_id}.csv.gz" for method in BASELINES
        ]
        for split in SPLITS
    }
    if all(
        baseline_status_valid(statuses[split], source_key, outputs[split])
        for split in SPLITS
    ):
        print(f"baseline study already complete: {timescale} {study_id}")
        return

    pools = eligible_rows(timescale, [study_id], run_dirs)
    for split in SPLITS:
        if baseline_status_valid(statuses[split], source_key, outputs[split]):
            continue
        eligible = pools[split]
        scored = [
            row
            for row in score_rows(timescale, split, eligible, run_dirs)
            if row is not None
        ]
        for method, path in zip(BASELINES, outputs[split]):
            write_scores(path, scored, method)
        sources = {
            method: (
                str(path)
                if (path := prediction_path(
                    run_dirs, method, timescale, study_id, split
                ))
                else None
            )
            for method in BASELINES
        }
        identities = [(study_id, row["point_id_start"]) for row in scored]
        write_json(
            statuses[split],
            {
                "version": VERSION,
                "source_sha256": source_key,
                "timescale": timescale,
                "split": split,
                "study_id": study_id,
                "eligible_points": len(eligible),
                "rejected_nonfinite_points": len(eligible) - len(scored),
                "num_points": len(scored),
                "identity_sha256": identity_sha256(identities),
                "source_predictions": sources,
            },
        )
        print(f"baseline {timescale} {split} {study_id}: {len(scored)} points")


def aggregate_baselines(timescale):
    studies = sorted(resolve_study_selection("all"))
    _, source, source_key, staging = baseline_context(timescale)
    existing = find_baseline_result(timescale, source_key)
    if existing is not None:
        print(f"baseline result already complete: {existing}")
        return existing

    summary = {
        "version": VERSION,
        "source_sha256": source_key,
        "timescale": timescale,
        "metric": METRIC,
        "baselines": source["baselines"],
        "splits": {},
    }
    combined = hashlib.sha256()
    for split in SPLITS:
        split_rows = []
        eligible = rejected = 0
        for study_id in studies:
            status_path = staging / "status" / split / f"{study_id}.json"
            if not status_path.exists():
                raise FileNotFoundError(f"missing baseline status: {status_path}")
            status = json.loads(status_path.read_text())
            if status["source_sha256"] != source_key:
                raise ValueError(f"stale baseline status: {status_path}")
            eligible += status["eligible_points"]
            rejected += status["rejected_nonfinite_points"]
            if status["num_points"] == 0:
                continue
            method_scores = {
                method: read_scores(
                    staging / split / method / f"{study_id}.csv.gz", study_id
                )
                for method in BASELINES
            }
            identities = set(next(iter(method_scores.values())))
            if any(set(scores) != identities for scores in method_scores.values()):
                raise ValueError(f"baseline identity mismatch: {split} {study_id}")
            if len(identities) != status["num_points"]:
                raise ValueError(f"baseline row-count mismatch: {split} {study_id}")
            split_rows.extend((study_id, point_id) for point_id in identities)
        split_hash = identity_sha256(split_rows)
        combined.update(split.encode())
        combined.update(split_hash.encode())
        summary["splits"][split] = {
            "eligible_points": eligible,
            "rejected_nonfinite_points": rejected,
            "num_points": len(split_rows),
            "num_studies": len({study_id for study_id, _ in split_rows}),
            "cohort_sha256": split_hash,
        }
    summary["cohort_sha256"] = combined.hexdigest()
    summary["result_sha256"] = json_sha256(
        {
            "source_sha256": source_key,
            "cohort_sha256": summary["cohort_sha256"],
        }
    )
    write_json(staging / "summary.json", summary)
    target = BASELINE_ROOT / timescale / summary["result_sha256"]
    if target.exists():
        current = json.loads((target / "summary.json").read_text())
        if current != summary:
            raise FileExistsError(f"conflicting baseline result: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, target)
    write_json(
        BASELINE_ROOT / timescale / "index.json",
        {
            "version": VERSION,
            "source_sha256": source_key,
            "cohort_sha256": summary["cohort_sha256"],
            "result_sha256": summary["result_sha256"],
        },
    )
    print(f"wrote {target}")
    return target


def prepare_model(run_dir, step=None):
    run_dir = Path(run_dir).resolve()
    requested = run_dir / "checkpoints" / (f"step_{step}.pt" if step else "best.pt")
    _, checkpoint = load_evaluation_checkpoint(requested)
    step = int(checkpoint["step"])
    checkpoint_path = run_dir / "checkpoints" / f"step_{step}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    if requested.name == "best.pt" and not requested.samefile(checkpoint_path):
        raise ValueError(f"best.pt is not the selected step hardlink: {run_dir}")
    config = dict(checkpoint["config"])
    if config["timescale"] not in TIMESCALES:
        raise ValueError(f"unsupported timescale: {config['timescale']}")
    validation = json.loads((run_dir / "validation" / f"step_{step}.json").read_text())
    output_dir = run_dir / "full_evaluation" / f"step_{step}"
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    manifest = {
        "version": VERSION,
        "run_dir": str(run_dir),
        "step": step,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_size": checkpoint_path.stat().st_size,
        "timescale": config["timescale"],
        "mean_loss": float(validation["mean_loss"]),
        "validation_manifest_sha256": validation.get("validation_manifest_sha256"),
        "splits": list(config["validation_splits"]),
        "studies": list(config["studies"]),
    }
    write_json(manifest_path, manifest)
    print(f"prepared {manifest_path}")
    return manifest


def load_model_manifest(run_dir, step):
    path = (
        Path(run_dir).resolve()
        / "full_evaluation"
        / f"step_{step}"
        / "manifest.json"
    )
    if not path.exists():
        return prepare_model(run_dir, step)
    return json.loads(path.read_text())


def model_status_valid(path, manifest, output):
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    return (
        status["version"] == VERSION
        and status["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        and (status["num_points"] == 0 or output.exists())
    )


def dataset_geometry(dataset):
    return torch.tensor(
        [
            (
                *dataset.chips[record.chip_idx].target_xy_m(record.row_idx),
                dataset.chips[record.chip_idx].pixel_size_m,
            )
            for record in dataset.windows
        ],
        dtype=torch.float64,
    )


def empty_dataset_error(exc, split):
    return str(exc).startswith(f"No '{split}' sequence windows found")


def score_model_study(run_dir, step=None, study_id=None):
    manifest = (
        prepare_model(run_dir, step)
        if step is None
        else load_model_manifest(run_dir, step)
    )
    study_id = selected_study(study_id, manifest["studies"])
    output_dir = (
        Path(manifest["run_dir"])
        / "full_evaluation"
        / f"step_{manifest['step']}"
    )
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

    _, checkpoint = load_evaluation_checkpoint(Path(manifest["checkpoint"]))
    config = dict(checkpoint["config"])
    config["run_dir"] = manifest["run_dir"]
    config["studies"] = [study_id]
    args = argparse.Namespace(**config)
    args.alphaearth_gpu_cache = getattr(args, "alphaearth_gpu_cache", False)
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    device = torch.device("cuda")
    model = None
    alphaearth_cache = None

    for split in SPLITS:
        if model_status_valid(statuses[split], manifest, outputs[split]):
            continue
        try:
            dataset = load_dataset(args, taxonomy, split, [args.train_split, split])
        except ValueError as exc:
            if not empty_dataset_error(exc, split):
                raise
            write_json(
                statuses[split],
                {
                    "version": VERSION,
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
            model = build_model(dataset, taxonomy, args, device)
            restore_checkpoint(checkpoint, model)
            model.eval()

        geometry = dataset_geometry(dataset)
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
        loader = DataLoader(dataset, **loader_kwargs)
        point_ids = []
        total = 0.0
        count = 0
        with atomic_csv(outputs[split], SCORE_FIELDS) as writer, torch.no_grad():
            for batch in loader:
                n = int(batch["real_mask"].shape[0])
                if alphaearth_cache is not None:
                    batch = alphaearth_cache.materialize(batch)
                out = forward_batch(
                    model, batch, device, use_amp=True, loss_last_n=1
                )
                logits = out["next_step_logits"][out["loss_mask"]]
                probs = torch.softmax(logits.double(), dim=-1).reshape(n, *OUTPUT_HW)
                batch_geometry = geometry[count : count + n].to(device)
                scores = (
                    grid_energy_scores(
                        probs, batch_geometry[:, :2], batch_geometry[:, 2]
                    )
                    .cpu()
                    .tolist()
                )
                for current_study, point_id, score in zip(
                    batch["study_id"], batch["point_id_start"].tolist(), scores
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


def aggregate_model(run_dir, step):
    manifest = load_model_manifest(run_dir, step)
    run_dir = Path(manifest["run_dir"])
    output_dir = run_dir / "full_evaluation" / f"step_{step}"
    _, _, source_key, _ = baseline_context(manifest["timescale"])
    baseline_dir = find_baseline_result(manifest["timescale"], source_key)
    if baseline_dir is None:
        raise FileNotFoundError(
            f"full baselines are not complete for {manifest['timescale']}"
        )
    baseline_summary = json.loads((baseline_dir / "summary.json").read_text())
    study_rows = []
    result = {
        "version": VERSION,
        "run_dir": str(run_dir),
        "step": step,
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "timescale": manifest["timescale"],
        "metric": METRIC,
        "mean_loss": manifest["mean_loss"],
        "baseline_cohort_sha256": baseline_summary["cohort_sha256"],
        "baseline_result_sha256": baseline_summary["result_sha256"],
        "splits": {},
    }

    for split in SPLITS:
        full_rows = []
        common_rows = []
        method_ratios = {MODEL_METHOD: [], **{method: [] for method in BASELINES}}
        zero_nomove_studies = []
        for study_id in sorted(manifest["studies"]):
            status_path = output_dir / split / f"{study_id}.json"
            if not status_path.exists():
                raise FileNotFoundError(f"missing model status: {status_path}")
            status = json.loads(status_path.read_text())
            if status["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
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

            baseline_status_path = baseline_dir / "status" / split / f"{study_id}.json"
            baseline_status = json.loads(baseline_status_path.read_text())
            if baseline_status["num_points"] == 0:
                continue
            baseline_scores = {
                method: read_scores(
                    baseline_dir / split / method / f"{study_id}.csv.gz", study_id
                )
                for method in BASELINES
            }
            common_ids = set(baseline_scores["baseline_nomove"])
            if any(set(scores) != common_ids for scores in baseline_scores.values()):
                raise ValueError(f"baseline identity mismatch: {split} {study_id}")
            common_ids &= set(model_scores)
            means = {
                MODEL_METHOD: sum(model_scores[point_id] for point_id in common_ids)
                / len(common_ids),
                **{
                    method: sum(scores.values()) / len(scores)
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
    log_full_evaluation_result(
        config, result, output_dir / "wandb.lock"
    )
    print(json.dumps(result, indent=2))
    return result


def main():
    args = parse_args()
    if args.command == "baseline-study":
        score_baseline_study(args.timescale, args.study_id)
    elif args.command == "baseline-aggregate":
        aggregate_baselines(args.timescale)
    elif args.command == "model-study":
        score_model_study(args.run_dir, args.step, args.study_id)
    else:
        aggregate_model(args.run_dir, args.step)


if __name__ == "__main__":
    main()
