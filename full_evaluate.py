"""Pin the selected EMA, score study shards, and reject incomplete benchmark results."""

import argparse
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path

import torch

from steppy.artifacts import (
    WEIGHTS_FORMAT,
    atomic_file,
    identity_hash,
    reference_manifest,
    replace_link,
    save_torch,
    sha256,
    write_json,
)
from steppy.compiled_data import CompiledDataset, CompiledDatasetManifest
from steppy.config import ROOT, load_config
from steppy.data import EvaluationCases
from steppy.evaluation import load_evaluation_model, score_dataset, study_macro
from steppy.taxonomy import TaxonomyVocabulary
from steppy.training import load_resume
from steppy.validation import select_best
from steppy.wandb_logging import log_evaluation, start_logging

MANIFEST_FORMAT = "steppy.full-evaluation.v1"


def validate_normalizers(normalizers, dataset_sha, geometry, study_order):
    if (
        normalizers["format"] != "steppy.full-normalizers.v1"
        or normalizers["evaluation_dataset_sha256"] != dataset_sha
        or normalizers["geometry"] != geometry
        or normalizers["target_time_tolerance_factor"] != 2.0
    ):
        raise ValueError("normalizer cohort or geometry mismatch")
    reference = reference_manifest()
    if set(normalizers["groups"]) != set(reference["groups"]):
        raise ValueError("normalizer horizons changed")
    for horizon, splits in normalizers["groups"].items():
        if set(splits) != set(reference["groups"][horizon]):
            raise ValueError("normalizer splits changed")
        for split, studies in splits.items():
            if set(studies) != set(study_order):
                raise ValueError("normalizer studies changed")
            for record in studies.values():
                if type(record["count"]) is not int or record["count"] < 0:
                    raise ValueError("invalid normalizer count")
                if record["count"] and (
                    not math.isfinite(record["baseline_nomove_mean_energy_m"])
                    or record["baseline_nomove_mean_energy_m"] <= 0
                ):
                    raise ValueError("nonpositive normalizer")
            expected = reference["groups"][horizon][split]
            if (
                sum(r["count"] for r in studies.values()) != expected["count"]
                or sum(bool(r["count"]) for r in studies.values())
                != expected["studies"]
            ):
                raise ValueError("normalizer reference coverage changed")


def prepare(run_dir=None, *, weights=None, output_dir=None):
    if run_dir is not None:
        run_dir = Path(run_dir).resolve()
        last, _ = load_resume(run_dir / "checkpoints/last.pt")
        if last["step"] != last["config"]["training"]["max_steps"]:
            raise RuntimeError(
                "training has not completed its configured update budget"
            )
        config = last["config"]
        del last
        selection = select_best(run_dir, config, final=True)
        source = run_dir / "checkpoints/best.pt"
        if sha256(source) != selection["checkpoint_sha256"]:
            raise ValueError("best checkpoint changed after selection")
        checkpoint, _ = load_resume(source)
        if checkpoint["step"] != selection["step"]:
            raise ValueError("best checkpoint step mismatch")
        payload = {
            "format": WEIGHTS_FORMAT,
            "model": checkpoint["ema"],
            "config": config,
            "taxonomy": checkpoint["taxonomy"],
            "identities": checkpoint["identities"],
            "step": checkpoint["step"],
            "model_weights": "ema",
            "source_checkpoint_sha256": selection["checkpoint_sha256"],
            "selection": selection,
            "provenance": {
                **checkpoint["provenance"],
                "kind": "native-run",
                "run_identity": checkpoint["run_identity"],
            },
        }
        output_dir = Path(
            output_dir or run_dir / "full_evaluation" / f"step_{selection['step']}"
        ).resolve()
    else:
        source = None
        weights = Path(weights).resolve()
        payload = torch.load(weights, map_location="cpu", weights_only=False)
        reference = reference_manifest()
        if (
            payload.get("format") != WEIGHTS_FORMAT
            or payload["provenance"]["kind"] != "reference-import"
            or payload["source_checkpoint_sha256"] != reference["sha256"]["checkpoint"]
            or payload["step"] != reference["selected_step"]
            or payload["model_weights"] != "ema"
        ):
            raise ValueError(
                "explicit imported evaluation requires verified reference EMA weights"
            )
        output_dir = Path(
            output_dir or weights.parent / "reference-evaluation"
        ).resolve()
        config = payload["config"]
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest, _ = read_manifest(manifest_path)
        if manifest["source_checkpoint_sha256"] != payload["source_checkpoint_sha256"]:
            raise ValueError(
                "evaluation directory is already pinned to another checkpoint"
            )
        return manifest_path
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = CompiledDatasetManifest.load(config["data"]["evaluation_dataset"])
    if dataset.manifest_sha256 != payload["identities"]["evaluation_dataset"]:
        raise ValueError("evaluation dataset identity changed")
    normalizers_path = Path(config["evaluation"]["full_normalizers"])
    normalizers = json.loads(normalizers_path.read_text())
    validate_normalizers(
        normalizers,
        dataset.manifest_sha256,
        payload["identities"]["geometry"],
        dataset.study_order,
    )
    pinned_weights = output_dir / "weights.pt"
    if pinned_weights.exists():
        raise FileExistsError(
            "incomplete preparation has an existing immutable weights file; use a new output directory"
        )
    if source is None:
        replace_link(weights, pinned_weights)
    else:
        replace_link(source, output_dir / "selected-checkpoint.pt")
        save_torch(pinned_weights, payload)
    pinned_normalizers = output_dir / "normalizers.json"
    with atomic_file(pinned_normalizers) as handle:
        handle.write(normalizers_path.read_bytes())
    manifest = {
        "format": MANIFEST_FORMAT,
        "step": payload["step"],
        "model_weights": "ema",
        "source_checkpoint_sha256": payload["source_checkpoint_sha256"],
        "weights": str(pinned_weights),
        "weights_sha256": sha256(pinned_weights),
        "normalizers": str(pinned_normalizers),
        "normalizers_sha256": sha256(pinned_normalizers),
        "evaluation_dataset": str(dataset.root.resolve()),
        "evaluation_dataset_sha256": dataset.manifest_sha256,
        "geometry": payload["identities"]["geometry"],
        "target_time_tolerance_factor": 2.0,
        "study_order": list(dataset.study_order),
        "study_manifests": {
            name: dataset.studies[name]["manifest_sha256"]
            for name in dataset.study_order
        },
        "horizons": config["evaluation"]["horizons"],
        "splits": config["evaluation"]["splits"],
        "selection": payload["selection"],
        "provenance": payload["provenance"],
    }
    write_json(manifest_path, manifest)
    return manifest_path


def read_manifest(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest["format"] != MANIFEST_FORMAT or manifest["model_weights"] != "ema":
        raise ValueError("invalid evaluation manifest")
    for field in ("weights", "normalizers"):
        if sha256(manifest[field]) != manifest[field + "_sha256"]:
            raise ValueError(f"pinned {field} changed")
    dataset = CompiledDatasetManifest.load(manifest["evaluation_dataset"])
    if (
        dataset.manifest_sha256 != manifest["evaluation_dataset_sha256"]
        or list(dataset.study_order) != manifest["study_order"]
        or {
            name: dataset.studies[name]["manifest_sha256"]
            for name in dataset.study_order
        }
        != manifest["study_manifests"]
    ):
        raise ValueError("pinned evaluation dataset changed")
    normalizers = json.loads(Path(manifest["normalizers"]).read_text())
    validate_normalizers(
        normalizers, dataset.manifest_sha256, manifest["geometry"], dataset.study_order
    )
    return manifest, normalizers


def shard_paths(manifest_path, horizon, study, split):
    directory = Path(manifest_path).parent / "shards" / horizon / study
    return directory / f"{split}.csv.gz", directory / f"{split}.json"


def expected_shard(manifest_path, manifest, normalizers, horizon, study, split):
    record = normalizers["groups"][horizon][split][study]
    return {
        "horizon": horizon,
        "split": split,
        "study_id": study,
        "count": record["count"],
        "identity_sha256": record["identity_sha256"],
        "source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
        "weights_sha256": manifest["weights_sha256"],
        "evaluation_dataset_sha256": manifest["evaluation_dataset_sha256"],
        "study_manifest_sha256": manifest["study_manifests"][study],
        "geometry": manifest["geometry"],
        "manifest_sha256": sha256(manifest_path),
        "precision": "cuda-bfloat16-autocast",
        "complete": True,
    }


def read_shard(scores_path, metadata_path, expected):
    metadata = json.loads(Path(metadata_path).read_text())
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"stale or incomplete shard: {metadata_path}")
    if sha256(scores_path) != metadata["scores_sha256"]:
        raise ValueError(f"shard score file changed: {scores_path}")
    with gzip.open(scores_path, "rt", newline="") as handle:
        rows = [
            {
                "study_id": r["study_id"],
                "point_id_start": int(r["point_id_start"]),
                "nll": float(r["nll"]),
                "energy_score_m": float(r["energy_score_m"]),
            }
            for r in csv.DictReader(handle)
        ]
    check_case_set(rows, expected)
    return rows


def check_case_set(rows, expected):
    ids = sorted((r["study_id"], r["point_id_start"]) for r in rows)
    if (
        len(ids) != len(set(ids))
        or len(ids) != expected["count"]
        or identity_hash(ids) != expected["identity_sha256"]
    ):
        raise ValueError("missing, duplicate, or unexpected scored identities")
    if any(
        not math.isfinite(row["nll"]) or not math.isfinite(row["energy_score_m"])
        for row in rows
    ):
        raise ValueError("nonfinite shard score")


def score(manifest_path, horizon, study, *, device, num_workers=None, batch_size=None):
    manifest, normalizers = read_manifest(manifest_path)
    if horizon not in manifest["horizons"] or study not in manifest["study_order"]:
        raise ValueError("unexpected execution shard")
    model = taxonomy = metadata = compiled = None
    for split in manifest["splits"]:
        paths = shard_paths(manifest_path, horizon, study, split)
        expected = expected_shard(
            manifest_path, manifest, normalizers, horizon, study, split
        )
        if paths[1].exists():
            read_shard(*paths, expected)
            continue
        rows = []
        if expected["count"]:
            if device.type != "cuda":
                raise ValueError("benchmark scoring requires CUDA bfloat16 precision")
            if model is None:
                model, taxonomy, metadata = load_evaluation_model(
                    manifest["weights"], device
                )
                if (
                    metadata["source_checkpoint_sha256"]
                    != manifest["source_checkpoint_sha256"]
                    or metadata["step"] != manifest["step"]
                ):
                    raise ValueError(
                        "weights provenance disagrees with pinned manifest"
                    )
                compiled = CompiledDataset(manifest["evaluation_dataset"], taxonomy)
            config = metadata["config"]
            dataset = EvaluationCases(
                compiled,
                horizon,
                split,
                config["data"]["context_length"],
                study_id=study,
            )
            rows = list(
                score_dataset(
                    model,
                    dataset,
                    config,
                    device,
                    num_workers=num_workers,
                    batch_size=batch_size,
                )
            )
        check_case_set(rows, expected)
        with atomic_file(paths[0]) as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=[
                            "study_id",
                            "point_id_start",
                            "nll",
                            "energy_score_m",
                        ],
                    )
                    writer.writeheader()
                    writer.writerows(rows)
        write_json(paths[1], {**expected, "scores_sha256": sha256(paths[0])})
        print(horizon, study, split, len(rows), flush=True)


def aggregate(manifest_path, horizon, *, log=True):
    manifest, normalizers = read_manifest(manifest_path)
    if horizon not in manifest["horizons"]:
        raise ValueError("unexpected horizon")
    expected_metadata = {
        shard_paths(manifest_path, horizon, study, split)[1]
        for study in manifest["study_order"]
        for split in manifest["splits"]
    }
    actual_metadata = set(
        (Path(manifest_path).parent / "shards" / horizon).glob("*/*.json")
    )
    if actual_metadata - expected_metadata:
        raise ValueError("unexpected study/split shards")
    splits = {}
    for split in manifest["splits"]:
        studies = {}
        count = 0
        for study in manifest["study_order"]:
            paths = shard_paths(manifest_path, horizon, study, split)
            if not all(path.exists() for path in paths):
                raise RuntimeError(f"missing required shard: {horizon} {study} {split}")
            rows = read_shard(
                *paths,
                expected_shard(
                    manifest_path, manifest, normalizers, horizon, study, split
                ),
            )
            group = study_macro(rows, normalizers["groups"][horizon][split])
            count += group["count"]
            studies.update(group["studies"])
        splits[split] = {
            "count": count,
            "studies": studies,
            "normalized_study_macro_energy": sum(
                studies[name]["normalized_energy"] for name in sorted(studies)
            )
            / len(studies),
        }
    result = {
        "step": manifest["step"],
        "complete": True,
        "manifest_sha256": sha256(manifest_path),
        "source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
        "weights_sha256": manifest["weights_sha256"],
        "groups": {horizon: splits},
    }
    output = Path(manifest_path).parent / f"aggregate-{horizon}.json"
    write_json(output, result)
    if log:
        weights = torch.load(
            manifest["weights"], map_location="cpu", weights_only=False
        )
        run = start_logging(
            weights["config"],
            "full_evaluation",
            manifest["weights_sha256"][:12] + "-" + horizon,
            output.parent,
            extra={"manifest": manifest},
        )
        log_evaluation(run, result)
        run.finish()
    return result


def assess(manifest_path):
    manifest, _ = read_manifest(manifest_path)
    reference = reference_manifest()
    groups, means, gates = {}, {}, {}
    historical_path = ROOT / "reference_results/historical-study-metrics.json"
    historical = json.loads(historical_path.read_text())
    for horizon in manifest["horizons"]:
        result = json.loads(
            (Path(manifest_path).parent / f"aggregate-{horizon}.json").read_text()
        )
        if (
            result.get("complete") is not True
            or result["manifest_sha256"] != sha256(manifest_path)
            or result["weights_sha256"] != manifest["weights_sha256"]
        ):
            raise ValueError("missing or mismatched aggregate")
        groups[horizon] = result["groups"][horizon]
        for split in manifest["splits"]:
            actual, expected = (
                groups[horizon][split],
                reference["groups"][horizon][split],
            )
            if (
                actual["count"] != expected["count"]
                or len(actual["studies"]) != expected["studies"]
            ):
                raise ValueError("full reference coverage not met")
            gates[f"{horizon}/{split}"] = (
                actual["normalized_study_macro_energy"] <= expected["score"] * 1.02
            )
            previous = historical["groups"][horizon][split]
            if set(actual["studies"]) != set(previous):
                raise ValueError("historical per-study coverage changed")
            for study, metrics in actual["studies"].items():
                old = previous[study]
                if metrics["count"] != old["count"]:
                    raise ValueError("historical study case count changed")
                metrics["historical_mean_energy_m"] = old["mean_energy_m"]
                metrics["historical_normalized_energy"] = old["normalized_energy"]
                metrics["mean_energy_change_m"] = (
                    metrics["mean_energy_m"] - old["mean_energy_m"]
                )
                metrics["normalized_energy_change"] = (
                    metrics["normalized_energy"] - old["normalized_energy"]
                )
                metrics["relative_normalized_energy_change"] = (
                    metrics["normalized_energy_change"] / old["normalized_energy"]
                    if old["normalized_energy"]
                    else None
                )
    for split in manifest["splits"]:
        means[split] = (
            sum(
                groups[h][split]["normalized_study_macro_energy"]
                for h in manifest["horizons"]
            )
            / 4
        )
        gates[split] = (
            means[split] <= reference["acceptance"]["split_reference"][split] * 1.01
        )
    weights = torch.load(manifest["weights"], map_location="cpu", weights_only=False)
    config, preset = weights["config"], load_config(
        "configs/models/raw-gaussian-fourier.yaml"
    )
    training_keys = (
        "seed",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "ema_decay",
        "max_steps",
        "validation_interval",
    )
    data_keys = (
        "context_length",
        "horizon_min_hours",
        "horizon_max_hours",
        "horizon_power",
        "study_sampling_alpha",
        "target_time_tolerance_factor",
    )
    gates["fresh_reference_recipe"] = (
        manifest["provenance"]["kind"] == "native-run"
        and manifest["selection"].get("final") is True
        and config["model"] == preset["model"]
        and all(
            config["training"][key] == preset["training"][key] for key in training_keys
        )
        and all(config["data"][key] == preset["data"][key] for key in data_keys)
    )
    result = {
        "complete": True,
        "passed": all(gates.values()),
        "historical_study_metrics_sha256": sha256(historical_path),
        "gates": gates,
        "split_means": means,
        "manifest_sha256": sha256(manifest_path),
        "source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
        "weights_sha256": manifest["weights_sha256"],
        "groups": groups,
    }
    write_json(Path(manifest_path).parent / "acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("prepare")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run-dir", type=Path)
    inputs.add_argument("--weights", type=Path)
    p.add_argument("--output-dir", type=Path)
    p = sub.add_parser("score")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--horizon", required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--study-id")
    selection.add_argument("--array-task", action="store_true")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--batch-size", type=int)
    for name in ("aggregate", "assess"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", type=Path, required=True)
        if name == "aggregate":
            p.add_argument("--horizon", required=True)
    args = parser.parse_args()
    if args.operation == "prepare":
        print(prepare(args.run_dir, weights=args.weights, output_dir=args.output_dir))
    elif args.operation == "score":
        study = args.study_id
        if args.array_task:
            manifest, _ = read_manifest(args.manifest)
            study = manifest["study_order"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
        if (
            args.num_workers is not None
            and args.num_workers < 0
            or args.batch_size is not None
            and args.batch_size <= 0
        ):
            parser.error("workers must be nonnegative; batch size must be positive")
        score(
            args.manifest,
            args.horizon,
            study,
            device=torch.device("cuda"),
            num_workers=args.num_workers,
            batch_size=args.batch_size,
        )
    elif args.operation == "aggregate":
        print(json.dumps(aggregate(args.manifest, args.horizon), indent=2))
    else:
        print(json.dumps(assess(args.manifest), indent=2))


if __name__ == "__main__":
    main()
