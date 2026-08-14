from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from step_lvm.alphaearth import AlphaEarthGPUCache
from step_lvm.data import (
    collate_step_sequences,
    load_dataset,
)
from step_lvm.defaults import OUTPUT_HW
from step_lvm.metrics import grid_energy_scores
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import (
    build_model,
    forward_batch,
    load_checkpoint,
    replace_hardlink,
    restore_checkpoint,
    write_json,
)
from step_lvm.wandb_logging import (
    collect_validation_previews,
    log_validation_result,
)

VALIDATION_MANIFEST = (
    Path(__file__).resolve().parent / "manifests/fixed_validation.json"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a Step-LVM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args()


def load_validation_manifest(num_samples, path=VALIDATION_MANIFEST):
    payload = path.read_bytes()
    manifest = json.loads(payload)
    manifest_samples = manifest["num_samples_per_split"]
    if manifest_samples != num_samples:
        raise ValueError(
            f"validation manifest has {manifest_samples} samples per split, "
            f"but checkpoint requests {num_samples}"
        )
    for timescale, splits in manifest["timescales"].items():
        for split, section in splits.items():
            identities = [
                (sample["study_id"], sample["point_id_start"])
                for sample in section["samples"]
            ]
            skipped = [
                (sample["study_id"], sample["point_id_start"])
                for sample in section.get("skipped_samples", [])
            ]
            encoded = json.dumps(identities, separators=(",", ":")).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            if (
                len(identities) + len(skipped) != manifest_samples
                or len(set((*identities, *skipped))) != manifest_samples
                or digest != section["selection_sha256"]
            ):
                raise ValueError(
                    f"validation manifest selection is invalid: {timescale} {split}"
                )
    return manifest, hashlib.sha256(payload).hexdigest()


def fixed_validation_subset(dataset, samples):
    requested = {
        (sample["study_id"], sample["point_id_start"]) for sample in samples
    }
    found = {}
    for index, record in enumerate(dataset.windows):
        key = (
            dataset.meta[record.chip_idx]["study_id"],
            record.point_id_start,
        )
        if key in requested:
            found[key] = (index, record)
            if len(found) == len(requested):
                break

    indices = []
    target_geometry = []
    for sample in samples:
        key = (sample["study_id"], sample["point_id_start"])
        if key not in found:
            raise ValueError(f"validation sample is missing from dataset: {key}")
        index, record = found[key]
        expected = (
            sample["point_id_end"],
            sample["timestamp_ns"],
            sample["timestamp_end_ns"],
        )
        actual = (
            record.point_id_end,
            record.timestamp_ns,
            record.timestamp_end_ns,
        )
        if actual != expected:
            raise ValueError(f"validation sample metadata changed: {key}")
        indices.append(index)
        chip = dataset.chips[record.chip_idx]
        target_geometry.append(
            (*chip.target_xy_m(record.row_idx), chip.pixel_size_m)
        )
    return (
        Subset(dataset, indices),
        torch.tensor(target_geometry, dtype=torch.float64),
    )


def update_best(validation_dir, checkpoints_dir):
    with (validation_dir / "best.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = [
            json.loads(path.read_text())
            for path in validation_dir.glob("step_*.json")
        ]
        best = min(results, key=lambda result: (result["mean_loss"], result["step"]))
        replace_hardlink(
            checkpoints_dir / f"step_{best['step']}.pt",
            checkpoints_dir / "best.pt",
        )
    return best


def main():
    cli_args = parse_args()
    checkpoint_path, checkpoint = load_checkpoint(cli_args.checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("validation requires CUDA")

    run_dir = checkpoint_path.parent.parent
    checkpoints_dir = run_dir / "checkpoints"
    validation_dir = run_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    config = dict(checkpoint["config"])
    config["run_dir"] = str(run_dir)
    args = argparse.Namespace(**config)
    args.alphaearth_gpu_cache = getattr(args, "alphaearth_gpu_cache", False)
    manifest = None
    manifest_sha256 = None
    if not args.smoke:
        manifest_path = VALIDATION_MANIFEST.parent / config.get(
            "validation_manifest", VALIDATION_MANIFEST.name
        )
        manifest, manifest_sha256 = load_validation_manifest(
            args.val_examples, manifest_path
        )
    step = int(checkpoint["step"])
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    device = torch.device("cuda")
    model = None
    alphaearth_cache = None
    losses = {}
    energy_scores_m = {}
    baseline_energy_scores_m = {}
    num_examples = {}
    previews = {}

    for split in args.validation_splits:
        context_splits = [args.train_split, split]
        dataset = load_dataset(args, taxonomy, split, context_splits)
        if args.alphaearth_gpu_cache:
            if alphaearth_cache is None:
                alphaearth_cache = AlphaEarthGPUCache(
                    dataset.alphaearth_catalog, device, load_workers=16
                )
            elif dataset.alphaearth_catalog != alphaearth_cache.catalog:
                raise ValueError(
                    "AlphaEarth catalogs differ between validation splits"
                )
        if model is None:
            model = build_model(dataset, taxonomy, args, device)
            restore_checkpoint(checkpoint, model)
            del checkpoint
            model.eval()
        target_geometry = None
        if manifest is not None:
            samples = (
                manifest["timescales"][args.timescale][split]["samples"]
            )
            dataset, target_geometry = fixed_validation_subset(dataset, samples)
            baseline_energy_scores_m[split] = {
                baseline: sum(
                    sample["energy_score_m"][baseline]
                    for sample in samples
                )
                / len(samples)
                for baseline in manifest["baselines"]
            }
        elif args.val_examples:
            generator = torch.Generator().manual_seed(0)
            count = min(args.val_examples, len(dataset))
            indices = torch.randperm(len(dataset), generator=generator)[:count]
            dataset = Subset(dataset, indices.tolist())
        num_examples[split] = len(dataset)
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
        total_loss = 0.0
        total_energy = 0.0
        total_examples = 0
        split_previews = []
        with torch.no_grad():
            for batch in loader:
                n = int(batch["real_mask"].shape[0])
                if alphaearth_cache is not None:
                    batch = alphaearth_cache.materialize(batch)
                out = forward_batch(
                    model, batch, device, use_amp=True, loss_last_n=1
                )
                total_loss += float(out["loss"].detach().cpu()) * n
                if target_geometry is not None:
                    logits = out["next_step_logits"][out["loss_mask"]]
                    probs = torch.softmax(logits.double(), dim=-1).reshape(
                        n, *OUTPUT_HW
                    )
                    geometry = target_geometry[
                        total_examples : total_examples + n
                    ].to(device)
                    total_energy += float(
                        grid_energy_scores(probs, geometry[:, :2], geometry[:, 2])
                        .sum()
                        .cpu()
                    )
                total_examples += n
                if config.get("wandb_project") and (
                    "x" in batch or args.decoder == "movement"
                ):
                    collect_validation_previews(
                        split_previews, batch, out, model.decoder
                    )
        losses[split] = total_loss / max(total_examples, 1)
        if target_geometry is not None:
            energy_scores_m[split] = total_energy / total_examples
        previews[split] = split_previews
        del loader, dataset

    result = {
        "step": step,
        "losses": losses,
        "mean_loss": sum(losses.values()) / len(losses),
        "num_examples": num_examples,
    }
    if manifest is not None:
        result.update(
            {
                "energy_scores_m": energy_scores_m,
                "mean_energy_score_m": sum(energy_scores_m.values())
                / len(energy_scores_m),
                "baseline_energy_scores_m": baseline_energy_scores_m,
                "validation_manifest_sha256": manifest_sha256,
            }
        )
    write_json(validation_dir / f"step_{step}.json", result)
    update_best(validation_dir, checkpoints_dir)
    log_validation_result(
        config, result, validation_dir / "wandb.lock", previews
    )
    print(result)


if __name__ == "__main__":
    main()
