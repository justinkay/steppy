from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from movebench.geometry import LOCAL_GEOMETRY
from torch.utils.data import DataLoader, Subset

from step_lvm import defaults
from step_lvm.alphaearth import AlphaEarthGPUCache
from step_lvm.data import (
    collate_aligned_horizon_sequences,
    collate_step_sequences,
    load_aligned_dataset,
    load_dataset,
)
from step_lvm.metrics import grid_energy_scores
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import (
    aligned_horizon_view,
    build_model,
    configured_timescales,
    forward_aligned_batch,
    forward_batch,
    load_checkpoint,
    replace_hardlink,
    restore_checkpoint,
    timescale_args,
    write_json,
)
from step_lvm.wandb_logging import (
    collect_validation_previews,
    log_validation_result,
)

VALIDATION_MANIFEST = (
    Path(__file__).resolve().parent
    / "manifests"
    / defaults.VALIDATION_MANIFEST
)


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a Step-LVM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args()


def load_validation_manifest(num_samples, path=VALIDATION_MANIFEST):
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if (
        manifest.get("version") != 4
        or manifest.get("geometry") != LOCAL_GEOMETRY
    ):
        raise ValueError("unsupported validation manifest geometry")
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
            encoded = json.dumps(identities, separators=(",", ":")).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            if (
                len(identities) != manifest_samples
                or len(set(identities)) != manifest_samples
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
    return Subset(dataset, indices)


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
    base_args = argparse.Namespace(**config)
    manifest = None
    manifest_sha256 = None
    if not base_args.smoke:
        manifest_path = VALIDATION_MANIFEST.parent / config["validation_manifest"]
        manifest, manifest_sha256 = load_validation_manifest(
            base_args.val_examples, manifest_path
        )
    step = int(checkpoint["step"])
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    timescales = configured_timescales(base_args)
    unified = bool(getattr(base_args, "timescales", None))
    aligned = bool(getattr(base_args, "aligned_horizons", False))
    device = torch.device("cuda")
    model = None
    alphaearth_cache = None
    timescale_results = {}
    all_previews = {}

    for timescale in timescales:
        args = timescale_args(base_args, timescale)
        losses = {}
        energy_scores_m = {}
        baseline_energy_scores_m = {}
        num_examples = {}
        previews = {}

        for split in args.validation_splits:
            context_splits = [args.train_split, split]
            dataset = (
                load_aligned_dataset(
                    base_args,
                    taxonomy,
                    split,
                    context_splits,
                    reference_horizon=timescale,
                    all_endpoints=False,
                )
                if aligned
                else load_dataset(args, taxonomy, split, context_splits)
            )
            output_hw = dataset.output_hw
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
                model = build_model(dataset, taxonomy, base_args, device)
                restore_checkpoint(checkpoint, model)
                del checkpoint
                model.eval()
            if manifest is not None:
                samples = manifest["timescales"][timescale][split]["samples"]
                dataset = fixed_validation_subset(dataset, samples)
                baseline_energy_scores_m[split] = {
                    baseline: sum(
                        sample["energy_score_m"][baseline] for sample in samples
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
                "batch_size": getattr(args, "validation_batch_size", None)
                or args.batch_size,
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
            total_loss = 0.0
            total_energy = 0.0
            total_examples = 0
            split_previews = []
            with torch.no_grad():
                for batch in loader:
                    if aligned:
                        out = forward_aligned_batch(
                            model, batch, device, use_amp=True, loss_last_n=1
                        )
                        eval_batch, eval_out = aligned_horizon_view(
                            batch, out, timescale
                        )
                    else:
                        if alphaearth_cache is not None:
                            batch = alphaearth_cache.materialize(batch)
                        eval_batch = batch
                        eval_out = forward_batch(
                            model, batch, device, use_amp=True, loss_last_n=1
                        )
                    n = int(eval_batch["real_mask"].shape[0])
                    total_loss += float(eval_out["loss"].detach().cpu()) * n
                    if manifest is not None:
                        logits = eval_out["next_step_logits"][
                            eval_out["loss_mask"]
                        ]
                        probs = torch.softmax(logits.double(), dim=-1).reshape(
                            n, *output_hw
                        )
                        total_energy += float(
                            grid_energy_scores(
                                probs,
                                eval_batch["target_xy_m"].to(device),
                                eval_batch["scale_features"]
                                .exp()
                                .squeeze(-1)
                                .to(device),
                            )
                            .sum()
                            .cpu()
                        )
                    total_examples += n
                    if config.get("wandb_project") and (
                        "x" in eval_batch or args.decoder == "movement"
                    ):
                        collect_validation_previews(
                            split_previews,
                            eval_batch,
                            eval_out,
                            model.decoder,
                        )
            losses[split] = total_loss / max(total_examples, 1)
            if manifest is not None:
                energy_scores_m[split] = total_energy / total_examples
            previews[split] = split_previews
            del loader, dataset

        timescale_result = {
            "losses": losses,
            "mean_loss": sum(losses.values()) / len(losses),
            "num_examples": num_examples,
        }
        if manifest is not None:
            timescale_result.update(
                {
                    "energy_scores_m": energy_scores_m,
                    "mean_energy_score_m": sum(energy_scores_m.values())
                    / len(energy_scores_m),
                    "baseline_energy_scores_m": baseline_energy_scores_m,
                }
            )
        timescale_results[timescale] = timescale_result
        all_previews[timescale] = previews

    if unified:
        result = {
            "step": step,
            "geometry": LOCAL_GEOMETRY,
            "timescales": timescale_results,
            "mean_loss": sum(
                section["mean_loss"] for section in timescale_results.values()
            )
            / len(timescale_results),
        }
        previews = all_previews
    else:
        timescale = timescales[0]
        result = {
            "step": step,
            "geometry": LOCAL_GEOMETRY,
            **timescale_results[timescale],
        }
        previews = all_previews[timescale]
    if manifest is not None:
        result["validation_manifest_sha256"] = manifest_sha256

    write_json(validation_dir / f"step_{step}.json", result)
    update_best(validation_dir, checkpoints_dir)
    log_validation_result(config, result, validation_dir / "wandb.lock", previews)
    print(result)


if __name__ == "__main__":
    main()
