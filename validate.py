from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from movebench.geometry import LOCAL_GEOMETRY
from torch.utils.data import DataLoader, Subset

from steppy import defaults
from steppy.data import (
    collate_aligned_horizon_sequences,
    collate_step_sequences,
    load_aligned_dataset,
    load_dataset,
)
from steppy.metrics import grid_energy_scores
from steppy.taxonomy import TaxonomyVocabulary
from steppy.training import (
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
from steppy.wandb_logging import (
    collect_validation_previews,
    log_validation_result,
)

VALIDATION_MANIFEST = (
    Path(__file__).resolve().parent
    / "manifests"
    / defaults.VALIDATION_MANIFEST
)


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a Steppy checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args()


def load_validation_manifest(num_samples, path=VALIDATION_MANIFEST):
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if (
        manifest.get("version") not in (5, 6)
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
            sample_counts = Counter(study_id for study_id, _ in identities)
            studies = section["studies"]
            encoded = json.dumps(identities, separators=(",", ":")).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            valid_studies = (
                len(studies) == section["eligible_study_count"]
                and set(sample_counts) == set(studies)
                and sum(
                    study["eligible_count"] for study in studies.values()
                )
                == section["eligible_count"]
                and all(
                    study["sample_count"] == sample_counts[study_id]
                    and math.isfinite(study["baseline_nomove_mean_energy_m"])
                    and study["baseline_nomove_mean_energy_m"] > 0
                    for study_id, study in studies.items()
                )
            )
            if (
                len(identities) != manifest_samples
                or len(set(identities)) != manifest_samples
                or digest != section["selection_sha256"]
                or not valid_studies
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
            dataset.meta[record.meta_idx]["study_id"],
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


def study_macro_metrics(loss_sums, energy_sums, counts, studies):
    study_ids = sorted(counts)
    mean_losses = [loss_sums[study_id] / counts[study_id] for study_id in study_ids]
    mean_energies = [
        energy_sums[study_id] / counts[study_id] for study_id in study_ids
    ]
    return (
        sum(mean_losses) / len(mean_losses),
        sum(
            energy
            / studies[study_id]["baseline_nomove_mean_energy_m"]
            for study_id, energy in zip(study_ids, mean_energies)
        )
        / len(study_ids),
    )


def update_best(validation_dir, checkpoints_dir):
    with (validation_dir / "best.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = [
            json.loads(path.read_text())
            for path in validation_dir.glob("step_*.json")
        ]
        ema_results = [
            result for result in results if result.get("model_weights") == "ema"
        ]
        candidates = ema_results or results
        best = min(
            candidates,
            key=lambda result: (
                result.get(
                    "mean_normalized_study_macro_energy",
                    result["mean_loss"],
                ),
                result["step"],
            ),
        )
        best_checkpoint = checkpoints_dir / f"step_{best['step']}.pt"
        replace_hardlink(best_checkpoint, checkpoints_dir / "best.pt")
        last_checkpoint = checkpoints_dir / "last.pt"
        for result in results:
            checkpoint = checkpoints_dir / f"step_{result['step']}.pt"
            if not checkpoint.exists() or checkpoint == best_checkpoint:
                continue
            if last_checkpoint.exists() and checkpoint.samefile(last_checkpoint):
                continue
            checkpoint.unlink()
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
    model_weights = "ema" if "ema_model" in checkpoint else "raw"
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    timescales = configured_timescales(base_args)
    unified = bool(getattr(base_args, "timescales", None))
    aligned = bool(getattr(base_args, "aligned_horizons", False))
    device = torch.device("cuda")
    model = None
    timescale_results = {}
    all_previews = {}

    for timescale in timescales:
        args = timescale_args(base_args, timescale)
        losses = {}
        study_macro_losses = {}
        energy_scores_m = {}
        normalized_study_macro_energy_scores = {}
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
            if model is None:
                model = build_model(dataset, taxonomy, base_args, device)
                restore_checkpoint(checkpoint, model, use_ema=True)
                del checkpoint
                model.eval()
            if manifest is not None:
                manifest_section = manifest["timescales"][timescale][split]
                samples = manifest_section["samples"]
                dataset = fixed_validation_subset(dataset, samples)
                baseline_energy_scores_m[split] = {
                    baseline: sum(
                        sample["energy_score_m"][baseline] for sample in samples
                    )
                    / len(samples)
                    for baseline in manifest["baselines"]
                    if all(
                        baseline in sample["energy_score_m"] for sample in samples
                    )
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
            study_loss_sums = defaultdict(float)
            study_energy_sums = defaultdict(float)
            study_counts = Counter()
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
                        eval_batch = batch
                        eval_out = forward_batch(
                            model, batch, device, use_amp=True, loss_last_n=1
                        )
                    n = int(eval_batch["real_mask"].shape[0])
                    total_loss += float(eval_out["loss"].detach().cpu()) * n
                    logits = eval_out["next_step_logits"][eval_out["loss_mask"]]
                    targets = eval_batch["target_loc_rowmajor"].to(device)[
                        eval_out["loss_mask"]
                    ]
                    example_losses = -torch.log_softmax(
                        logits.double(), dim=-1
                    ).gather(1, targets[:, None]).squeeze(1)
                    for study_id, loss in zip(
                        eval_batch["study_id"], example_losses.tolist()
                    ):
                        study_loss_sums[study_id] += loss
                        study_counts[study_id] += 1
                    if manifest is not None:
                        probs = torch.softmax(logits.double(), dim=-1).reshape(
                            n, *output_hw
                        )
                        example_energies = grid_energy_scores(
                            probs,
                            eval_batch["target_xy_m"].to(device),
                            eval_batch["scale_features"]
                            .exp()
                            .squeeze(-1)
                            .to(device),
                        )
                        total_energy += float(example_energies.sum().cpu())
                        for study_id, energy in zip(
                            eval_batch["study_id"], example_energies.tolist()
                        ):
                            study_energy_sums[study_id] += energy
                    total_examples += n
                    if (
                        config.get("wandb_visualizations")
                        and config.get("wandb_project")
                        and args.decoder == "movement"
                    ):
                        collect_validation_previews(
                            split_previews,
                            eval_batch,
                            eval_out,
                            model.decoder,
                        )
            losses[split] = total_loss / max(total_examples, 1)
            if manifest is not None:
                (
                    study_macro_losses[split],
                    normalized_study_macro_energy_scores[split],
                ) = study_macro_metrics(
                    study_loss_sums,
                    study_energy_sums,
                    study_counts,
                    manifest_section["studies"],
                )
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
                    "study_macro_losses": study_macro_losses,
                    "mean_study_macro_loss": sum(study_macro_losses.values())
                    / len(study_macro_losses),
                    "energy_scores_m": energy_scores_m,
                    "mean_energy_score_m": sum(energy_scores_m.values())
                    / len(energy_scores_m),
                    "normalized_study_macro_energy_scores": (
                        normalized_study_macro_energy_scores
                    ),
                    "mean_normalized_study_macro_energy": sum(
                        normalized_study_macro_energy_scores.values()
                    )
                    / len(normalized_study_macro_energy_scores),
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
        if manifest is not None:
            result.update(
                {
                    "mean_study_macro_loss": sum(
                        section["mean_study_macro_loss"]
                        for section in timescale_results.values()
                    )
                    / len(timescale_results),
                    "mean_normalized_study_macro_energy": sum(
                        section["mean_normalized_study_macro_energy"]
                        for section in timescale_results.values()
                    )
                    / len(timescale_results),
                }
            )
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
    result["model_weights"] = model_weights

    write_json(validation_dir / f"step_{step}.json", result)
    update_best(validation_dir, checkpoints_dir)
    log_validation_result(config, result, validation_dir / "wandb.lock", previews)
    print(result)


if __name__ == "__main__":
    main()
