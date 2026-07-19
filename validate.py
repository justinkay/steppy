from __future__ import annotations

import argparse
import fcntl
import json
from itertools import chain
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from step_lvm.data import (
    cached_dataset,
    collate_step_sequences,
    dataset_cache_key,
    make_dataset,
)
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import (
    CHECKPOINT_VERSION,
    build_model_parts,
    evaluate,
    replace_hardlink,
    restore_checkpoint,
    write_json,
)
from step_lvm.wandb_logging import log_validation_result


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a Step-LVM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args()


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
    checkpoint_path = cli_args.checkpoint.resolve()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint format: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("validation requires CUDA")

    run_dir = checkpoint_path.parent.parent
    checkpoints_dir = run_dir / "checkpoints"
    validation_dir = run_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    config = dict(checkpoint["config"])
    config["run_dir"] = str(run_dir)
    args = argparse.Namespace(**config)
    step = int(checkpoint["step"])
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    device = torch.device("cuda")
    parts = None
    losses = {}
    num_examples = {}

    for split in args.validation_splits:
        context_splits = [args.train_split, split]
        dataset = cached_dataset(
            args.dataset_cache_dir,
            dataset_cache_key(args, taxonomy, split, context_splits),
            lambda split=split, context_splits=context_splits: make_dataset(
                args, taxonomy, split, context_splits
            ),
        )
        if args.val_examples:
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
        iterator = iter(loader)
        first_batch = next(iterator)
        if parts is None:
            parts = build_model_parts(
                first_batch,
                taxonomy,
                device,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                mlp_ratio=args.mlp_ratio,
                dropout=args.dropout,
                image_stem=args.image_stem,
                vit_patch_size=args.vit_patch_size,
                max_timesteps=args.sequence_len,
            )
            restore_checkpoint(checkpoint, parts)
            del checkpoint
        losses[split] = evaluate(
            parts,
            chain([first_batch], iterator),
            device,
            use_amp=True,
        )
        del iterator, loader, dataset

    result = {
        "step": step,
        "losses": losses,
        "mean_loss": sum(losses.values()) / len(losses),
        "num_examples": num_examples,
    }
    write_json(validation_dir / f"step_{step}.json", result)
    update_best(validation_dir, checkpoints_dir)
    log_validation_result(config, result, validation_dir / "wandb.lock")
    print(result)


if __name__ == "__main__":
    main()
