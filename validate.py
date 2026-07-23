from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from step_lvm.data import (
    collate_step_sequences,
    load_dataset,
)
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import (
    build_model_parts,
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
    step = int(checkpoint["step"])
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    device = torch.device("cuda")
    parts = None
    losses = {}
    num_examples = {}
    previews = {}

    for split in args.validation_splits:
        context_splits = [args.train_split, split]
        dataset = load_dataset(args, taxonomy, split, context_splits)
        if parts is None:
            parts = build_model_parts(dataset, taxonomy, args, device)
            restore_checkpoint(checkpoint, parts)
            del checkpoint
            parts.eval()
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
        total_loss = 0.0
        total_examples = 0
        split_previews = []
        with torch.no_grad():
            for batch in loader:
                n = int(batch["real_mask"].shape[0])
                out = forward_batch(
                    parts, batch, device, use_amp=True, loss_final_only=True
                )
                total_loss += float(out["loss"].detach().cpu()) * n
                total_examples += n
                if config.get("wandb_project") and "x" in batch:
                    collect_validation_previews(split_previews, batch, out)
        losses[split] = total_loss / max(total_examples, 1)
        previews[split] = split_previews
        del loader, dataset

    result = {
        "step": step,
        "losses": losses,
        "mean_loss": sum(losses.values()) / len(losses),
        "num_examples": num_examples,
    }
    write_json(validation_dir / f"step_{step}.json", result)
    update_best(validation_dir, checkpoints_dir)
    log_validation_result(
        config, result, validation_dir / "wandb.lock", previews
    )
    print(result)


if __name__ == "__main__":
    main()
