from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from itertools import chain
from pathlib import Path

import torch
import wandb
from torch.utils.data import DataLoader, Subset

from step_lvm import defaults
from step_lvm.data import (
    AllStudyStepSequenceDataset,
    collate_step_sequences,
    resolve_study_selection,
)
from step_lvm.taxonomy import load_taxonomy_vocabulary
from step_lvm.training import (
    append_jsonl,
    build_model_parts,
    evaluate,
    forward_batch,
    load_checkpoint,
    load_checkpoint_taxonomy,
    model_parameters,
    save_checkpoint,
    set_model_mode,
    write_json,
)

SMOKE_STUDY = "Batbayar_26c82518_raw_merged"
DATASET_CACHE_VERSION = 5


def parse_args():
    parser = argparse.ArgumentParser(description="Train Step-LVM.")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--studies", default=defaults.STUDY_SELECTION)
    parser.add_argument("--timescale", default=defaults.TIMESCALE)
    parser.add_argument("--validation-splits", nargs="+", default=list(defaults.VALIDATION_SPLITS))
    parser.add_argument("--taxonomy-csv", type=Path, default=defaults.TAXONOMY_CSV)
    parser.add_argument("--sequence-len", type=int, default=defaults.SEQUENCE_LEN)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=defaults.NUM_WORKERS)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=defaults.PIN_MEMORY)
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=defaults.PERSISTENT_WORKERS,
    )
    parser.add_argument("--prefetch-factor", type=int, default=defaults.PREFETCH_FACTOR)
    parser.add_argument("--epochs", type=int, default=defaults.EPOCHS)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=defaults.LOG_EVERY)
    parser.add_argument("--timing-every", type=int, default=defaults.TIMING_EVERY)
    parser.add_argument("--val-every", type=int, default=defaults.VAL_EVERY)
    parser.add_argument("--save-every", type=int, default=defaults.SAVE_EVERY)
    parser.add_argument("--val-examples", type=int, default=defaults.VAL_EXAMPLES)
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--lr", type=float, default=defaults.LR)
    parser.add_argument("--image-stem", choices=("vit_patch", "vitc"), default=defaults.IMAGE_STEM)
    parser.add_argument("--vit-patch-size", type=int, default=defaults.VIT_PATCH_SIZE)
    parser.add_argument("--n-layers", type=int, default=defaults.N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=defaults.N_HEADS)
    parser.add_argument("--mlp-ratio", type=float, default=defaults.MLP_RATIO)
    parser.add_argument("--dropout", type=float, default=defaults.DROPOUT)
    parser.add_argument("--grad-clip", type=float, default=defaults.GRAD_CLIP)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--wandb-entity", default=defaults.WANDB_ENTITY)
    parser.add_argument("--wandb-project", default=defaults.WANDB_PROJECT)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def config_dict(args, run_dir):
    config = vars(args).copy()
    config["run_dir"] = str(run_dir)
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    return config


def make_loader(dataset, args, *, shuffle):
    kwargs = {
        "batch_size": args.batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
        "collate_fn": collate_step_sequences,
        "pin_memory": args.pin_memory,
    }
    if args.num_workers:
        kwargs["persistent_workers"] = args.persistent_workers
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(dataset, **kwargs)


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def make_dataset(args, taxonomy, split, context_splits):
    return AllStudyStepSequenceDataset(
        studies=args.studies,
        timescale_key=args.timescale,
        split=split,
        context_splits=context_splits,
        sequence_len=args.sequence_len,
        output_hw=defaults.OUTPUT_HW,
        taxonomy=taxonomy,
    )


def dataset_cache_key(args, taxonomy, split, context_splits):
    payload = {
        "version": DATASET_CACHE_VERSION,
        "studies": list(resolve_study_selection(args.studies)),
        "timescale": args.timescale,
        "split": split,
        "context_splits": list(context_splits),
        "sequence_len": args.sequence_len,
        "output_hw": list(defaults.OUTPUT_HW),
        "taxonomy_sha256": taxonomy.csv_sha256,
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def cached_dataset(cache_dir, cache_key, build_fn):
    if cache_dir is None:
        return build_fn()
    path = Path(cache_dir) / f"{cache_key}.pt"
    if path.exists():
        print(f"loading dataset cache: {path}")
        return torch.load(path, weights_only=False)
    dataset = build_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, path)
    print(f"saved dataset cache: {path}")
    return dataset


def main():
    args = parse_args()
    if args.smoke:
        args.studies = SMOKE_STUDY
        args.sequence_len = 2
        args.batch_size = 1
        args.max_steps = args.max_steps or 1
        args.val_examples = min(args.val_examples, 2)

    run_dir = args.run_dir or defaults.RUNS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoints_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = config_dict(args, run_dir)
    write_json(run_dir / "config.json", config)
    wandb_run = (
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=run_dir.name,
            config=config,
        )
        if args.wandb_project
        else None
    )

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    use_amp = device.type == "cuda"
    taxonomy = (
        load_checkpoint_taxonomy(args.resume, map_location="cpu")
        if args.resume
        else load_taxonomy_vocabulary(args.taxonomy_csv)
    )

    train_context = [args.train_split]
    train_dataset = cached_dataset(
        args.dataset_cache_dir,
        dataset_cache_key(args, taxonomy, args.train_split, train_context),
        lambda: make_dataset(args, taxonomy, args.train_split, train_context),
    )
    train_loader = make_loader(train_dataset, args, shuffle=True)
    val_datasets = {}
    if not args.no_val:
        for split in args.validation_splits:
            val_context = [args.train_split, split]
            val_dataset = cached_dataset(
                args.dataset_cache_dir,
                dataset_cache_key(args, taxonomy, split, val_context),
                lambda split=split, val_context=val_context: make_dataset(
                    args, taxonomy, split, val_context
                ),
            )
            if args.val_examples:
                generator = torch.Generator().manual_seed(0)
                n = min(args.val_examples, len(val_dataset))
                indices = torch.randperm(len(val_dataset), generator=generator)[:n]
                val_dataset = Subset(val_dataset, indices.tolist())
            val_datasets[split] = val_dataset

    train_iter = iter(train_loader)
    first_batch = next(train_iter)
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
    optimizer = torch.optim.AdamW(model_parameters(parts), lr=args.lr)

    start_epoch = 0
    global_step = 0
    best_val_loss = None
    best_val_losses = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, parts, optimizer=optimizer, map_location=device)
        start_epoch = int(checkpoint.get("epoch", 0))
        global_step = int(checkpoint.get("step", 0))
        saved_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss"))
        if isinstance(saved_val_loss, dict):
            best_val_losses = saved_val_loss
            best_val_loss = sum(saved_val_loss.values()) / len(saved_val_loss)
        else:
            best_val_loss = saved_val_loss

    metrics_path = run_dir / "metrics.jsonl"
    print(f"device={device} run_dir={run_dir}")
    print(f"train_windows={len(train_dataset)} taxonomy_nodes={taxonomy.num_nodes}")
    print(f"validation_splits={list(val_datasets)} val_examples={args.val_examples}")

    first_epoch = True
    for epoch in range(start_epoch, args.epochs):
        set_model_mode(parts, True)
        batches = chain([first_batch], train_iter) if first_epoch else iter(train_loader)
        first_epoch = False
        data_start = timer(device) if args.timing_every else None
        for batch in batches:
            timings = {}
            if args.timing_every:
                t0 = timer(device)
                timings["data_s"] = t0 - data_start
            batch_timesteps = int(batch["real_mask"].sum(dim=1).max().item()) if "real_mask" in batch else None
            optimizer.zero_grad(set_to_none=True)
            if args.timing_every:
                t1 = timer(device)
            out = forward_batch(parts, batch, device, use_amp=use_amp)
            if args.timing_every:
                t2 = timer(device)
                timings["forward_s"] = t2 - t1
            out["loss"].backward()
            if args.timing_every:
                t3 = timer(device)
                timings["backward_s"] = t3 - t2
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(list(model_parameters(parts)), args.grad_clip)
            optimizer.step()
            if args.timing_every:
                t4 = timer(device)
                timings["optim_s"] = t4 - t3
                timings["step_s"] = t4 - t0

            global_step += 1
            train_loss = float(out["loss"].detach().cpu())
            wandb_metrics = {}
            log_step = global_step == 1 or global_step % args.log_every == 0
            timing_step = args.timing_every and (global_step == 1 or global_step % args.timing_every == 0)
            if log_step or timing_step:
                row = {"split": "train", "epoch": epoch, "step": global_step, "loss": train_loss}
                if batch_timesteps is not None:
                    row["batch_timesteps"] = batch_timesteps
                if timing_step:
                    row.update(timings)
                append_jsonl(metrics_path, row)
                print(row)
                if wandb_run:
                    wandb_metrics["train/loss"] = train_loss
            if args.timing_every:
                data_start = timer(device)

            if val_datasets and args.val_every and global_step % args.val_every == 0:
                val_losses = {}
                for split, val_dataset in val_datasets.items():
                    loader = DataLoader(
                        val_dataset,
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=0,
                        collate_fn=collate_step_sequences,
                        pin_memory=False,
                    )
                    loss = evaluate(
                        parts,
                        loader,
                        device,
                        use_amp=use_amp,
                    )
                    del loader
                    val_losses[split] = loss
                    row = {"split": split, "epoch": epoch, "step": global_step, "loss": loss}
                    append_jsonl(metrics_path, row)
                    print(row)
                if wandb_run:
                    wandb_metrics.update(
                        {f"{split}/loss": loss for split, loss in val_losses.items()}
                    )
                mean_val_loss = sum(val_losses.values()) / len(val_losses)
                set_model_mode(parts, True)
                if best_val_loss is None or mean_val_loss < best_val_loss:
                    best_val_loss = mean_val_loss
                    best_val_losses = val_losses
                    save_checkpoint(
                        checkpoints_dir / "best.pt",
                        parts,
                        optimizer,
                        taxonomy,
                        config,
                        epoch=epoch,
                        step=global_step,
                        val_loss=val_losses,
                    )

            if wandb_run and wandb_metrics:
                wandb_run.log(wandb_metrics, step=global_step)

            if args.save_every and global_step % args.save_every == 0:
                save_checkpoint(
                    checkpoints_dir / f"step_{global_step}.pt",
                    parts,
                    optimizer,
                    taxonomy,
                    config,
                    epoch=epoch,
                    step=global_step,
                    val_loss=best_val_losses,
                )

            if args.max_steps and global_step >= args.max_steps:
                save_checkpoint(
                    checkpoints_dir / "last.pt",
                    parts,
                    optimizer,
                    taxonomy,
                    config,
                    epoch=epoch,
                    step=global_step,
                    val_loss=best_val_losses,
                )
                if wandb_run:
                    wandb_run.finish()
                return

    save_checkpoint(
        checkpoints_dir / "last.pt",
        parts,
        optimizer,
        taxonomy,
        config,
        epoch=args.epochs,
        step=global_step,
        val_loss=best_val_losses,
    )
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
