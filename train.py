from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from launch_slurm import (
    load_slurm_defaults,
    render_script,
    resolve_resume_checkpoint,
    submit_script,
)
from step_lvm import defaults
from step_lvm.alphaearth import AlphaEarthGPUCache
from step_lvm.data import (
    collate_step_sequences,
    load_dataset,
    resolve_study_selection,
)
from step_lvm.taxonomy import TaxonomyVocabulary, load_taxonomy_vocabulary
from step_lvm.training import (
    EpochShuffleSampler,
    append_jsonl,
    build_model,
    forward_batch,
    load_checkpoint,
    replace_hardlink,
    restore_checkpoint,
    save_checkpoint,
    write_json,
)
from step_lvm.wandb_logging import init_training_run, new_run_id

SMOKE_STUDY = "Batbayar_26c82518_raw_merged"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Step-LVM.")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--studies", default=defaults.STUDY_SELECTION)
    parser.add_argument("--timescale", default=defaults.TIMESCALE)
    parser.add_argument(
        "--validation-splits",
        nargs="+",
        default=list(defaults.VALIDATION_SPLITS),
    )
    parser.add_argument("--taxonomy-csv", type=Path, default=defaults.TAXONOMY_CSV)
    parser.add_argument("--sequence-len", type=int, default=defaults.SEQUENCE_LEN)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=defaults.NUM_WORKERS)
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=defaults.PIN_MEMORY,
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=defaults.PERSISTENT_WORKERS,
    )
    parser.add_argument(
        "--alphaearth-gpu-cache",
        action=argparse.BooleanOptionalAction,
        default=defaults.ALPHAEARTH_GPU_CACHE,
    )
    parser.add_argument("--prefetch-factor", type=int, default=defaults.PREFETCH_FACTOR)
    parser.add_argument("--seed", type=int, default=defaults.SEED)
    parser.add_argument("--epochs", type=int, default=defaults.EPOCHS)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=defaults.LOG_EVERY)
    parser.add_argument("--timing-every", type=int, default=defaults.TIMING_EVERY)
    parser.add_argument("--val-every", type=int, default=defaults.VAL_EVERY)
    parser.add_argument("--val-examples", type=int, default=defaults.VAL_EXAMPLES)
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--lr", type=float, default=defaults.LR)
    parser.add_argument("--weight-decay", type=float, default=defaults.WEIGHT_DECAY)
    parser.add_argument(
        "--encoder",
        choices=("trajectory", "spatial"),
        default=defaults.ENCODER,
    )
    parser.add_argument(
        "--image-stem",
        choices=("vit_patch", "vitc"),
        default=defaults.IMAGE_STEM,
    )
    parser.add_argument(
        "--next-location-encoding",
        choices=("movement", "categorical"),
        default=defaults.NEXT_LOCATION_ENCODING,
    )
    parser.add_argument(
        "--decoder",
        choices=("linear", "unet", "movement", "categorical_movement"),
        default=defaults.DECODER,
    )
    parser.add_argument("--num-filters", type=int, default=defaults.NUM_FILTERS)
    parser.add_argument(
        "--movement-wta-loss",
        action="store_true",
        default=defaults.MOVEMENT_WTA_LOSS,
    )
    parser.add_argument("--target-last", action="store_true")
    parser.add_argument("--loss-last-n", type=int, default=0)
    parser.add_argument(
        "--loss-boundary",
        choices=("none", "fallback", "fanout"),
        default="none",
    )
    parser.add_argument("--vit-patch-size", type=int, default=defaults.VIT_PATCH_SIZE)
    parser.add_argument("--n-layers", type=int, default=defaults.N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=defaults.N_HEADS)
    parser.add_argument("--mlp-ratio", type=float, default=defaults.MLP_RATIO)
    parser.add_argument("--dropout", type=float, default=defaults.DROPOUT)
    parser.add_argument("--grad-clip", type=float, default=defaults.GRAD_CLIP)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument(
        "--slurm-config",
        type=Path,
        default=Path("configs/slurm/beery.yaml"),
    )
    parser.add_argument(
        "--validation-slurm-config",
        type=Path,
        default=Path("configs/slurm/shared-val.yaml"),
    )
    parser.add_argument("--wandb-entity", default=defaults.WANDB_ENTITY)
    parser.add_argument("--wandb-project", default=defaults.WANDB_PROJECT)
    parser.add_argument("--smoke", action="store_true")
    config_args, _ = parser.parse_known_args()
    if config_args.model_config:
        model_defaults = yaml.safe_load(config_args.model_config.read_text())
        parser.set_defaults(
            **{key.lower(): value for key, value in model_defaults.items()}
        )
    return parser.parse_args()


def config_dict(args, run_dir):
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    } | {"run_dir": str(run_dir)}


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def main():
    cli_args = parse_args()
    checkpoint = None
    if cli_args.resume_latest and cli_args.resume is None and cli_args.run_dir:
        cli_args.resume = resolve_resume_checkpoint(cli_args.run_dir)
    if cli_args.resume:
        checkpoint_path, checkpoint = load_checkpoint(cli_args.resume)
        args = argparse.Namespace(**checkpoint["config"])
        args.resume = checkpoint_path
        args.run_dir = checkpoint_path.parent.parent
        args.max_steps = cli_args.max_steps
        args.target_last = getattr(args, "target_last", False)
        args.loss_last_n = getattr(args, "loss_last_n", 0)
        args.loss_boundary = getattr(args, "loss_boundary", "none")
        args.weight_decay = getattr(args, "weight_decay", defaults.WEIGHT_DECAY)
        args.validation_slurm_config = cli_args.validation_slurm_config
        for key in (
            "taxonomy_csv",
            "dataset_cache_dir",
            "model_config",
            "slurm_config",
            "validation_slurm_config",
        ):
            value = getattr(args, key, None)
            if value is not None:
                setattr(args, key, Path(value))
    else:
        args = cli_args
        if args.smoke:
            args.studies = SMOKE_STUDY
            args.sequence_len = 2
            args.batch_size = 1
            args.max_steps = args.max_steps or 1
            args.val_examples = min(args.val_examples, 2)
        args.studies = list(resolve_study_selection(args.studies))
        args.run_dir = args.run_dir or defaults.RUNS_DIR / datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

    args.alphaearth_gpu_cache = getattr(args, "alphaearth_gpu_cache", False)
    if args.loss_last_n < 0:
        raise ValueError("--loss-last-n must be non-negative")
    if args.movement_wta_loss and args.decoder != "movement":
        raise ValueError("--movement-wta-loss requires --decoder movement")
    if args.alphaearth_gpu_cache and args.encoder != "spatial":
        raise ValueError("--alphaearth-gpu-cache requires --encoder spatial")
    run_dir = Path(args.run_dir)
    if (
        checkpoint is None
        and not cli_args.resume_latest
        and run_dir.exists()
        and any(run_dir.iterdir())
    ):
        raise FileExistsError(
            f"run directory is not empty: {run_dir}; use --resume or another --run-dir"
        )
    checkpoints_dir = run_dir / "checkpoints"
    validation_dir = run_dir / "validation"
    repo_dir = Path(__file__).resolve().parent
    run_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)
    config = config_dict(args, run_dir)
    if checkpoint is None:
        config["validation_manifest"] = defaults.VALIDATION_MANIFEST
        config["wandb_timescale_metrics"] = True
        config["validation_wandb_id"] = new_run_id() if args.wandb_project else None
    write_json(run_dir / "config.json", config)
    wandb_run = init_training_run(
        args.wandb_entity, args.wandb_project, run_dir.name, config
    )
    train_loss_metric = (
        f"train/{args.timescale}/loss"
        if config.get("wandb_timescale_metrics")
        else "train/loss"
    )
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    taxonomy = (
        TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
        if checkpoint
        else load_taxonomy_vocabulary(args.taxonomy_csv)
    )
    train_context = [args.train_split]
    train_dataset = load_dataset(args, taxonomy, args.train_split, train_context)
    if checkpoint and len(train_dataset) != checkpoint["train_dataset_size"]:
        raise ValueError(
            f"training dataset size changed: "
            f"{checkpoint['train_dataset_size']} -> {len(train_dataset)}"
        )
    batches_per_epoch = math.ceil(len(train_dataset) / args.batch_size)
    start_epoch = int(checkpoint["next_epoch"]) if checkpoint else 0
    start_batch = int(checkpoint["next_batch_in_epoch"]) if checkpoint else 0
    global_step = int(checkpoint["step"]) if checkpoint else 0
    if not 0 <= start_batch < batches_per_epoch:
        raise ValueError(f"invalid checkpoint batch cursor: {start_batch}")
    if start_epoch >= args.epochs or (
        args.max_steps and global_step >= args.max_steps
    ):
        if wandb_run:
            wandb_run.finish()
        return

    sampler = EpochShuffleSampler(train_dataset, args.seed)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "collate_fn": collate_step_sequences,
        "pin_memory": args.pin_memory,
        "generator": torch.Generator().manual_seed(args.seed),
    }
    if args.num_workers:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(train_dataset, **loader_kwargs)
    alphaearth_cache = None
    if args.alphaearth_gpu_cache:
        if device.type != "cuda":
            raise RuntimeError("--alphaearth-gpu-cache requires CUDA")
        alphaearth_cache = AlphaEarthGPUCache(
            train_dataset.alphaearth_catalog, device, load_workers=16
        )
    model = build_model(train_dataset, taxonomy, args, device)
    if device.type == "cuda" and args.decoder == "movement":
        model.decoder.compile(dynamic=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )

    if checkpoint:
        restore_checkpoint(checkpoint, model, optimizer)
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        del checkpoint

    metrics_path = run_dir / "metrics.jsonl"
    print(f"device={device} run_dir={run_dir}")
    print(f"train_windows={len(train_dataset)} taxonomy_nodes={taxonomy.num_nodes}")
    print(f"validation_splits={args.validation_splits} val_examples={args.val_examples}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        batch_start = start_batch if epoch == start_epoch else 0
        sampler.set_epoch(epoch, batch_start * args.batch_size)
        batches = iter(train_loader)
        data_start = timer(device) if args.timing_every else None
        for batch_index, batch in enumerate(batches, start=batch_start):
            timings = {}
            if args.timing_every:
                t0 = timer(device)
                timings["data_s"] = t0 - data_start
            batch_timesteps = int(batch["real_mask"].sum(dim=1).max().item())
            optimizer.zero_grad(set_to_none=True)
            if args.timing_every:
                t1 = timer(device)
            if alphaearth_cache is not None:
                if args.timing_every:
                    environment_start = timer(device)
                batch = alphaearth_cache.materialize(batch)
                if args.timing_every:
                    timings["environment_s"] = timer(device) - environment_start
            if args.timing_every:
                forward_start = timer(device)
            out = forward_batch(
                model,
                batch,
                device,
                use_amp=use_amp,
                loss_final_only=args.target_last,
                loss_last_n=args.loss_last_n,
                movement_wta_loss=args.movement_wta_loss,
            )
            if args.timing_every:
                t2 = timer(device)
                timings["forward_s"] = t2 - forward_start
            out["loss"].backward()
            if args.timing_every:
                t3 = timer(device)
                timings["backward_s"] = t3 - t2
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
            optimizer.step()
            if args.timing_every:
                t4 = timer(device)
                timings["optim_s"] = t4 - t3
                timings["step_s"] = t4 - t0

            global_step += 1
            next_batch = batch_index + 1
            if next_batch == batches_per_epoch:
                next_epoch, next_batch = epoch + 1, 0
            else:
                next_epoch = epoch

            train_loss = float(out["loss"].detach().cpu())
            log_step = global_step == 1 or global_step % args.log_every == 0
            timing_step = args.timing_every and (
                global_step == 1 or global_step % args.timing_every == 0
            )
            if log_step or timing_step:
                row = {
                    "split": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "loss": train_loss,
                }
                row["batch_timesteps"] = batch_timesteps
                row["loss_timesteps"] = int(out["loss_mask"].sum().item())
                if timing_step:
                    row.update(timings)
                    if device.type == "cuda":
                        row["cuda_peak_allocated_bytes"] = (
                            torch.cuda.max_memory_allocated(device)
                        )
                        row["cuda_peak_reserved_bytes"] = (
                            torch.cuda.max_memory_reserved(device)
                        )
                append_jsonl(metrics_path, row)
                print(row)
            if args.timing_every:
                data_start = timer(device)

            if wandb_run and (log_step or timing_step):
                wandb_run.log({train_loss_metric: train_loss}, step=global_step)

            validation_due = (
                not args.no_val
                and args.val_every
                and global_step % args.val_every == 0
            )
            stopping = bool(args.max_steps and global_step >= args.max_steps) or (
                next_epoch >= args.epochs
            )
            if validation_due or stopping:
                snapshot = checkpoints_dir / f"step_{global_step}.pt"
                save_checkpoint(
                    snapshot,
                    model,
                    optimizer,
                    taxonomy,
                    config,
                    step=global_step,
                    next_epoch=next_epoch,
                    next_batch_in_epoch=next_batch,
                    train_dataset_size=len(train_dataset),
                )
                replace_hardlink(snapshot, checkpoints_dir / "last.pt")
                if validation_due:
                    try:
                        slurm_defaults = load_slurm_defaults(
                            args.validation_slurm_config
                        )
                        command = [
                            sys.executable,
                            repo_dir / "validate.py",
                            "--checkpoint",
                            snapshot.resolve(),
                        ]
                        script = render_script(
                            repo_dir,
                            slurm_defaults,
                            f"{run_dir.name}-val-{global_step}",
                            command,
                            output=validation_dir / "slurm-%j.out",
                        )
                        job_id = submit_script(script)
                        print(f"validation step={global_step} job={job_id}")
                    except (Exception, SystemExit) as exc:
                        print(
                            f"validation submission failed at step "
                            f"{global_step}: {exc}"
                        )

            if stopping:
                if wandb_run:
                    wandb_run.finish()
                return


if __name__ == "__main__":
    main()
