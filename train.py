from __future__ import annotations

import argparse
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import yaml
from movebench.geometry import LOCAL_GEOMETRY
from torch.utils.data import DataLoader

from launch_slurm import (
    load_slurm_defaults,
    render_script,
    resolve_resume_checkpoint,
    submit_script,
)
from steppy import defaults
from steppy.data import (
    ALIGNED_HORIZONS,
    collate_aligned_horizon_sequences,
    collate_step_sequences,
    load_aligned_dataset,
    load_continuous_dataset,
    load_dataset,
    resolve_study_selection,
)
from steppy.taxonomy import TaxonomyVocabulary, load_taxonomy_vocabulary
from steppy.timescales import (
    CONTINUOUS_HORIZON_MAX_HOURS,
    CONTINUOUS_HORIZON_MIN_HOURS,
    CONTINUOUS_HORIZON_POWER,
    CONTINUOUS_SUPPORT_ANCHOR_COUNT,
    continuous_sequence_length,
    continuous_support_horizons,
    parse_movement_timescale,
    timescale_hours,
)
from steppy.training import (
    append_jsonl,
    build_model,
    configured_timescales,
    endpoint_grid_energy_loss,
    forward_aligned_batch,
    forward_batch,
    load_checkpoint,
    replace_hardlink,
    restore_checkpoint,
    save_checkpoint,
    shuffled_batches,
    timescale_args,
    write_json,
)
from steppy.wandb_logging import init_training_run, new_run_id

SMOKE_STUDY = "Batbayar_26c82518_raw_merged"


def parse_task_step(value):
    try:
        timescale, steps = value.split("=", 1)
        return timescale, int(steps)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected HORIZON=STEPS") from exc


def parse_args():
    parser = argparse.ArgumentParser(description="Train Steppy.")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--studies", default=defaults.STUDY_SELECTION)
    timescale = parser.add_mutually_exclusive_group()
    timescale.add_argument(
        "--timescale", type=parse_movement_timescale, default=defaults.TIMESCALE
    )
    timescale.add_argument(
        "--timescales", nargs="+", type=parse_movement_timescale, default=None
    )
    parser.add_argument(
        "--task-steps",
        nargs="+",
        type=parse_task_step,
        metavar="HORIZON=STEPS",
    )
    parser.add_argument(
        "--continuous-unified",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--continuous-horizon-min-hours",
        type=float,
        default=CONTINUOUS_HORIZON_MIN_HOURS,
    )
    parser.add_argument(
        "--continuous-horizon-max-hours",
        type=float,
        default=CONTINUOUS_HORIZON_MAX_HOURS,
    )
    parser.add_argument(
        "--continuous-horizon-power",
        type=float,
        default=CONTINUOUS_HORIZON_POWER,
    )
    parser.add_argument(
        "--continuous-support-anchor-count",
        type=int,
        default=CONTINUOUS_SUPPORT_ANCHOR_COUNT,
    )
    parser.add_argument(
        "--aligned-horizons",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--aligned-single-endpoint", action="store_true")
    parser.add_argument(
        "--validation-splits",
        nargs="+",
        default=list(defaults.VALIDATION_SPLITS),
    )
    parser.add_argument(
        "--validation-manifest", default=defaults.VALIDATION_MANIFEST
    )
    parser.add_argument("--taxonomy-csv", type=Path, default=defaults.TAXONOMY_CSV)
    parser.add_argument("--sequence-len", type=int, default=defaults.SEQUENCE_LEN)
    parser.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--study-sampling-alpha", type=float, default=1.0)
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
    parser.add_argument("--prefetch-factor", type=int, default=defaults.PREFETCH_FACTOR)
    parser.add_argument("--seed", type=int, default=defaults.SEED)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=defaults.LOG_EVERY)
    parser.add_argument("--timing-every", type=int, default=defaults.TIMING_EVERY)
    parser.add_argument("--val-every", type=int, default=defaults.VAL_EVERY)
    parser.add_argument("--val-examples", type=int, default=defaults.VAL_EXAMPLES)
    parser.add_argument("--validation-batch-size", type=int)
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--lr", type=float, default=defaults.LR)
    parser.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="constant"
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lr-decay-start", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--ema-alpha", type=float, default=0.0)
    parser.add_argument("--ema-start-step", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=defaults.WEIGHT_DECAY)
    parser.add_argument(
        "--next-location-encoding",
        choices=("movement", "categorical"),
        default=defaults.NEXT_LOCATION_ENCODING,
    )
    parser.add_argument(
        "--decoder",
        choices=("linear", "movement", "categorical_movement"),
        default=defaults.DECODER,
    )
    parser.add_argument(
        "--num-categorical-filters",
        type=int,
        default=defaults.NUM_CATEGORICAL_FILTERS,
    )
    parser.add_argument(
        "--movement-filter-bank",
        nargs="+",
        default=list(defaults.MOVEMENT_FILTER_BANK),
        metavar="DISTRIBUTION=COUNT",
    )
    parser.add_argument(
        "--movement-length-units",
        choices=("pixels", "meters"),
        default=defaults.MOVEMENT_LENGTH_UNITS,
    )
    parser.add_argument(
        "--movement-length-parameterization",
        choices=("softplus", "log-mean"),
        default=defaults.MOVEMENT_LENGTH_PARAMETERIZATION,
    )
    parser.add_argument(
        "--movement-wta-loss",
        action="store_true",
        default=defaults.MOVEMENT_WTA_LOSS,
    )
    parser.add_argument("--energy-loss-weight", type=float, default=0.0)
    parser.add_argument("--loss-last-n", type=int, default=0)
    parser.add_argument(
        "--loss-boundary",
        choices=("none", "fallback", "fanout"),
        default="none",
    )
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
    parser.add_argument("--wandb-visualizations", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    config_args, _ = parser.parse_known_args()
    if config_args.model_config:
        model_defaults = yaml.safe_load(config_args.model_config.read_text())
        parser.set_defaults(
            **{key.lower(): value for key, value in model_defaults.items()}
        )
    configured_args, _ = parser.parse_known_args()
    if not configured_args.timescales:
        parser.set_defaults(
            **defaults.TIMESCALE_DEFAULTS.get(configured_args.timescale, {})
        )
    return parser.parse_args()


def config_dict(args, run_dir):
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    } | {
        "run_dir": str(run_dir),
        "geometry": LOCAL_GEOMETRY,
    }


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def scheduled_learning_rate(args, step):
    if args.warmup_steps and step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if args.lr_schedule == "constant":
        return args.lr
    decay_start = max(args.warmup_steps, getattr(args, "lr_decay_start", 0))
    decay_steps = max(args.max_steps - decay_start - 1, 1)
    progress = min(max((step - decay_start) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr * (
        args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine
    )


def initialize_ema_state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def update_ema_state(ema_state, model, alpha):
    for key, value in model.state_dict().items():
        if value.is_floating_point():
            ema_state[key].mul_(alpha).add_(value.detach(), alpha=1.0 - alpha)
        else:
            ema_state[key].copy_(value)


def configure_unified_args(args):
    if not args.timescales:
        return
    if len(set(args.timescales)) != len(args.timescales):
        raise ValueError("--timescales must not contain duplicates")
    args.timescales = list(args.timescales)
    args.timescale = None
    args.sequence_lens = {
        timescale: int(
            defaults.TIMESCALE_DEFAULTS.get(timescale, {}).get(
                "sequence_len", args.sequence_len
            )
        )
        for timescale in args.timescales
    }
    args.sequence_len = max(args.sequence_lens.values())


def configure_continuous_args(args):
    if not getattr(args, "continuous_unified", False):
        return
    if not args.timescales:
        raise ValueError("--continuous-unified requires --timescales")
    args.sequence_lens = {
        timescale: continuous_sequence_length(timescale_hours(timescale))
        for timescale in args.timescales
    }
    args.sequence_len = max(
        max(args.sequence_lens.values()),
        continuous_sequence_length(args.continuous_horizon_min_hours),
    )
    args.continuous_support_horizons = list(
        continuous_support_horizons(
            args.continuous_horizon_min_hours,
            args.continuous_horizon_max_hours,
            args.continuous_support_anchor_count,
        )
    )


def configure_task_steps(args):
    raw = getattr(args, "task_steps", None) or {}
    if not isinstance(raw, dict) and len(dict(raw)) != len(raw):
        raise ValueError("--task-steps must not contain duplicates")
    args.task_steps = {
        timescale: int(steps) for timescale, steps in dict(raw).items()
    }
    if not args.task_steps:
        return
    timescales = tuple(getattr(args, "timescales", None) or ())
    if getattr(args, "aligned_horizons", False) or not timescales:
        raise ValueError("--task-steps requires unaligned --timescales")
    if set(args.task_steps) != set(timescales):
        raise ValueError("--task-steps must specify every configured timescale")
    if any(steps <= 0 for steps in args.task_steps.values()):
        raise ValueError("--task-steps values must be positive")
    schedule_steps = sum(args.task_steps.values())
    args.max_steps = args.max_steps or schedule_steps
    if args.max_steps > schedule_steps:
        raise ValueError("--max-steps exceeds the task schedule")


def shuffled_task_schedule(timescales, task_steps, seed):
    schedule = [
        timescale
        for timescale in timescales
        for _ in range(task_steps[timescale])
    ]
    random.Random(seed).shuffle(schedule)
    return schedule


def main():
    cli_args = parse_args()
    checkpoint = None
    if cli_args.resume_latest and cli_args.resume is None and cli_args.run_dir:
        cli_args.resume = resolve_resume_checkpoint(cli_args.run_dir)
    if cli_args.resume:
        checkpoint_path, checkpoint = load_checkpoint(cli_args.resume)
        config = dict(checkpoint["config"])
        args = argparse.Namespace(**config)
        args.resume = checkpoint_path
        args.run_dir = checkpoint_path.parent.parent
        args.max_steps = cli_args.max_steps
        args.wandb_visualizations = cli_args.wandb_visualizations
        args.slurm_config = cli_args.slurm_config
        args.validation_slurm_config = cli_args.validation_slurm_config
        if cli_args.validation_batch_size is not None:
            args.validation_batch_size = cli_args.validation_batch_size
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
        configure_unified_args(args)
        configure_continuous_args(args)
        if args.smoke:
            args.studies = SMOKE_STUDY
            args.sequence_len = 2
            if args.timescales:
                args.sequence_lens = {timescale: 2 for timescale in args.timescales}
            args.batch_size = 1
            args.max_steps = args.max_steps or 1
            args.val_examples = min(args.val_examples, 2)
        args.studies = list(resolve_study_selection(args.studies))
        args.run_dir = args.run_dir or defaults.RUNS_DIR / datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

    args.aligned_horizons = bool(getattr(args, "aligned_horizons", False))
    args.continuous_unified = bool(getattr(args, "continuous_unified", False))
    args.aligned_single_endpoint = bool(
        getattr(args, "aligned_single_endpoint", False)
    )
    args.study_sampling_alpha = float(
        getattr(args, "study_sampling_alpha", 1.0)
    )
    args.lr_schedule = getattr(args, "lr_schedule", "constant")
    args.warmup_steps = int(getattr(args, "warmup_steps", 0))
    args.lr_decay_start = int(getattr(args, "lr_decay_start", 0))
    args.min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.05))
    args.ema_alpha = float(getattr(args, "ema_alpha", 0.0))
    args.ema_start_step = int(getattr(args, "ema_start_step", 0))
    args.energy_loss_weight = float(getattr(args, "energy_loss_weight", 0.0))
    configure_task_steps(args)
    if args.continuous_unified:
        if tuple(args.timescales or ()) != defaults.TIMESCALES:
            raise ValueError(
                "--continuous-unified requires --timescales 1h 12h 1d 7d"
            )
        if args.aligned_horizons or args.task_steps:
            raise ValueError(
                "--continuous-unified is incompatible with aligned horizons "
                "and task steps"
            )
        if args.study_sampling_alpha != 1.0:
            raise ValueError(
                "--continuous-unified requires study sampling alpha 1"
            )
        if not args.max_steps:
            raise ValueError("--continuous-unified requires --max-steps")
    if args.aligned_horizons and tuple(
        getattr(args, "timescales", None) or ()
    ) != ALIGNED_HORIZONS:
        raise ValueError(
            "--aligned-horizons requires --timescales 1h 12h 1d 7d"
        )
    if args.loss_last_n < 0:
        raise ValueError("--loss-last-n must be non-negative")
    if not 0.0 <= args.study_sampling_alpha <= 1.0:
        raise ValueError("--study-sampling-alpha must be between 0 and 1")
    if args.aligned_horizons and args.study_sampling_alpha != 1.0:
        raise ValueError("study sampling is not supported for aligned horizons")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be non-negative")
    if args.lr_decay_start < 0:
        raise ValueError("--lr-decay-start must be non-negative")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("--min-lr-ratio must be between 0 and 1")
    if args.lr_schedule == "cosine" and not args.max_steps:
        raise ValueError("--lr-schedule cosine requires --max-steps")
    if args.max_steps and args.warmup_steps >= args.max_steps:
        raise ValueError("--warmup-steps must be less than --max-steps")
    if args.max_steps and args.lr_decay_start >= args.max_steps:
        raise ValueError("--lr-decay-start must be less than --max-steps")
    if not 0.0 <= args.ema_alpha < 1.0:
        raise ValueError("--ema-alpha must be between 0 and 1")
    if args.ema_start_step < 0:
        raise ValueError("--ema-start-step must be non-negative")
    if args.ema_alpha and args.max_steps and args.ema_start_step >= args.max_steps:
        raise ValueError("--ema-start-step must be less than --max-steps")
    if args.energy_loss_weight < 0.0:
        raise ValueError("--energy-loss-weight must be non-negative")
    if args.energy_loss_weight and args.aligned_horizons:
        raise ValueError("energy loss is not supported for aligned horizons")
    if args.movement_wta_loss and args.decoder != "movement":
        raise ValueError("--movement-wta-loss requires --decoder movement")
    if args.decoder != "movement" and (
        args.movement_length_units != defaults.MOVEMENT_LENGTH_UNITS
        or args.movement_length_parameterization
        != defaults.MOVEMENT_LENGTH_PARAMETERIZATION
    ):
        raise ValueError(
            "--movement-length-units and --movement-length-parameterization "
            "require --decoder movement"
        )
    if getattr(args, "timescales", None) and (
        args.decoder != "movement"
        or args.next_location_encoding != "movement"
    ):
        raise ValueError("--timescales requires the movement-only model")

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
        config["wandb_timescale_metrics"] = True
        config["validation_wandb_id"] = new_run_id() if args.wandb_project else None
    write_json(run_dir / "config.json", config)
    wandb_run = init_training_run(
        args.wandb_entity, args.wandb_project, run_dir.name, config
    )
    timescales = configured_timescales(args)
    unified = bool(getattr(args, "timescales", None))
    aligned = args.aligned_horizons
    continuous = args.continuous_unified
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    taxonomy = (
        TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
        if checkpoint
        else load_taxonomy_vocabulary(args.taxonomy_csv)
    )
    train_context = [args.train_split]
    if continuous:
        train_dataset = load_continuous_dataset(args, taxonomy)
        train_dataset_size = train_dataset.num_candidates
    elif aligned:
        train_dataset = load_aligned_dataset(
            args,
            taxonomy,
            args.train_split,
            train_context,
            all_endpoints=not args.aligned_single_endpoint,
        )
        train_dataset_size = len(train_dataset)
    else:
        train_datasets = {
            timescale: load_dataset(
                timescale_args(args, timescale),
                taxonomy,
                args.train_split,
                train_context,
            )
            for timescale in timescales
        }
        train_dataset_size = (
            {
                timescale: len(dataset)
                for timescale, dataset in train_datasets.items()
            }
            if unified
            else len(train_datasets[timescales[0]])
        )
    if checkpoint and train_dataset_size != checkpoint["train_dataset_size"]:
        raise ValueError(
            f"training dataset size changed: "
            f"{checkpoint['train_dataset_size']} -> {train_dataset_size}"
        )
    global_step = int(checkpoint["step"]) if checkpoint else 0
    if args.max_steps and global_step >= args.max_steps:
        if wandb_run:
            wandb_run.finish()
        return
    task_schedule = (
        shuffled_task_schedule(timescales, args.task_steps, args.seed)
        if args.task_steps
        else None
    )
    task_loader_steps = Counter(task_schedule[:global_step]) if task_schedule else {}

    if continuous:
        loader_seed = args.seed
        loader_kwargs = {
            "batch_size": None,
            "sampler": range(global_step, args.max_steps),
            "num_workers": args.num_workers,
            "pin_memory": args.pin_memory,
            "generator": torch.Generator().manual_seed(loader_seed),
        }
        if args.num_workers:
            loader_kwargs["persistent_workers"] = args.persistent_workers
            loader_kwargs["prefetch_factor"] = args.prefetch_factor
        train_loader_iter = iter(DataLoader(train_dataset, **loader_kwargs))
        model_dataset = train_dataset
    elif aligned:
        loader_seed = args.seed
        batch_sampler = shuffled_batches(
            train_dataset,
            args.batch_size,
            loader_seed,
            global_step,
            args.study_sampling_alpha,
        )
        loader_kwargs = {
            "batch_sampler": batch_sampler,
            "num_workers": args.num_workers,
            "collate_fn": collate_aligned_horizon_sequences,
            "pin_memory": args.pin_memory,
            "generator": torch.Generator().manual_seed(loader_seed),
        }
        if args.num_workers:
            loader_kwargs["persistent_workers"] = args.persistent_workers
            loader_kwargs["prefetch_factor"] = args.prefetch_factor
        train_loader_iter = iter(DataLoader(train_dataset, **loader_kwargs))
        model_dataset = train_dataset
    else:
        train_loaders = {}
        for index, timescale in enumerate(timescales):
            loader_seed = args.seed + index
            batch_sampler = shuffled_batches(
                train_datasets[timescale],
                args.batch_size,
                loader_seed,
                task_loader_steps.get(timescale, 0)
                if task_schedule
                else global_step,
                args.study_sampling_alpha,
            )
            loader_kwargs = {
                "batch_sampler": batch_sampler,
                "num_workers": args.num_workers,
                "collate_fn": collate_step_sequences,
                "pin_memory": args.pin_memory,
                "generator": torch.Generator().manual_seed(loader_seed),
            }
            if args.num_workers:
                loader_kwargs["persistent_workers"] = args.persistent_workers
                loader_kwargs["prefetch_factor"] = args.prefetch_factor
            train_loaders[timescale] = DataLoader(
                train_datasets[timescale], **loader_kwargs
            )
        train_loader_iters = {
            timescale: iter(loader)
            for timescale, loader in train_loaders.items()
        }
        model_dataset = train_datasets[timescales[0]]
    model = build_model(model_dataset, taxonomy, args, device)
    if device.type == "cuda" and args.decoder == "movement":
        model.decoder.compile(dynamic=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=scheduled_learning_rate(args, global_step),
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )

    ema_state = None
    if checkpoint:
        restore_checkpoint(checkpoint, model, optimizer)
        if "ema_model" in checkpoint:
            ema_state = {
                key: value.to(device) for key, value in checkpoint["ema_model"].items()
            }
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        del checkpoint
    if args.ema_alpha and ema_state is None and global_step >= args.ema_start_step:
        ema_state = initialize_ema_state(model)

    metrics_path = run_dir / "metrics.jsonl"
    print(f"device={device} run_dir={run_dir}")
    print(f"train_windows={train_dataset_size} taxonomy_nodes={taxonomy.num_nodes}")
    print(
        f"validation_splits={args.validation_splits} val_examples={args.val_examples}"
    )

    model.train()
    data_start = timer(device) if args.timing_every else None
    while True:
        current_lr = scheduled_learning_rate(args, global_step)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        if continuous:
            batches = {"continuous": next(train_loader_iter)}
        elif aligned:
            batch = next(train_loader_iter)
        elif task_schedule:
            timescale = task_schedule[global_step]
            batches = {timescale: next(train_loader_iters[timescale])}
        else:
            batches = {
                timescale: next(train_loader_iters[timescale])
                for timescale in timescales
            }
        timings = {}
        if args.timing_every:
            t0 = timer(device)
            timings.update(
                {"data_s": t0 - data_start, "forward_s": 0.0, "backward_s": 0.0}
            )
        if aligned:
            batch_timesteps = {
                horizon: int(
                    batch["contexts"][horizon]["real_mask"]
                    .sum(dim=2)
                    .max()
                    .item()
                )
                for horizon in timescales
            }
        else:
            batch_timesteps = {
                timescale: int(batch["real_mask"].sum(dim=1).max().item())
                for timescale, batch in batches.items()
            }
        train_losses = {}
        train_energy_losses = {}
        loss_timesteps = {}
        optimizer.zero_grad(set_to_none=True)
        if aligned:
            if args.timing_every:
                forward_start = timer(device)
            out = forward_aligned_batch(
                model,
                batch,
                device,
                use_amp=use_amp,
                loss_last_n=args.loss_last_n,
                movement_wta_loss=args.movement_wta_loss,
            )
            if args.timing_every:
                forward_end = timer(device)
                timings["forward_s"] = forward_end - forward_start
            out["loss"].backward()
            if args.timing_every:
                backward_end = timer(device)
                timings["backward_s"] = backward_end - forward_end
            train_losses = {
                horizon: float(loss.detach().cpu())
                for horizon, loss in out["losses"].items()
            }
            loss_timesteps = {
                horizon: int(out["loss_mask"][:, :, index].sum().item())
                for index, horizon in enumerate(timescales)
            }
        else:
            for timescale, batch in batches.items():
                if args.timing_every:
                    forward_start = timer(device)
                out = forward_batch(
                    model,
                    batch,
                    device,
                    use_amp=use_amp,
                    loss_last_n=args.loss_last_n,
                    movement_wta_loss=args.movement_wta_loss,
                )
                if args.timing_every:
                    forward_end = timer(device)
                    timings["forward_s"] += forward_end - forward_start
                objective = out["loss"]
                if args.energy_loss_weight:
                    energy_loss = endpoint_grid_energy_loss(
                        out,
                        batch,
                        model_dataset.output_hw,
                    )
                    objective = (
                        objective + args.energy_loss_weight * energy_loss
                    )
                    train_energy_losses[timescale] = float(
                        energy_loss.detach().cpu()
                    )
                (objective / len(batches)).backward()
                if args.timing_every:
                    backward_end = timer(device)
                    timings["backward_s"] += backward_end - forward_end
                train_losses[timescale] = float(out["loss"].detach().cpu())
                loss_timesteps[timescale] = int(out["loss_mask"].sum().item())

        if args.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if args.timing_every:
            t4 = timer(device)
            timings["optim_s"] = t4 - backward_end
            timings["step_s"] = t4 - t0

        global_step += 1
        if args.ema_alpha:
            if ema_state is None and global_step >= args.ema_start_step:
                ema_state = initialize_ema_state(model)
            elif ema_state is not None:
                update_ema_state(ema_state, model, args.ema_alpha)
        train_loss = sum(train_losses.values()) / len(train_losses)
        log_step = global_step == 1 or global_step % args.log_every == 0
        timing_step = args.timing_every and (
            global_step == 1 or global_step % args.timing_every == 0
        )
        if log_step or timing_step:
            row = {
                "split": "train",
                "step": global_step,
                "loss": train_loss,
                "lr": current_lr,
            }
            if continuous:
                key = "continuous"
                row.update(
                    {
                        "horizon_hours": batch["horizon_hours"],
                        "sequence_length": batch["sequence_length"],
                        "batch_timesteps": batch_timesteps[key],
                        "loss_timesteps": loss_timesteps[key],
                    }
                )
                if train_energy_losses:
                    row["energy_loss"] = train_energy_losses[key]
            elif unified:
                row.update(
                    {
                        "losses": train_losses,
                        "batch_timesteps": batch_timesteps,
                        "loss_timesteps": loss_timesteps,
                    }
                )
                if train_energy_losses:
                    row["energy_losses"] = train_energy_losses
            else:
                timescale = timescales[0]
                row["batch_timesteps"] = batch_timesteps[timescale]
                row["loss_timesteps"] = loss_timesteps[timescale]
                if train_energy_losses:
                    row["energy_loss"] = train_energy_losses[timescale]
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
            if continuous:
                wandb_metrics = {
                    "train/loss": train_loss,
                    "train/horizon_hours": batch["horizon_hours"],
                    "train/sequence_length": batch["sequence_length"],
                }
                if train_energy_losses:
                    wandb_metrics["train/energy_loss"] = train_energy_losses[
                        "continuous"
                    ]
            elif unified:
                wandb_metrics = {
                    "train/mean_loss": train_loss,
                    **{
                        f"train/{timescale}/loss": loss
                        for timescale, loss in train_losses.items()
                    },
                    **{
                        f"train/{timescale}/energy_loss": loss
                        for timescale, loss in train_energy_losses.items()
                    },
                }
            else:
                prefix = (
                    f"train/{timescales[0]}"
                    if config.get("wandb_timescale_metrics")
                    else "train"
                )
                wandb_metrics = {f"{prefix}/loss": train_loss}
                if train_energy_losses:
                    wandb_metrics[f"{prefix}/energy_loss"] = (
                        train_energy_losses[timescales[0]]
                    )
            wandb_metrics["train/lr"] = current_lr
            wandb_run.log(wandb_metrics, step=global_step)

        validation_due = (
            not args.no_val
            and args.val_every
            and global_step % args.val_every == 0
        )
        stopping = bool(args.max_steps and global_step >= args.max_steps)
        if validation_due or stopping:
            snapshot = checkpoints_dir / f"step_{global_step}.pt"
            save_checkpoint(
                snapshot,
                model,
                optimizer,
                taxonomy,
                config,
                step=global_step,
                train_dataset_size=train_dataset_size,
                ema_model=ema_state,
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
