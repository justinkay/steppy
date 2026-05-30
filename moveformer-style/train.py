from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from loss import masked_choice_loss
from model import (
    AttentionChoiceForecastHead,
    CandidateEncoder,
    ChoiceHistory,
    MoveFormerHistory,
    MovementChoiceModel,
    SimpleChoiceForecastHead,
)
from point_store_dataloader import build_timescale_bundle, describe_bundle
from point_store_discovery import discover_point_store_manifests


TIMESCALE_TO_SECONDS = {
    "1h": 3600,
    "12h": 43200,
    "1d": 86400,
    "7d": 604800,
}
SECONDS_TO_TIMESCALE = {value: key for key, value in TIMESCALE_TO_SECONDS.items()}
DEFAULT_BATCH_SIZE_BY_SEQ_LEN = {
    32: 32,
    64: 16,
    128: 8,
}
TENSOR_BATCH_KEYS = (
    "token_features",
    "candidate_features",
    "candidate_raster_valid",
    "candidate_proposal_features",
    "candidate_mask",
    "target_index",
    "step_mask",
)


@dataclass
class TrainConfig:
    studies_root: str = "/archive/vision/beery/movebench/studies"
    results_root: str = "results"
    run_name: str | None = None
    run_dir: str | None = None
    timescale: str = "1h"
    seq_len: int = 64
    batch_size: int = 16
    num_workers: int = 8
    loader_prefetch_factor: int = 4
    val_max_windows_per_study: int = 100
    val_sample_seed: int = 0
    history_module: str = "choice"
    forecast_head: str = "attention"
    d_model: int = 128
    hidden: int = 256
    dropout: float = 0.1
    num_history_layers: int = 1
    num_heads: int = 1
    use_proposal_offset: bool = True
    lr: float = 3e-4
    weight_decay: float = 1e-4
    max_epochs: int = 50
    patience: int = 10
    min_delta: float = 0.0
    seed: int = 0
    device: str = "auto"
    amp: str = "auto"
    torch_compile: bool = False
    resume: str = "auto"
    wandb_mode: str = "disabled"
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_tags: tuple[str, ...] = ()
    save_last: bool = True
    save_best: bool = True
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    smoke_test: bool = False


class WandbLogger:
    def __init__(self, config: TrainConfig):
        self._run = None
        if config.wandb_mode == "disabled":
            return
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("wandb is not installed in the active environment") from exc

        tags = list(config.wandb_tags)
        tags.extend([config.timescale, config.history_module, config.forecast_head, f"seq{config.seq_len}"])
        self._run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            group=config.wandb_group,
            name=config.run_name,
            dir=str(Path(config.run_dir) if config.run_dir is not None else Path(config.results_root)),
            mode=config.wandb_mode,
            config=_jsonable(asdict(config)),
            tags=tags,
            reinit=True,
        )

    def log(self, metrics: dict[str, Any], *, step: int):
        if self._run is not None:
            self._run.log(metrics, step=step)

    def finish(self, summary: dict[str, Any] | None = None):
        if self._run is not None:
            if summary:
                for key, value in summary.items():
                    self._run.summary[key] = value
            self._run.finish()


def _jsonable(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def parse_timescale(value: str | int) -> int:
    if isinstance(value, int):
        return int(value)
    value = str(value).strip()
    if value in TIMESCALE_TO_SECONDS:
        return TIMESCALE_TO_SECONDS[value]
    try:
        step_time_s = int(value)
    except ValueError as exc:
        raise ValueError(f"Unsupported timescale {value!r}. Expected one of {sorted(TIMESCALE_TO_SECONDS)}") from exc
    if step_time_s not in SECONDS_TO_TIMESCALE:
        raise ValueError(f"Unsupported timescale seconds {step_time_s}. Expected one of {sorted(SECONDS_TO_TIMESCALE)}")
    return step_time_s


def canonical_timescale_label(value: str | int) -> str:
    return SECONDS_TO_TIMESCALE[parse_timescale(value)]


def recommended_batch_size(seq_len: int) -> int:
    if seq_len in DEFAULT_BATCH_SIZE_BY_SEQ_LEN:
        return DEFAULT_BATCH_SIZE_BY_SEQ_LEN[seq_len]
    raise ValueError(f"No recommended batch size for seq_len={seq_len}")


def default_run_name(config: TrainConfig) -> str:
    return (
        f"ts-{canonical_timescale_label(config.timescale)}"
        f"_hist-{config.history_module}"
        f"_head-{config.forecast_head}"
        f"_sl-{config.seq_len}"
        f"_dm-{config.d_model}"
        f"_seed-{config.seed}"
    )


def resolve_run_dir(config: TrainConfig) -> Path:
    if config.run_dir is not None:
        return Path(config.run_dir)
    run_name = config.run_name or default_run_name(config)
    return Path(config.results_root) / "runs" / run_name


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def select_amp_dtype(amp: str, device: torch.device):
    if device.type != "cuda" or amp == "disabled":
        return None
    if amp == "bf16":
        return torch.bfloat16
    if amp == "fp16":
        return torch.float16
    if amp == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Unsupported amp mode {amp!r}")


def maybe_compile(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        return model
    return torch.compile(model)


def build_model(config: TrainConfig, bundle: dict[str, Any]) -> MovementChoiceModel:
    token_dim = len(bundle["token_feature_names"])
    candidate_dim = len(bundle["candidate_feature_names"])
    candidate_valid_dim = len(bundle["candidate_raster_valid_feature_names"])

    if config.d_model % config.num_heads != 0:
        raise ValueError(f"d_model={config.d_model} must be divisible by num_heads={config.num_heads}")

    candidate_encoder = CandidateEncoder(
        token_dim=token_dim,
        candidate_dim=candidate_dim,
        candidate_valid_dim=candidate_valid_dim,
        d_model=config.d_model,
        hidden=config.hidden,
        dropout=config.dropout,
    )

    if config.history_module == "choice":
        history_module = ChoiceHistory(
            d_model=config.d_model,
            event_hidden=config.hidden,
            num_history_layers=config.num_history_layers,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )
    elif config.history_module == "moveformer":
        history_module = MoveFormerHistory(
            token_dim=token_dim,
            d_model=config.d_model,
            num_history_layers=config.num_history_layers,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )
    else:
        raise ValueError(f"Unsupported history module {config.history_module!r}")

    if config.forecast_head == "simple":
        forecast_head = SimpleChoiceForecastHead(
            d_model=config.d_model,
            hidden=config.hidden,
            dropout=config.dropout,
        )
    elif config.forecast_head == "attention":
        forecast_head = AttentionChoiceForecastHead(
            d_model=config.d_model,
            hidden=config.hidden,
            dropout=config.dropout,
        )
    else:
        raise ValueError(f"Unsupported forecast head {config.forecast_head!r}")

    return MovementChoiceModel(
        candidate_encoder=candidate_encoder,
        history_module=history_module,
        forecast_head=forecast_head,
        use_proposal_offset=config.use_proposal_offset,
    )


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = dict(batch)
    for key in TENSOR_BATCH_KEYS:
        moved[key] = batch[key].to(device, non_blocking=True)
    return moved


def make_optimizer(model: torch.nn.Module, config: TrainConfig, device: torch.device):
    kwargs = {
        "lr": config.lr,
        "weight_decay": config.weight_decay,
    }
    if device.type == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(model.parameters(), **kwargs)
    except TypeError:
        kwargs.pop("fused", None)
        return torch.optim.AdamW(model.parameters(), **kwargs)


def autocast_context(device: torch.device, amp_dtype):
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def _valid_weight(batch: dict[str, Any]) -> int:
    return int(batch["step_mask"].sum().item())


def run_epoch(
    *,
    model: torch.nn.Module,
    loader,
    optimizer,
    device: torch.device,
    amp_dtype,
    train: bool,
    max_batches: int | None,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_weight = 0
    total_batches = 0
    start_time = time.time()
    scaler_enabled = amp_dtype == torch.float16 and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        weight = max(_valid_weight(batch), 1)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, amp_dtype):
            outputs = model(
                token_features=batch["token_features"],
                candidate_features=batch["candidate_features"],
                candidate_raster_valid=batch["candidate_raster_valid"],
                candidate_proposal_features=batch["candidate_proposal_features"],
                candidate_mask=batch["candidate_mask"],
                target_index=batch["target_index"],
                step_mask=batch["step_mask"],
            )
            loss = masked_choice_loss(
                scores=outputs["scores"],
                target_index=batch["target_index"],
                step_mask=batch["step_mask"],
                candidate_mask=batch["candidate_mask"],
            )

        if train:
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        loss_value = float(loss.detach().item())
        total_loss += loss_value * weight
        total_weight += weight
        total_batches += 1

    elapsed = max(time.time() - start_time, 1e-6)
    avg_loss = total_loss / max(total_weight, 1)
    return {
        "loss": avg_loss,
        "batches": total_batches,
        "weight": total_weight,
        "steps_per_second": total_weight / elapsed,
        "batches_per_second": total_batches / elapsed if total_batches else 0.0,
        "epoch_seconds": elapsed,
    }


def save_json(path: Path, payload: dict[str, Any]):
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")


def append_jsonl(path: Path, payload: dict[str, Any]):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(payload), sort_keys=True) + "\n")


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def prepare_config(raw_config: dict[str, Any] | TrainConfig) -> TrainConfig:
    config = raw_config if isinstance(raw_config, TrainConfig) else TrainConfig(**raw_config)
    if config.smoke_test:
        config.max_epochs = min(config.max_epochs, 1)
        config.max_train_batches = 2 if config.max_train_batches is None else min(config.max_train_batches, 2)
        config.max_val_batches = 1 if config.max_val_batches is None else min(config.max_val_batches, 1)
        if config.num_workers > 0:
            config.loader_prefetch_factor = min(config.loader_prefetch_factor, 1)
        config.wandb_mode = "disabled"
    config.timescale = canonical_timescale_label(config.timescale)
    if config.batch_size <= 0:
        config.batch_size = recommended_batch_size(config.seq_len)
    if config.run_name is None:
        config.run_name = default_run_name(config)
    config.run_dir = str(resolve_run_dir(config))
    return config


def discover_manifests(studies_root: Path, timescale: str):
    manifest_paths_by_timescale = discover_point_store_manifests(
        studies_root=studies_root,
        selected_timescales_s=[parse_timescale(timescale)],
    )
    step_time_s = parse_timescale(timescale)
    if step_time_s not in manifest_paths_by_timescale:
        raise ValueError(f"No manifests found for timescale {timescale}")
    return manifest_paths_by_timescale[step_time_s]


def build_bundle(config: TrainConfig):
    manifest_paths = discover_manifests(Path(config.studies_root), config.timescale)
    return build_timescale_bundle(
        manifest_paths,
        seq_len=config.seq_len,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        loader_prefetch_factor=config.loader_prefetch_factor,
        val_max_windows_per_study=config.val_max_windows_per_study,
        val_sample_seed=config.val_sample_seed,
    )


def write_checkpoint(path: Path, *, model, optimizer, epoch: int, best_val_loss: float, best_epoch: int, metrics: dict[str, Any], config: TrainConfig):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "metrics": metrics,
            "config": asdict(config),
        },
        path,
    )


def run_training(raw_config: dict[str, Any] | TrainConfig):
    config = prepare_config(raw_config)
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "history.jsonl"
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "config.json"
    if config.resume == "never" and history_path.exists():
        history_path.unlink()

    save_json(config_path, asdict(config))

    if summary_path.exists() and config.resume == "auto":
        summary = json.loads(summary_path.read_text())
        if summary.get("completed"):
            return summary

    seed_everything(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = select_device(config.device)
    bundle = build_bundle(config)
    bundle_summary = describe_bundle(bundle)
    save_json(run_dir / "bundle.json", bundle_summary)

    model = build_model(config, bundle).to(device)
    model = maybe_compile(model, config.torch_compile)
    optimizer = make_optimizer(model, config, device)

    last_ckpt = checkpoints_dir / "last.ckpt"
    best_ckpt = checkpoints_dir / "best.ckpt"
    start_epoch = 0
    last_epoch = -1
    best_val_loss = math.inf
    best_epoch = -1
    epochs_without_improvement = 0

    if config.resume in {"auto", "always"} and last_ckpt.exists():
        checkpoint = load_checkpoint(last_ckpt, model, optimizer)
        start_epoch = int(checkpoint["epoch"]) + 1
        last_epoch = start_epoch - 1
        best_val_loss = float(checkpoint.get("best_val_loss", math.inf))
        best_epoch = int(checkpoint.get("best_epoch", -1))
        epochs_without_improvement = max(start_epoch - max(best_epoch, 0) - 1, 0)

    amp_dtype = select_amp_dtype(config.amp, device)
    logger = WandbLogger(config)
    start_time = time.time()
    last_metrics = None

    summary = {
        "completed": False,
        "run_dir": str(run_dir),
        "run_name": config.run_name,
        "bundle": bundle_summary,
        "config": asdict(config),
    }

    try:
        for epoch in range(start_epoch, config.max_epochs):
            last_epoch = epoch
            train_metrics = run_epoch(
                model=model,
                loader=bundle["train_loader"],
                optimizer=optimizer,
                device=device,
                amp_dtype=amp_dtype,
                train=True,
                max_batches=config.max_train_batches,
            )
            val_metrics = run_epoch(
                model=model,
                loader=bundle["val_loader"],
                optimizer=optimizer,
                device=device,
                amp_dtype=amp_dtype,
                train=False,
                max_batches=config.max_val_batches,
            ) if bundle["val_loader"] is not None else {"loss": float("nan"), "batches": 0, "weight": 0, "steps_per_second": 0.0, "batches_per_second": 0.0, "epoch_seconds": 0.0}

            metrics = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_steps_per_second": train_metrics["steps_per_second"],
                "val_steps_per_second": val_metrics["steps_per_second"],
                "train_epoch_seconds": train_metrics["epoch_seconds"],
                "val_epoch_seconds": val_metrics["epoch_seconds"],
            }
            last_metrics = metrics
            append_jsonl(history_path, metrics)
            logger.log(metrics, step=epoch)

            improved = val_metrics["loss"] < (best_val_loss - config.min_delta)
            if improved:
                best_val_loss = float(val_metrics["loss"])
                best_epoch = epoch
                epochs_without_improvement = 0
                if config.save_best:
                    write_checkpoint(
                        best_ckpt,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                        best_epoch=best_epoch,
                        metrics=metrics,
                        config=config,
                    )
            else:
                epochs_without_improvement += 1

            if config.save_last:
                write_checkpoint(
                    last_ckpt,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    best_epoch=best_epoch,
                    metrics=metrics,
                    config=config,
                )

            if epochs_without_improvement >= config.patience:
                break

        summary.update(
            {
                "completed": True,
                "epochs_ran": last_epoch + 1 if last_epoch >= 0 else 0,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "last_epoch": last_epoch,
                "wall_time_seconds": time.time() - start_time,
                "best_checkpoint": str(best_ckpt) if best_ckpt.exists() else None,
                "last_checkpoint": str(last_ckpt) if last_ckpt.exists() else None,
                "last_metrics": last_metrics,
                "stopped_early": epochs_without_improvement >= config.patience,
            }
        )
        save_json(summary_path, summary)
        logger.finish(summary)
        return summary
    except Exception:
        save_json(summary_path, summary)
        logger.finish(summary)
        raise


def run_profile(raw_config: dict[str, Any] | TrainConfig, *, batch_sizes: list[int]):
    config = prepare_config(raw_config)
    profile_dir = Path(config.run_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    results = []
    payload = {
        "config": asdict(config),
        "results": results,
    }
    for batch_size in batch_sizes:
        trial_config = TrainConfig(**asdict(config))
        trial_config.batch_size = int(batch_size)
        trial_config.run_name = f"{config.run_name}-profile-bs{batch_size}"
        trial_config.run_dir = str(profile_dir / f"bs{batch_size}")
        trial_config.smoke_test = True
        trial_config.resume = "never"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started_at = time.time()
        try:
            summary = run_training(trial_config)
            peak_cuda_memory_allocated_mb = None
            peak_cuda_memory_reserved_mb = None
            if torch.cuda.is_available():
                peak_cuda_memory_allocated_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                peak_cuda_memory_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
            result = {
                "batch_size": batch_size,
                "status": "ok",
                "best_val_loss": summary.get("best_val_loss"),
                "last_metrics": summary.get("last_metrics"),
                "wall_time_seconds": time.time() - started_at,
                "run_dir": summary.get("run_dir"),
                "best_checkpoint": summary.get("best_checkpoint"),
                "last_checkpoint": summary.get("last_checkpoint"),
                "peak_cuda_memory_allocated_mb": peak_cuda_memory_allocated_mb,
                "peak_cuda_memory_reserved_mb": peak_cuda_memory_reserved_mb,
            }
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            peak_cuda_memory_allocated_mb = None
            peak_cuda_memory_reserved_mb = None
            if torch.cuda.is_available():
                peak_cuda_memory_allocated_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                peak_cuda_memory_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
                torch.cuda.empty_cache()
            result = {
                "batch_size": batch_size,
                "status": "oom",
                "wall_time_seconds": time.time() - started_at,
                "peak_cuda_memory_allocated_mb": peak_cuda_memory_allocated_mb,
                "peak_cuda_memory_reserved_mb": peak_cuda_memory_reserved_mb,
            }
        results.append(result)
        save_json(profile_dir / "profile.json", payload)
        print(json.dumps(_jsonable(result), sort_keys=True), flush=True)
    save_json(profile_dir / "profile.json", payload)
    return payload


def build_parser():
    parser = argparse.ArgumentParser(description="Train movement choice models")
    parser.add_argument("--mode", choices=["train", "profile"], default="train")
    parser.add_argument("--studies-root", default=TrainConfig.studies_root)
    parser.add_argument("--results-root", default=TrainConfig.results_root)
    parser.add_argument("--run-name")
    parser.add_argument("--run-dir")
    parser.add_argument("--timescale", choices=sorted(TIMESCALE_TO_SECONDS), default=TrainConfig.timescale)
    parser.add_argument("--seq-len", type=int, choices=[32, 64, 128], default=TrainConfig.seq_len)
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--loader-prefetch-factor", type=int, default=TrainConfig.loader_prefetch_factor)
    parser.add_argument("--val-max-windows-per-study", type=int, default=TrainConfig.val_max_windows_per_study)
    parser.add_argument("--val-sample-seed", type=int, default=TrainConfig.val_sample_seed)
    parser.add_argument("--history-module", choices=["choice", "moveformer"], default=TrainConfig.history_module)
    parser.add_argument("--forecast-head", choices=["simple", "attention"], default=TrainConfig.forecast_head)
    parser.add_argument("--d-model", type=int, default=TrainConfig.d_model)
    parser.add_argument("--hidden", type=int, default=TrainConfig.hidden)
    parser.add_argument("--dropout", type=float, default=TrainConfig.dropout)
    parser.add_argument("--num-history-layers", type=int, default=TrainConfig.num_history_layers)
    parser.add_argument("--num-heads", type=int, default=TrainConfig.num_heads)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--min-delta", type=float, default=TrainConfig.min_delta)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=TrainConfig.device)
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "disabled"], default=TrainConfig.amp)
    parser.add_argument("--torch-compile", action="store_true")
    parser.add_argument("--resume", choices=["auto", "never", "always"], default=TrainConfig.resume)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=TrainConfig.wandb_mode)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-tags", nargs="*", default=[])
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--profile-batch-sizes", type=int, nargs="*", default=[64, 32, 16, 8, 4, 2, 1])
    return parser


def config_from_args(args) -> TrainConfig:
    return TrainConfig(
        studies_root=args.studies_root,
        results_root=args.results_root,
        run_name=args.run_name,
        run_dir=args.run_dir,
        timescale=args.timescale,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        loader_prefetch_factor=args.loader_prefetch_factor,
        val_max_windows_per_study=args.val_max_windows_per_study,
        val_sample_seed=args.val_sample_seed,
        history_module=args.history_module,
        forecast_head=args.forecast_head,
        d_model=args.d_model,
        hidden=args.hidden,
        dropout=args.dropout,
        num_history_layers=args.num_history_layers,
        num_heads=args.num_heads,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
        device=args.device,
        amp=args.amp,
        torch_compile=args.torch_compile,
        resume=args.resume,
        wandb_mode=args.wandb_mode,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group,
        wandb_tags=tuple(args.wandb_tags),
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        smoke_test=args.smoke_test,
    )


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    if args.mode == "profile":
        result = run_profile(config, batch_sizes=args.profile_batch_sizes)
    else:
        result = run_training(config)
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
