from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from steppy.artifacts import (
    CHECKPOINT_FORMAT,
    artifact_identities,
    replace_link,
    save_torch,
    sha256,
)
from steppy.config import ROOT, validate_config
from steppy.data import MODEL_FIELDS
from steppy.model import GaussianFourierModel
from steppy.taxonomy import TaxonomyVocabulary


def build_model(config, taxonomy, device):
    return GaussianFourierModel(taxonomy.num_nodes, **config["model"]).to(device)


def initialize_ema(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def update_ema(ema, model, decay):
    parameters = dict(model.named_parameters())
    for name, value in model.state_dict().items():
        if name in parameters:
            ema[name].mul_(decay).add_(value.detach(), alpha=1 - decay)
        else:
            ema[name].copy_(value)


def optimizer_for(model, config, device):
    return torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        fused=device.type == "cuda",
    )


def model_batch(batch, device):
    return {key: batch[key].to(device, non_blocking=True) for key in MODEL_FIELDS}


def query_loss(logits, targets, mask):
    return F.cross_entropy(logits[mask], targets[mask])


def train_update(model, optimizer, ema, batch, config, device):
    optimizer.zero_grad(set_to_none=True)
    inputs = model_batch(batch, device)
    targets = batch["target_cells"].to(device, non_blocking=True)
    mask = batch["query_mask"].to(device, non_blocking=True)
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(inputs)
        loss = query_loss(logits, targets, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training loss")
    loss.backward()
    optimizer.step()
    update_ema(ema, model, config["training"]["ema_decay"])
    return float(loss.detach()), int(mask.sum())


def training_loader(dataset, config, start_step):
    t = config["training"]
    # Samples use only Random(f"seed:index"); worker RNG never defines examples.
    # A private generator prevents iterator construction from consuming dropout RNG.
    generator = torch.Generator().manual_seed(t["seed"])
    kwargs = dict(
        batch_size=None,
        sampler=range(start_step, t["max_steps"]),
        num_workers=t["num_workers"],
        pin_memory=t["pin_memory"],
        generator=generator,
    )
    if t["num_workers"]:
        kwargs.update(
            persistent_workers=t["persistent_workers"],
            prefetch_factor=t["prefetch_factor"],
        )
    return DataLoader(dataset, **kwargs)


def runtime_provenance(device):
    files = [
        *sorted((ROOT / "steppy").glob("*.py")),
        *(ROOT / name for name in ("train.py", "validate.py", "full_evaluate.py")),
    ]
    return {
        "source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_files": {str(path.relative_to(ROOT)): sha256(path) for path in files},
        "movebench": json.loads((ROOT / "movebench.lock.json").read_text()),
        "environment_lock_sha256": sha256(ROOT / "environment/requirements.lock"),
        "versions": {
            name: version(name)
            for name in ("torch", "numpy", "pyproj", "PyYAML", "wandb", "pandas")
        },
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "backend": {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        },
        "initialization": "pytorch-defaults-cleaned-modules",
    }


def checkpoint_payload(
    model,
    optimizer,
    ema,
    step,
    config,
    taxonomy,
    identities,
    provenance,
    run_identity,
    logging_ids,
    selection,
):
    return {
        "format": CHECKPOINT_FORMAT,
        "step": step,
        "config": deepcopy(config),
        "model": model.state_dict(),
        "ema": ema,
        "optimizer": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all()
            if next(model.parameters()).device.type == "cuda"
            else []
        ),
        "taxonomy": taxonomy.to_dict(),
        "identities": identities,
        "provenance": provenance,
        "run_identity": run_identity,
        "logging_ids": logging_ids,
        "selection": selection,
    }


def save_checkpoint(run_dir, payload):
    path = Path(run_dir) / "checkpoints" / f"step_{payload['step']}.pt"
    if path.exists():
        raise FileExistsError(f"completed-step checkpoint is immutable: {path}")
    save_torch(path, payload)
    replace_link(path, path.with_name("last.pt"))
    return path


def load_resume(path, *, data_paths=None):
    path = Path(path)
    checkpoint = (
        torch.load(path, map_location="cpu", weights_only=False)
        if path.exists()
        else None
    )
    if path.name == "last.pt":
        snapshots = [
            p
            for p in path.parent.glob("step_*.pt")
            if p.stem.removeprefix("step_").isdigit()
        ]
        latest = max(snapshots, key=lambda p: int(p.stem[5:]), default=None)
        if latest is not None and (
            checkpoint is None or int(latest.stem[5:]) > checkpoint["step"]
        ):
            # The immutable snapshot may have been published just before interruption.
            run_identity = checkpoint["run_identity"] if checkpoint is not None else None
            del checkpoint
            checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
            if run_identity is not None and checkpoint["run_identity"] != run_identity:
                raise ValueError("newer checkpoint belongs to a different run")
            path = latest
    if checkpoint is None:
        raise FileNotFoundError(path)
    required = {
        "format",
        "step",
        "config",
        "model",
        "ema",
        "optimizer",
        "torch_rng_state",
        "cuda_rng_states",
        "taxonomy",
        "identities",
        "provenance",
        "run_identity",
        "logging_ids",
        "selection",
    }
    if set(checkpoint) != required or checkpoint["format"] != CHECKPOINT_FORMAT:
        raise ValueError("resume requires a complete current-format checkpoint")
    if data_paths:
        checkpoint["config"]["data"].update(data_paths)
    checkpoint["config"] = validate_config(checkpoint["config"])
    if (
        type(checkpoint["step"]) is not int
        or not 0 <= checkpoint["step"] <= checkpoint["config"]["training"]["max_steps"]
        or (path.stem.startswith("step_") and path.stem != f"step_{checkpoint['step']}")
    ):
        raise ValueError("invalid completed-step count")
    if checkpoint["identities"] != artifact_identities(checkpoint["config"]):
        raise ValueError("resume artifact identities changed")
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint["taxonomy"])
    if taxonomy.csv_sha256 != checkpoint["identities"]["taxonomy_csv"]:
        raise ValueError("resume taxonomy identity mismatch")
    return checkpoint, taxonomy


def restore_training(checkpoint, model, optimizer):
    model.load_state_dict(checkpoint["model"], strict=True)
    # Validate EMA independently; raw weights remain the training state.
    if checkpoint["ema"].keys() != model.state_dict().keys():
        raise ValueError("invalid EMA state")
    for name, value in checkpoint["ema"].items():
        if (
            value.shape != model.state_dict()[name].shape
            or value.dtype != model.state_dict()[name].dtype
        ):
            raise ValueError(f"invalid EMA tensor: {name}")
    optimizer.load_state_dict(checkpoint["optimizer"])
    device = next(model.parameters()).device
    ema = {name: value.to(device).clone() for name, value in checkpoint["ema"].items()}
    torch.set_rng_state(checkpoint["torch_rng_state"])
    if device.type == "cuda":
        if len(checkpoint["cuda_rng_states"]) != torch.cuda.device_count():
            raise ValueError("resume requires the same number of CUDA RNG streams")
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    return ema
