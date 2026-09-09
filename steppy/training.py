import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from movebench.geometry import LOCAL_GEOMETRY

from steppy.decoder import MovementKernelDecoder, build_decoder
from steppy.metrics import grid_energy_scores
from steppy.model import (
    MODEL_DIM,
    Steppy,
    TrajectoryBackbone,
    build_transformer_encoder,
)
from steppy.sequence import StepSequenceBuilder, StepSequenceLayout
from steppy.taxonomy import TAXONOMY_RANKS


CHECKPOINT_VERSION = 12


def configured_timescales(args):
    return tuple(getattr(args, "timescales", None) or (args.timescale,))


def timescale_args(args, timescale):
    current = copy(args)
    current.timescale = timescale
    sequence_lens = getattr(args, "sequence_lens", None)
    if sequence_lens:
        current.sequence_len = int(sequence_lens[timescale])
    return current


def build_model(dataset, taxonomy, args, device):
    height, width = dataset.output_hw
    hidden_dim = MODEL_DIM
    horizon_conditioning = bool(getattr(args, "timescales", None))
    taxon_rank_tokens = getattr(args, "taxon_rank_tokens", False)
    taxon_tokens = len(TAXONOMY_RANKS) if taxon_rank_tokens else 1
    layout = StepSequenceLayout(
        prefix_len=taxon_tokens + 1 + int(horizon_conditioning),
    )
    sequence_builder = StepSequenceBuilder(
        d_model=hidden_dim,
        layout=layout,
        mask_hw=(height, width),
        max_timesteps=args.sequence_len,
        num_taxonomy_nodes=taxonomy.num_nodes,
        next_location_encoding=args.next_location_encoding,
        horizon_conditioning=horizon_conditioning,
        taxon_rank_tokens=taxon_rank_tokens,
    )

    classifier_weight = (
        sequence_builder.loc_token_embed.weight
        if args.decoder == "linear"
        and args.next_location_encoding == "categorical"
        else None
    )
    movement_initial_meters_per_pixel = 1.0
    if args.decoder == "movement" and args.movement_length_units == "meters":
        movement_initial_meters_per_pixel = median(
            float(pixel_size) for pixel_size in dataset.pixel_sizes_m
        )

    decoder = build_decoder(
        args.decoder,
        hidden_dim,
        (height, width),
        classifier_weight=classifier_weight,
        num_categorical_filters=args.num_categorical_filters,
        movement_filter_bank=args.movement_filter_bank,
        movement_length_units=args.movement_length_units,
        movement_length_parameterization=args.movement_length_parameterization,
        movement_initial_meters_per_pixel=movement_initial_meters_per_pixel,
        movement_continuous_pdf=getattr(
            args, "movement_continuous_pdf", False
        ),
    )
    transformer = build_transformer_encoder(
        d_model=hidden_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        spatial_position_encoding=getattr(args, "spatial_position_encoding", "none"),
    )
    backbone = TrajectoryBackbone(sequence_builder, transformer)

    return Steppy(backbone, decoder).to(device)


def endpoint_grid_energy_loss(out, batch, output_hw):
    mask = out["loss_mask"]
    positions = torch.arange(mask.shape[1], device=mask.device)
    timesteps = torch.where(mask, positions, -1).max(dim=1).values
    if (timesteps < 0).any():
        raise ValueError("energy loss requires one supervised endpoint per window")
    rows = torch.arange(len(timesteps), device=mask.device)
    if "loss_logits" in out:
        endpoint_rows = mask.sum(1).cumsum(0) - 1
        logits = out["loss_logits"][endpoint_rows]
    else:
        logits = out["next_step_logits"][rows, timesteps]
    probs = torch.softmax(logits.double(), dim=-1).reshape(
        len(rows), *output_hw
    )
    pixel_size_m = batch["scale_features"].exp().squeeze(-1).to(mask.device)
    target_xy_pixels = batch["target_xy_m"].to(mask.device) / pixel_size_m[:, None]
    scores = grid_energy_scores(
        probs,
        target_xy_pixels,
        torch.ones_like(pixel_size_m),
    )
    return scores.mean().to(logits.dtype)


def forward_batch(
    model,
    batch,
    device,
    *,
    use_amp=False,
    amp_dtype=torch.bfloat16,
    loss_last_n=0,
    movement_wta_loss=False,
):
    """Use untruncated length/bearing densities for continuous-PDF training.

    Evaluation uses cell probabilities conditioned on the finite grid, so its
    NLL is not directly comparable to the continuous training NLL.
    """
    batch = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    B, _ = batch["real_mask"].shape
    continuous_pdf_loss = (
        isinstance(model.decoder, MovementKernelDecoder)
        and model.decoder.continuous_pdf
        and model.training
    )
    real_mask = batch["real_mask"].bool()
    loss_mask = real_mask.clone()
    if loss_last_n:
        loss_mask &= real_mask.cumsum(1) > real_mask.sum(1, True) - loss_last_n
    if loss_last_n or continuous_pdf_loss:
        batch_indices, timestep_indices = loss_mask.nonzero(as_tuple=True)
    target_loc_rowmajor = batch["target_loc_rowmajor"]
    if target_loc_rowmajor.ndim == 1:
        target_loc_rowmajor = target_loc_rowmajor[None, :].expand(B, -1)
    target_loc_rowmajor = target_loc_rowmajor.long()
    batch["target_loc_rowmajor"] = target_loc_rowmajor
    with torch.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=use_amp,
    ):
        if loss_last_n or continuous_pdf_loss:
            out = model.forward_selected(
                batch,
                batch_indices,
                timestep_indices,
                return_components=movement_wta_loss,
                continuous_pdf_loss=continuous_pdf_loss,
            )
        else:
            out = model(batch, return_components=movement_wta_loss)
        out["target_loc_rowmajor"] = target_loc_rowmajor
        out["loss_mask"] = loss_mask
        if movement_wta_loss:
            target_log_probs = out["target_component_log_probs"]
            log_mixture = out["log_mixture"]
            if not (loss_last_n or continuous_pdf_loss):
                target_log_probs = target_log_probs[loss_mask]
                log_mixture = log_mixture[loss_mask]
            winners = target_log_probs.argmax(dim=1, keepdim=True)
            out["loss"] = -(
                target_log_probs.gather(1, winners)
                + log_mixture.gather(1, winners)
            ).mean()
        elif continuous_pdf_loss:
            out["loss"] = -torch.logsumexp(
                out["target_component_log_probs"] + out["log_mixture"],
                dim=1,
            ).mean()
        else:
            loss_fn = F.nll_loss if isinstance(
                model.decoder, MovementKernelDecoder
            ) else F.cross_entropy
            loss_logits = (
                out["next_step_logits"]
                if loss_last_n
                else out["next_step_logits"][loss_mask]
            )
            loss_targets = (
                target_loc_rowmajor[batch_indices, timestep_indices]
                if loss_last_n
                else target_loc_rowmajor[loss_mask]
            )
            if loss_last_n:
                out["loss_logits"] = loss_logits
            out["loss"] = loss_fn(loss_logits, loss_targets)
    return out


@contextmanager
def atomic_file(path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False, **kwargs
        ) as file:
            temp_path = Path(file.name)
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def atomic_torch_save(path, data):
    with atomic_file(path) as file:
        torch.save(data, file)


def replace_hardlink(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.parent / f".{target.name}.{uuid.uuid4().hex}"
    try:
        os.link(source, temp)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def load_checkpoint(path):
    path = Path(path).resolve()
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint format: {path}")
    if (
        checkpoint.get("geometry") != LOCAL_GEOMETRY
        or checkpoint.get("config", {}).get("geometry") != LOCAL_GEOMETRY
    ):
        raise ValueError(f"checkpoint geometry mismatch: {path}")
    return path, checkpoint


def save_checkpoint(
    path,
    model,
    optimizer,
    taxonomy,
    config,
    *,
    step,
    train_dataset_size,
    ema_model=None,
):
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "geometry": LOCAL_GEOMETRY,
        "step": int(step),
        "train_dataset_size": (
            {key: int(value) for key, value in train_dataset_size.items()}
            if isinstance(train_dataset_size, dict)
            else int(train_dataset_size)
        ),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
        "config": {**config, "geometry": LOCAL_GEOMETRY},
        "taxonomy": taxonomy.to_dict(),
        "optimizer": optimizer.state_dict(),
        "model": model.state_dict(),
    }
    if ema_model is not None:
        checkpoint["ema_model"] = ema_model
    atomic_torch_save(path, checkpoint)


def restore_checkpoint(checkpoint, model, optimizer=None, use_ema=False):
    state = (
        checkpoint["ema_model"]
        if use_ema and "ema_model" in checkpoint
        else checkpoint["model"]
    )
    model.load_state_dict(state)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])


def write_json(path, data):
    with atomic_file(path, mode="w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def append_jsonl(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
