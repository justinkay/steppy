import json
import os
import tempfile
import uuid
from collections import Counter
from contextlib import contextmanager
from copy import copy
from itertools import count, islice
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from movebench.geometry import LOCAL_GEOMETRY
from torch.utils.data import BatchSampler, RandomSampler, WeightedRandomSampler

from steppy.decoder import MovementKernelDecoder, build_decoder
from steppy.metrics import grid_energy_scores
from steppy.model import (
    MODEL_DIM,
    AlignedHorizonSteppy,
    Steppy,
    TrajectoryBackbone,
    build_transformer_encoder,
)
from steppy.sequence import StepSequenceBuilder, StepSequenceLayout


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


def study_sampling_weights(dataset, alpha):
    study_ids = [
        dataset.meta[record.meta_idx]["study_id"] for record in dataset.windows
    ]
    counts = Counter(study_ids)
    return torch.tensor(
        [counts[study_id] ** (alpha - 1.0) for study_id in study_ids],
        dtype=torch.double,
    )


def shuffled_batches(
    dataset, batch_size, seed, start_step, study_sampling_alpha=1.0
):
    batches_per_cycle = (len(dataset) + batch_size - 1) // batch_size
    cycle, start_batch = divmod(start_step, batches_per_cycle)
    for cycle in count(cycle):
        generator = torch.Generator().manual_seed(seed + cycle)
        sampler = (
            RandomSampler(dataset, generator=generator)
            if study_sampling_alpha == 1.0
            else WeightedRandomSampler(
                study_sampling_weights(dataset, study_sampling_alpha),
                len(dataset),
                replacement=True,
                generator=generator,
            )
        )
        batches = BatchSampler(sampler, batch_size, drop_last=False)
        yield from islice(batches, start_batch, None)
        start_batch = 0


def build_model(dataset, taxonomy, args, device):
    height, width = dataset.output_hw
    hidden_dim = MODEL_DIM
    horizon_conditioning = bool(getattr(args, "timescales", None))
    layout = StepSequenceLayout(
        prefix_len=3 if horizon_conditioning else 2,
    )
    sequence_builder = StepSequenceBuilder(
        d_model=hidden_dim,
        layout=layout,
        mask_hw=(height, width),
        max_timesteps=args.sequence_len,
        num_taxonomy_nodes=taxonomy.num_nodes,
        next_location_encoding=args.next_location_encoding,
        horizon_conditioning=horizon_conditioning,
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
    )
    transformer = build_transformer_encoder(
        d_model=hidden_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    )
    backbone = TrajectoryBackbone(sequence_builder, transformer)

    if getattr(args, "aligned_horizons", False):
        horizon_layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=args.n_heads,
            dim_feedforward=int(hidden_dim * args.mlp_ratio),
            dropout=args.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        horizon_transformer = torch.nn.TransformerEncoder(
            horizon_layer,
            num_layers=1,
            norm=torch.nn.LayerNorm(hidden_dim),
        )
        return AlignedHorizonSteppy(
            backbone,
            horizon_transformer,
            decoder,
            args.timescales,
        ).to(device)
    return Steppy(backbone, decoder).to(device)


def forward_aligned_batch(
    model,
    batch,
    device,
    *,
    use_amp=False,
    amp_dtype=torch.bfloat16,
    loss_last_n=0,
    movement_wta_loss=False,
):
    moved = {
        "horizons": batch["horizons"],
        "endpoint_mask": batch["endpoint_mask"].to(
            device, non_blocking=True
        ),
    }
    moved["contexts"] = {
        horizon: {
            key: value.to(device, non_blocking=True)
            for key, value in context.items()
        }
        for horizon, context in batch["contexts"].items()
    }
    moved["targets"] = {
        horizon: {
            key: target[key].to(device, non_blocking=True)
            for key in ("target_valid", "target_loc_rowmajor")
        }
        for horizon, target in batch["targets"].items()
    }
    horizons = tuple(batch["horizons"])
    endpoint_mask = moved["endpoint_mask"].bool()
    target_valid = torch.stack(
        [moved["targets"][horizon]["target_valid"] for horizon in horizons],
        dim=2,
    ).bool()
    context_available = torch.stack(
        [moved["contexts"][h]["context_available"] for h in horizons],
        dim=2,
    ).bool()
    loss_mask = endpoint_mask.unsqueeze(2) & target_valid & context_available
    if loss_last_n:
        last_endpoints = endpoint_mask.cumsum(1) > (
            endpoint_mask.sum(1, keepdim=True) - loss_last_n
        )
        loss_mask &= last_endpoints.unsqueeze(2)
    targets = torch.stack(
        [
            moved["targets"][horizon]["target_loc_rowmajor"]
            for horizon in horizons
        ],
        dim=2,
    ).long()

    with torch.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=use_amp,
    ):
        out = model(moved, return_components=movement_wta_loss)
        losses = {}
        for horizon_index, horizon in enumerate(horizons):
            horizon_mask = loss_mask[:, :, horizon_index]
            if not horizon_mask.any():
                continue
            if movement_wta_loss:
                target_log_probs = out["target_component_log_probs"][
                    :, :, horizon_index
                ][horizon_mask]
                log_mixture = out["log_mixture"][:, :, horizon_index][
                    horizon_mask
                ]
                winners = target_log_probs.argmax(dim=1, keepdim=True)
                losses[horizon] = -(
                    target_log_probs.gather(1, winners)
                    + log_mixture.gather(1, winners)
                ).mean()
            else:
                loss_fn = (
                    F.nll_loss
                    if isinstance(model.decoder, MovementKernelDecoder)
                    else F.cross_entropy
                )
                losses[horizon] = loss_fn(
                    out["next_step_logits"][:, :, horizon_index][horizon_mask],
                    targets[:, :, horizon_index][horizon_mask],
                )
        out["loss"] = torch.stack(tuple(losses.values())).mean()
        out["losses"] = losses
        out["loss_mask"] = loss_mask
        out["target_loc_rowmajor"] = targets
    return out


def endpoint_grid_energy_loss(out, batch, output_hw):
    mask = out["loss_mask"]
    positions = torch.arange(mask.shape[1], device=mask.device)
    timesteps = torch.where(mask, positions, -1).max(dim=1).values
    if (timesteps < 0).any():
        raise ValueError("energy loss requires one supervised endpoint per window")
    rows = torch.arange(len(timesteps), device=mask.device)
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


def aligned_horizon_view(batch, out, horizon):
    """Select one supervised horizon in the ordinary evaluation shape."""
    horizon_index = tuple(batch["horizons"]).index(horizon)
    mask = out["loss_mask"][:, :, horizon_index]
    cpu_mask = mask.cpu()
    context = batch["contexts"][horizon]
    target = batch["targets"][horizon]
    context_real = context["real_mask"][cpu_mask]
    query_timestep = context_real.sum(1).long() - 1
    row = torch.arange(len(query_timestep))
    movement = context["movement_features"][cpu_mask]
    selected = {
        "real_mask": torch.ones((len(row), 1), dtype=torch.bool),
        "target_loc_rowmajor": target["target_loc_rowmajor"][cpu_mask, None],
        "target_xy_m": target["target_xy_m"][cpu_mask],
        "movement_features": movement[row, query_timestep, None],
        "scale_features": context["scale_features"][cpu_mask],
        "point_id_start": batch["point_id_start"][cpu_mask],
        "study_id": [
            batch["study_id"][batch_index][endpoint_index]
            for batch_index, endpoint_index in cpu_mask.nonzero().tolist()
        ],
    }
    selected_out = {
        "loss": out["losses"][horizon],
        "loss_mask": torch.ones(
            (len(row), 1), dtype=torch.bool, device=mask.device
        ),
        "query_hidden": out["query_hidden"][:, :, horizon_index][mask, None],
        "next_step_logits": out["next_step_logits"][:, :, horizon_index][
            mask, None
        ],
        "next_step_heatmaps": out["next_step_heatmaps"][:, :, horizon_index][
            mask, None
        ],
    }
    return selected, selected_out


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
    batch = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    B, _ = batch["real_mask"].shape
    real_mask = batch["real_mask"].bool()
    loss_mask = batch.get("loss_boundary_mask", real_mask).bool() & real_mask
    if loss_last_n:
        loss_mask &= real_mask.cumsum(1) > real_mask.sum(1, True) - loss_last_n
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
        out = model(batch, return_components=movement_wta_loss)
        out["target_loc_rowmajor"] = target_loc_rowmajor
        out["loss_mask"] = loss_mask
        if movement_wta_loss:
            target_log_probs = out["target_component_log_probs"][loss_mask]
            winners = target_log_probs.argmax(dim=1, keepdim=True)
            out["loss"] = -(
                target_log_probs.gather(1, winners)
                + out["log_mixture"][loss_mask].gather(1, winners)
            ).mean()
        else:
            loss_fn = F.nll_loss if isinstance(
                model.decoder, MovementKernelDecoder
            ) else F.cross_entropy
            out["loss"] = loss_fn(
                out["next_step_logits"][loss_mask],
                target_loc_rowmajor[loss_mask],
            )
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
