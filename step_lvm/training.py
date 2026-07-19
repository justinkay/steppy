import json
import os
import tempfile
import uuid
from pathlib import Path

import torch
from einops import rearrange
from torch.utils.data import Sampler

from step_lvm.model import (
    AlphaEarthViTCStem,
    AlphaEarthViTPatchStem,
    StepLVMAutoregressiveTransformer,
    StepLVMSpacetimeEmbedding,
    VITC_HIDDEN_DIM,
    make_step_lvm_attention_mask,
)


MODEL_KEYS = ("image_stem", "seq_embedder", "step_lvm_model")
CHECKPOINT_VERSION = 2
MAX_ATTENTION_MASK_CACHE = 4
_ATTENTION_MASK_CACHE = {}
_ATTENTION_MASK_CACHE_ORDER = []


class EpochShuffleSampler(Sampler):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch, start_index=0):
        self.epoch = int(epoch)
        self.start_index = int(start_index)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        yield from indices[self.start_index :]

    def __len__(self):
        return len(self.dataset) - self.start_index


def _append_map_validity_channel(x, map_valid):
    return torch.cat([x, map_valid.to(x.dtype)], dim=2)


def build_model_parts(
    batch,
    taxonomy,
    device,
    *,
    n_heads,
    n_layers,
    mlp_ratio,
    dropout,
    image_stem="vit_patch",
    vit_patch_size=16,
    max_timesteps=None,
):
    image = _append_map_validity_channel(batch["x"], batch["map_valid"])
    B, T, C, H, W = image.shape
    max_timesteps = int(max_timesteps or batch.get("max_sequence_len", T))
    if image_stem == "vit_patch":
        stem = AlphaEarthViTPatchStem(C, VITC_HIDDEN_DIM, patch_size=vit_patch_size)
    elif image_stem == "vitc":
        stem = AlphaEarthViTCStem(in_channels=C, hidden_dim=VITC_HIDDEN_DIM)
    else:
        raise ValueError(f"Unknown image_stem: {image_stem}")

    stem = stem.to(device)
    stem.eval()
    with torch.no_grad():
        image_bchw = rearrange(
            image.to(device, non_blocking=True), "b t c h w -> (b t) c h w"
        )
        _, feature_map = stem(image_bchw)
    _, hidden_dim, grid_h, grid_w = feature_map.shape

    return {
        "image_stem": stem,
        "seq_embedder": StepLVMSpacetimeEmbedding(
            d_model=hidden_dim,
            image_grid_hw=(grid_h, grid_w),
            mask_hw=(H, W),
            max_timesteps=max_timesteps,
            num_taxonomy_nodes=taxonomy.num_nodes,
        ).to(device),
        "step_lvm_model": StepLVMAutoregressiveTransformer(
            d_model=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            mlp_ratio=mlp_ratio,
            mask_hw=(H, W),
            num_image_tokens=grid_h * grid_w,
            dropout=dropout,
        ).to(device),
    }


def model_parameters(parts):
    for key in MODEL_KEYS:
        yield from parts[key].parameters()


def set_model_mode(parts, training):
    for key in MODEL_KEYS:
        parts[key].train(training)


def trim_batch(batch):
    if "real_mask" not in batch:
        return batch
    max_len = int(batch["real_mask"].sum(dim=1).max().item())
    max_len = max(max_len, 1)
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == batch["real_mask"].shape[1]:
            out[key] = value[:, :max_len]
        elif key in {"individual_id", "taxon_name"}:
            out[key] = [row[:max_len] for row in value]
        else:
            out[key] = value
    return out


def move_batch_to_device(batch, device):
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def cached_attention_mask(num_timesteps, num_image_tokens, device):
    device = torch.device(device)
    key = (int(num_timesteps), int(num_image_tokens), device.type, device.index)
    if key not in _ATTENTION_MASK_CACHE:
        if len(_ATTENTION_MASK_CACHE_ORDER) >= MAX_ATTENTION_MASK_CACHE:
            old_key = _ATTENTION_MASK_CACHE_ORDER.pop(0)
            _ATTENTION_MASK_CACHE.pop(old_key, None)
        _ATTENTION_MASK_CACHE[key] = make_step_lvm_attention_mask(num_timesteps, num_image_tokens, device)
        _ATTENTION_MASK_CACHE_ORDER.append(key)
    return _ATTENTION_MASK_CACHE[key]


def forward_batch(
    parts,
    batch,
    device,
    *,
    use_amp=False,
    amp_dtype=torch.bfloat16,
    loss_final_only=False,
):
    batch = move_batch_to_device(trim_batch(batch), device)
    image = _append_map_validity_channel(batch["x"], batch["map_valid"])
    B, T, _, _, _ = image.shape
    real_mask = batch["real_mask"].bool()
    loss_mask = real_mask & batch["target_valid_mask"].bool()
    if loss_final_only:
        final_mask = torch.zeros_like(loss_mask)
        final_idx = real_mask.sum(dim=1).long() - 1
        final_mask[torch.arange(B, device=device), final_idx] = True
        loss_mask = loss_mask & final_mask
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        image_bchw = rearrange(image, "b t c h w -> (b t) c h w")
        image_tokens_flat, image_feature_map = parts["image_stem"](image_bchw)
        _, _, grid_h, grid_w = image_feature_map.shape
        image_tokens = rearrange(image_tokens_flat, "(b t) n d -> b t n d", b=B, t=T)
        target_loc_rowmajor = batch["target_loc_rowmajor"].long()
        step_lvm_sequence, _, step_query_positions, _ = parts["seq_embedder"](
            image_tokens,
            target_loc_rowmajor,
            time_features=batch["time_features"],
            movement_features=batch["movement_features"],
            step_duration_features=batch["step_duration_features"],
            scale_features=batch["scale_features"],
            taxon_node_ids=batch["taxon_node_ids"],
            taxon_rank_ids=batch["taxon_rank_ids"],
            taxon_known_mask=batch["taxon_known_mask"],
        )
        attention_allowed = cached_attention_mask(T, grid_h * grid_w, device)
        return parts["step_lvm_model"](
            sequence=step_lvm_sequence,
            attention_allowed=attention_allowed,
            step_query_positions=step_query_positions,
            target_loc_rowmajor=target_loc_rowmajor,
            loss_mask=loss_mask,
        )


def evaluate(parts, loader, device, *, use_amp=False):
    set_model_mode(parts, False)
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for batch in loader:
            n = int(batch["x"].shape[0])
            out = forward_batch(parts, batch, device, use_amp=use_amp, loss_final_only=True)
            total_loss += float(out["loss"].detach().cpu()) * n
            total_examples += n
    return total_loss / max(total_examples, 1)


def atomic_torch_save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as file:
            temp_path = Path(file.name)
            torch.save(data, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def replace_hardlink(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.parent / f".{target.name}.{uuid.uuid4().hex}"
    try:
        os.link(source, temp)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def save_checkpoint(
    path,
    parts,
    optimizer,
    taxonomy,
    config,
    *,
    step,
    next_epoch,
    next_batch_in_epoch,
    train_dataset_size,
):
    atomic_torch_save(
        path,
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "step": int(step),
            "next_epoch": int(next_epoch),
            "next_batch_in_epoch": int(next_batch_in_epoch),
            "train_dataset_size": int(train_dataset_size),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else [],
            "config": config,
            "taxonomy": taxonomy.to_dict(),
            "optimizer": optimizer.state_dict(),
            **{key: parts[key].state_dict() for key in MODEL_KEYS},
        },
    )


def restore_checkpoint(checkpoint, parts, optimizer=None):
    for key in MODEL_KEYS:
        parts[key].load_state_dict(checkpoint[key])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            json.dump(data, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def append_jsonl(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
