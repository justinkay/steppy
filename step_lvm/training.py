import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from functools import lru_cache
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
CHECKPOINT_VERSION = 3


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


def build_model_parts(dataset, taxonomy, args, device):
    channels = len(dataset.band_ids) + 1
    height, width = dataset.output_hw
    if args.decoder == "unet" and args.image_stem != "vitc":
        raise ValueError("decoder 'unet' requires image_stem 'vitc'")
    if args.image_stem == "vit_patch":
        stem = AlphaEarthViTPatchStem(
            channels, VITC_HIDDEN_DIM, patch_size=args.vit_patch_size
        )
    elif args.image_stem == "vitc":
        stem = AlphaEarthViTCStem(channels, VITC_HIDDEN_DIM)
    else:
        raise ValueError(f"Unknown image_stem: {args.image_stem}")

    stem = stem.to(device).eval()
    with torch.no_grad():
        _, feature_map = stem(torch.zeros(1, channels, height, width, device=device))
    _, hidden_dim, grid_h, grid_w = feature_map.shape

    return torch.nn.ModuleDict(
        {
            "image_stem": stem,
            "seq_embedder": StepLVMSpacetimeEmbedding(
                d_model=hidden_dim,
                image_grid_hw=(grid_h, grid_w),
                mask_hw=(height, width),
                max_timesteps=args.sequence_len,
                num_taxonomy_nodes=taxonomy.num_nodes,
            ).to(device),
            "step_lvm_model": StepLVMAutoregressiveTransformer(
                d_model=hidden_dim,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                mlp_ratio=args.mlp_ratio,
                mask_hw=(height, width),
                image_grid_hw=(grid_h, grid_w),
                decoder=args.decoder,
                input_channels=channels,
                dropout=args.dropout,
            ).to(device),
        }
    )


@lru_cache(maxsize=4)
def cached_attention_mask(num_timesteps, num_image_tokens, device):
    device = torch.device(device)
    return make_step_lvm_attention_mask(num_timesteps, num_image_tokens, device)


def forward_batch(
    parts,
    batch,
    device,
    *,
    use_amp=False,
    amp_dtype=torch.bfloat16,
    loss_final_only=False,
):
    batch = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    image = torch.cat([batch["x"], batch["map_valid"].to(batch["x"].dtype)], dim=2)
    B, T, _, _, _ = image.shape
    real_mask = batch["real_mask"].bool()
    loss_mask = real_mask
    if loss_final_only:
        loss_mask = torch.zeros_like(real_mask)
        final_idx = real_mask.sum(dim=1).long() - 1
        loss_mask[torch.arange(B, device=device), final_idx] = True
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        image_bchw = rearrange(image, "b t c h w -> (b t) c h w")
        spatial_inputs = {}
        if parts["step_lvm_model"].requires_spatial_features:
            image_tokens_flat, _, image_skips = parts[
                "image_stem"
            ].forward_with_skips(image_bchw)
            spatial_inputs = {"image_skips": image_skips, "image": image_bchw}
        else:
            image_tokens_flat, _ = parts["image_stem"](image_bchw)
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
        )
        attention_allowed = cached_attention_mask(T, image_tokens.shape[2], device)
        return parts["step_lvm_model"](
            sequence=step_lvm_sequence,
            attention_allowed=attention_allowed,
            step_query_positions=step_query_positions,
            target_loc_rowmajor=target_loc_rowmajor,
            loss_mask=loss_mask,
            **spatial_inputs,
        )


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
    return path, checkpoint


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
    with atomic_file(path, mode="w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def append_jsonl(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
