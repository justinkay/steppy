import json
from pathlib import Path

import torch
from einops import rearrange

from step_lvm.model import (
    AlphaEarthViTCStem,
    AlphaEarthViTPatchStem,
    StepLVMAutoregressiveTransformer,
    StepLVMSpacetimeEmbedding,
    VITC_HIDDEN_DIM,
    make_step_lvm_attention_mask,
)
from step_lvm.taxonomy import TaxonomyVocabulary


MODEL_KEYS = ("image_stem", "seq_embedder", "step_lvm_model")
MAX_ATTENTION_MASK_CACHE = 4
_ATTENTION_MASK_CACHE = {}
_ATTENTION_MASK_CACHE_ORDER = []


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
    B, T, C, H, W = batch["x"].shape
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
        image_bchw = rearrange(batch["x"].to(device, non_blocking=True), "b t c h w -> (b t) c h w")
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
    B, T, _, _, _ = batch["x"].shape
    real_mask = batch["real_mask"].bool()
    loss_mask = real_mask & batch["target_valid_mask"].bool()
    if loss_final_only:
        final_mask = torch.zeros_like(loss_mask)
        final_idx = real_mask.sum(dim=1).long() - 1
        final_mask[torch.arange(B, device=device), final_idx] = True
        loss_mask = loss_mask & final_mask
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        image_bchw = rearrange(batch["x"], "b t c h w -> (b t) c h w")
        image_tokens_flat, image_feature_map = parts["image_stem"](image_bchw)
        _, _, grid_h, grid_w = image_feature_map.shape
        image_tokens = rearrange(image_tokens_flat, "(b t) n d -> b t n d", b=B, t=T)
        target_loc_rowmajor = batch["target_loc_rowmajor"].long()
        step_lvm_sequence, _, step_query_positions, _ = parts["seq_embedder"](
            image_tokens,
            target_loc_rowmajor,
            time_features=batch["time_features"],
            movement_features=batch["movement_features"],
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


def batch_head(batch, n):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value[:n]
        elif key in {"study_id", "individual_id", "taxon_name"}:
            out[key] = value[:n]
        else:
            out[key] = value
    return out


def evaluate(parts, loader, device, *, max_examples=None, use_amp=False):
    set_model_mode(parts, False)
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for batch in loader:
            if max_examples is not None:
                remaining = int(max_examples) - total_examples
                if remaining <= 0:
                    break
                if batch["x"].shape[0] > remaining:
                    batch = batch_head(batch, remaining)
            n = int(batch["x"].shape[0])
            out = forward_batch(parts, batch, device, use_amp=use_amp, loss_final_only=True)
            total_loss += float(out["loss"].detach().cpu()) * n
            total_examples += n
    return total_loss / max(total_examples, 1)


def save_checkpoint(path, parts, optimizer, taxonomy, config, *, epoch, step, val_loss=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "val_loss": val_loss,
            "config": config,
            "taxonomy": taxonomy.to_dict(),
            "optimizer": optimizer.state_dict(),
            **{key: parts[key].state_dict() for key in MODEL_KEYS},
        },
        path,
    )


def load_checkpoint(path, parts, optimizer=None, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location)
    for key in MODEL_KEYS:
        parts[key].load_state_dict(checkpoint[key])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def load_checkpoint_taxonomy(path, map_location="cpu"):
    return TaxonomyVocabulary.from_dict(torch.load(path, map_location=map_location)["taxonomy"])


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def append_jsonl(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
