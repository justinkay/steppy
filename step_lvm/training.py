import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Sampler

from step_lvm.decoder import MovementKernelDecoder, build_decoder
from step_lvm.encoder import (
    AlphaEarthViTCStem,
    AlphaEarthViTPatchStem,
    VITC_HIDDEN_DIM,
    build_encoder,
)
from step_lvm.model import Steppy, build_transformer_encoder
from step_lvm.sequence import StepSequenceBuilder, StepSequenceLayout


CHECKPOINT_VERSION = 7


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


def build_model(dataset, taxonomy, args, device):
    channels = len(dataset.band_ids) + 1
    height, width = dataset.output_hw
    
    stem = None
    if args.encoder == "spatial":
        if args.decoder == "unet" and args.image_stem != "vitc":
            raise ValueError("decoder 'unet' requires image_stem 'vitc'")
        if args.image_stem == "vit_patch":
            stem = AlphaEarthViTPatchStem(
                channels,
                VITC_HIDDEN_DIM,
                patch_size=args.vit_patch_size,
            )
        elif args.image_stem == "vitc":
            stem = AlphaEarthViTCStem(channels, VITC_HIDDEN_DIM)
        else:
            raise ValueError(f"Unknown image_stem: {args.image_stem}")

        stem = stem.to(device).eval()
        with torch.no_grad():
            _, feature_map = stem(
                torch.zeros(1, channels, height, width, device=device)
            )
        _, hidden_dim, grid_h, grid_w = feature_map.shape
    else:
        hidden_dim = VITC_HIDDEN_DIM
        grid_h, grid_w = 0, 0

    layout = StepSequenceLayout((grid_h, grid_w))
    sequence_builder = StepSequenceBuilder(
        d_model=hidden_dim,
        layout=layout,
        mask_hw=(height, width),
        max_timesteps=args.sequence_len,
        num_taxonomy_nodes=taxonomy.num_nodes,
        next_location_encoding=args.next_location_encoding,
    )

    # if using linear decoder, share weights with categorical encoder
    classifier_weight = (
        sequence_builder.loc_token_embed.weight
        if args.decoder == "linear" and args.next_location_encoding == "categorical"
        else None
    )

    decoder = build_decoder(
        args.decoder,
        hidden_dim,
        (height, width),
        classifier_weight=classifier_weight,
        input_channels=channels,
        num_filters=args.num_filters,
    )

    encoder = build_encoder(
        args.encoder,
        sequence_builder,
        image_stem=stem,
        include_multiscale_features=decoder.requires_spatial_features,
    )

    transformer = build_transformer_encoder(
        d_model=hidden_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        mlp_ratio=args.mlp_ratio,
        layout=encoder.layout,
        dropout=args.dropout,
    )

    return Steppy(encoder, transformer, decoder).to(device)


def forward_batch(
    model,
    batch,
    device,
    *,
    use_amp=False,
    amp_dtype=torch.bfloat16,
    loss_final_only=False,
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
        first_idx = (real_mask.sum(dim=1) - loss_last_n).clamp_min(0)
        loss_mask &= torch.arange(
            real_mask.shape[1],
            device=device,
        )[None] >= first_idx[:, None]
    if loss_final_only:
        loss_mask = torch.zeros_like(real_mask)
        final_idx = real_mask.sum(dim=1).long() - 1
        loss_mask[torch.arange(B, device=device), final_idx] = True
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
    return path, checkpoint


def save_checkpoint(
    path,
    model,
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
            "model": model.state_dict(),
        },
    )


def restore_checkpoint(checkpoint, model, optimizer=None):
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])


def write_json(path, data):
    with atomic_file(path, mode="w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def append_jsonl(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
