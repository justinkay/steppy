import math

import torch
import torch.nn as nn
from einops import rearrange


# ViT-C-18GF from arXiv:2106.14881 / facebookresearch/pycls, adapted from RGB to 64 channels.
VITC_MODEL = "18GF"
VITC_HIDDEN_DIM = 768


class AlphaEarthViTCStem(nn.Module):
    def __init__(self, in_channels=64, hidden_dim=768):
        super().__init__()
        self.stage_2x = nn.Sequential(
            nn.Conv2d(
                in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.GroupNorm(32, 64),
            nn.ReLU(inplace=True),
        )
        self.stage_4x = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
        )
        self.stage_8x = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )
        self.stage_16x = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, hidden_dim, kernel_size=1, stride=1, bias=True),
        )

    def forward_with_skips(self, x):
        skip_2x = self.stage_2x(x)
        skip_4x = self.stage_4x(skip_2x)
        skip_8x = self.stage_8x(skip_4x)
        feature_map = self.stage_16x(skip_8x)
        image_tokens = rearrange(feature_map, "bt d h w -> bt (h w) d")
        return image_tokens, feature_map, (skip_2x, skip_4x, skip_8x)

    def forward(self, x):
        image_tokens, feature_map, _ = self.forward_with_skips(x)
        return image_tokens, feature_map


class AlphaEarthViTPatchStem(nn.Module):
    def __init__(self, in_channels=64, hidden_dim=768, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
            bias=True,
        )
        fan_in = in_channels * patch_size * patch_size
        nn.init.trunc_normal_(self.patch_embed.weight, std=math.sqrt(1 / fan_in))
        nn.init.zeros_(self.patch_embed.bias)

    def forward(self, x):
        _, _, h, w = x.shape
        torch._assert(
            h % self.patch_size == 0,
            "Image height must be divisible by patch size",
        )
        torch._assert(
            w % self.patch_size == 0,
            "Image width must be divisible by patch size",
        )
        feature_map = self.patch_embed(x)
        image_tokens = rearrange(feature_map, "bt d h w -> bt (h w) d")
        return image_tokens, feature_map


class HierarchicalTaxonEmbedding(nn.Module):
    def __init__(self, num_taxonomy_nodes, d_taxon, d_model, num_ranks=7):
        super().__init__()
        self.node_embed = nn.Embedding(num_taxonomy_nodes, d_taxon, padding_idx=0)
        self.rank_embed = nn.Embedding(num_ranks, d_taxon)
        self.depth_embed = nn.Embedding(num_ranks + 1, d_taxon)
        self.proj = nn.Sequential(
            nn.LayerNorm(d_taxon),
            nn.Linear(d_taxon, d_model),
        )

    def forward(self, node_ids):
        node_ids = node_ids.long()
        rank_ids = torch.arange(
            node_ids.shape[-1], device=node_ids.device
        ).expand_as(node_ids)
        known_mask = node_ids.ne(0)

        rank_vecs = self.node_embed(node_ids) + self.rank_embed(rank_ids)
        masked_rank_vecs = rank_vecs * known_mask.unsqueeze(-1).to(rank_vecs.dtype)
        known_count = known_mask.sum(dim=-1).clamp_min(1)
        taxon_vec = masked_rank_vecs.sum(dim=-2) / known_count.unsqueeze(-1)
        taxon_vec = taxon_vec + self.depth_embed(known_count)
        return self.proj(taxon_vec)


class SpacetimeEmbedding(nn.Module):
    """Embed [TAXON, SCALE] prefix plus per-step observed/query/target blocks."""

    TAXON = 0
    SCALE = 1
    TIME = 2
    MOVE_STATE = 3
    IMAGE = 4
    STEP_QUERY = 5
    NEXT_LOCATION = 6

    def __init__(
        self,
        d_model,
        image_grid_hw,
        mask_hw,
        max_timesteps,
        num_taxonomy_nodes,
        next_location_encoding,
    ):
        super().__init__()
        image_h, image_w = image_grid_hw
        mask_h, mask_w = mask_hw

        self.image_h = image_h
        self.image_w = image_w
        self.mask_h = mask_h
        self.mask_w = mask_w
        self.d_model = d_model
        self.prefix_len = 2
        self.next_location_encoding = next_location_encoding

        self.type_embed = nn.Embedding(7, d_model)
        self.position_embed = nn.Embedding(max_timesteps, d_model)
        self.taxon_embedder = HierarchicalTaxonEmbedding(
            num_taxonomy_nodes,
            d_taxon=128,
            d_model=d_model,
        )
        self.scale_proj = nn.Linear(1, d_model)
        self.time_proj = nn.Linear(4, d_model)
        self.move_proj = nn.Linear(5, d_model)
        self.step_duration_proj = nn.Linear(1, d_model, bias=False)

        if image_h * image_w:
            self.img_row_embed = nn.Embedding(image_h, d_model)
            self.img_col_embed = nn.Embedding(image_w, d_model)
        if next_location_encoding == "movement":
            self.next_location_proj = nn.Linear(3, d_model)
        else:
            self.loc_token_embed = nn.Embedding(mask_h * mask_w, d_model)
            self.loc_row_embed = nn.Embedding(mask_h, d_model)
            self.loc_col_embed = nn.Embedding(mask_w, d_model)
        self.step_query_embed = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        image_tokens,
        target_loc_rowmajor,
        *,
        time_features,
        movement_features,
        step_duration_features,
        next_location_features,
        scale_features,
        taxon_node_ids,
    ):
        if image_tokens is None:
            assert self.image_h * self.image_w == 0
            B, T = target_loc_rowmajor.shape
            device = target_loc_rowmajor.device
            image_tokens = torch.empty(
                B,
                T,
                0,
                self.d_model,
                device=device,
                dtype=self.step_query_embed.dtype,
            )
        else:
            B, T, N, D = image_tokens.shape
            assert D == self.d_model
            assert N == self.image_h * self.image_w
            device = image_tokens.device
        N = image_tokens.shape[2]

        time_ids = torch.arange(T, device=device)
        token_time = self.position_embed(time_ids)[None, :, None, :]

        taxon_embeds = (
            self.taxon_embedder(taxon_node_ids.to(device))
            + self.type_embed(torch.full((B,), self.TAXON, device=device))
        )[:, None, :]
        scale_embeds = (
            self.scale_proj(scale_features.to(device).float())
            + self.type_embed(torch.full((B,), self.SCALE, device=device))
        )[:, None, :]
        prefix = torch.cat([taxon_embeds, scale_embeds], dim=1)

        time_embeds = (
            self.time_proj(time_features.to(device).float())[:, :, None, :]
            + self.type_embed(torch.full((B, T, 1), self.TIME, device=device))
            + token_time
        )
        move_embeds = (
            self.move_proj(movement_features.to(device).float())[:, :, None, :]
            + self.type_embed(
                torch.full((B, T, 1), self.MOVE_STATE, device=device)
            )
            + token_time
        )

        if N:
            image_pos = torch.arange(N, device=device)
            image_rows = image_pos // self.image_w
            image_cols = image_pos % self.image_w
            image_embeds = (
                image_tokens
                + self.type_embed(
                    torch.full((B, T, N), self.IMAGE, device=device)
                )
                + token_time
                + self.img_row_embed(image_rows)[None, None, :, :]
                + self.img_col_embed(image_cols)[None, None, :, :]
            )
        else:
            image_embeds = image_tokens

        step_query_embeds = (
            self.step_query_embed[None, None, None, :]
            + self.type_embed(
                torch.full((B, T, 1), self.STEP_QUERY, device=device)
            )
            + token_time
        )

        if self.next_location_encoding == "movement":
            geometry = self.next_location_proj(
                next_location_features.to(device).float()
            )[:, :, None, :]
        else:
            loc_rows = target_loc_rowmajor // self.mask_w
            loc_cols = target_loc_rowmajor % self.mask_w
            geometry = (
                self.loc_token_embed(target_loc_rowmajor)[:, :, None, :]
                + self.loc_row_embed(loc_rows)[:, :, None, :]
                + self.loc_col_embed(loc_cols)[:, :, None, :]
            )
        next_loc_embeds = (
            geometry
            + self.step_duration_proj(
                step_duration_features.to(device).float()
            )[:, :, None, :]
            + self.type_embed(
                torch.full((B, T, 1), self.NEXT_LOCATION, device=device)
            )
            + token_time
        )

        timestep_blocks = torch.cat(
            [
                time_embeds,
                move_embeds,
                image_embeds,
                step_query_embeds,
                next_loc_embeds,
            ],
            dim=2,
        )
        sequence = torch.cat(
            [
                prefix,
                rearrange(timestep_blocks, "b t n d -> b (t n) d"),
            ],
            dim=1,
        )

        block_len = N + 4
        step_query_positions = (
            self.prefix_len
            + torch.arange(T, device=device) * block_len
            + (N + 2)
        )
        next_loc_token_positions = step_query_positions + 1
        return (
            sequence,
            timestep_blocks,
            step_query_positions,
            next_loc_token_positions,
        )


def make_attention_mask(
    num_timesteps,
    num_image_tokens,
    device,
    prefix_len=2,
):
    """Return the allowed-attention mask for the Step-LVM token layout."""
    block_len = num_image_tokens + 4
    seq_len = prefix_len + num_timesteps * block_len
    allowed = torch.zeros(
        seq_len,
        seq_len,
        dtype=torch.bool,
        device=device,
    )
    allowed[:prefix_len, :prefix_len] = True

    for t in range(num_timesteps):
        block_start = prefix_len + t * block_len
        observed_slice = slice(
            block_start,
            block_start + 2 + num_image_tokens,
        )
        image_start = block_start + 2
        image_slice = slice(
            image_start,
            image_start + num_image_tokens,
        )
        query_pos = block_start + 2 + num_image_tokens
        loc_pos = query_pos + 1
        block_slice = slice(block_start, block_start + block_len)

        allowed[block_slice, :prefix_len] = True
        allowed[block_slice, prefix_len:block_start] = True
        allowed[observed_slice, observed_slice] = True
        allowed[query_pos, observed_slice] = True
        allowed[query_pos, query_pos] = True
        allowed[loc_pos, block_start : loc_pos + 1] = True

        image_positions = torch.arange(
            image_start,
            image_start + num_image_tokens,
            device=device,
        )
        allowed[image_slice, :] = False
        allowed[image_slice, :prefix_len] = True
        allowed[image_slice, block_start : block_start + 2] = True
        allowed[image_positions, image_positions] = True

    return allowed


def _sequence_inputs(batch):
    return {
        "time_features": batch["time_features"],
        "movement_features": batch["movement_features"],
        "step_duration_features": batch["step_duration_features"],
        "next_location_features": batch["next_location_features"],
        "scale_features": batch["scale_features"],
        "taxon_node_ids": batch["taxon_node_ids"],
    }


class SpatialEncoder(nn.Module):
    def __init__(self, image_stem, sequence_builder):
        super().__init__()
        self.image_stem = image_stem
        self.sequence_builder = sequence_builder
        self.image_grid_hw = (
            sequence_builder.image_h,
            sequence_builder.image_w,
        )
        self.num_image_tokens = self.image_grid_hw[0] * self.image_grid_hw[1]

    def forward(self, batch, *, return_spatial_features=False):
        image = torch.cat(
            [
                batch["x"],
                batch["map_valid"].to(batch["x"].dtype),
            ],
            dim=2,
        )
        B, T = image.shape[:2]
        image = rearrange(image, "b t c h w -> (b t) c h w")
        out = {}
        if return_spatial_features:
            image_tokens, _, image_skips = self.image_stem.forward_with_skips(
                image
            )
            out.update(image_skips=image_skips, image=image)
        else:
            image_tokens, _ = self.image_stem(image)
        image_tokens = rearrange(
            image_tokens,
            "(b t) n d -> b t n d",
            b=B,
            t=T,
        )
        sequence, _, step_query_positions, _ = self.sequence_builder(
            image_tokens,
            batch["target_loc_rowmajor"].long(),
            **_sequence_inputs(batch),
        )
        out.update(
            sequence=sequence,
            step_query_positions=step_query_positions,
        )
        return out


class TrajectoryEncoder(nn.Module):
    def __init__(self, sequence_builder):
        super().__init__()
        self.sequence_builder = sequence_builder
        self.image_grid_hw = (0, 0)
        self.num_image_tokens = 0

    def forward(self, batch, *, return_spatial_features=False):
        sequence, _, step_query_positions, _ = self.sequence_builder(
            None,
            batch["target_loc_rowmajor"].long(),
            **_sequence_inputs(batch),
        )
        return {
            "sequence": sequence,
            "step_query_positions": step_query_positions,
        }
