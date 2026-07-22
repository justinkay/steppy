import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from step_lvm.decoder import LinearCellDecoder, QueryConditionedUNetDecoder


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
        torch._assert(h % self.patch_size == 0, "Image height must be divisible by patch size")
        torch._assert(w % self.patch_size == 0, "Image width must be divisible by patch size")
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


class StepLVMSpacetimeEmbedding(nn.Module):
    """Embed [TAXON, SCALE] prefix plus per-step [TIME, MOVE, image, QUERY, NEXT_LOC] blocks."""

    TAXON = 0
    SCALE = 1
    TIME = 2
    MOVE_STATE = 3
    IMAGE = 4
    STEP_QUERY = 5
    NEXT_LOCATION = 6

    def __init__(self, d_model, image_grid_hw, mask_hw, max_timesteps, num_taxonomy_nodes):
        super().__init__()
        image_h, image_w = image_grid_hw
        mask_h, mask_w = mask_hw

        self.image_h = image_h
        self.image_w = image_w
        self.mask_h = mask_h
        self.mask_w = mask_w
        self.d_model = d_model
        self.prefix_len = 2

        self.type_embed = nn.Embedding(7, d_model)
        self.position_embed = nn.Embedding(max_timesteps, d_model)
        self.taxon_embedder = HierarchicalTaxonEmbedding(num_taxonomy_nodes, d_taxon=128, d_model=d_model)
        self.scale_proj = nn.Linear(1, d_model)
        self.time_proj = nn.Linear(4, d_model)
        self.move_proj = nn.Linear(4, d_model)
        self.step_duration_proj = nn.Linear(1, d_model, bias=False)

        self.img_row_embed = nn.Embedding(image_h, d_model)
        self.img_col_embed = nn.Embedding(image_w, d_model)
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
        scale_features,
        taxon_node_ids,
    ):
        B, T, N, D = image_tokens.shape
        assert D == self.d_model
        assert N == self.image_h * self.image_w

        device = image_tokens.device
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
            + self.type_embed(torch.full((B, T, 1), self.MOVE_STATE, device=device))
            + token_time
        )

        image_pos = torch.arange(N, device=device)
        image_rows = image_pos // self.image_w
        image_cols = image_pos % self.image_w
        image_embeds = (
            image_tokens
            + self.type_embed(torch.full((B, T, N), self.IMAGE, device=device))
            + token_time
            + self.img_row_embed(image_rows)[None, None, :, :]
            + self.img_col_embed(image_cols)[None, None, :, :]
        )

        step_query_embeds = (
            self.step_query_embed[None, None, None, :]
            + self.type_embed(torch.full((B, T, 1), self.STEP_QUERY, device=device))
            + token_time
        )

        loc_rows = target_loc_rowmajor // self.mask_w
        loc_cols = target_loc_rowmajor % self.mask_w
        next_loc_embeds = (
            self.loc_token_embed(target_loc_rowmajor)[:, :, None, :]
            + self.loc_row_embed(loc_rows)[:, :, None, :]
            + self.loc_col_embed(loc_cols)[:, :, None, :]
            + self.step_duration_proj(
                step_duration_features.to(device).float()
            )[:, :, None, :]
            + self.type_embed(torch.full((B, T, 1), self.NEXT_LOCATION, device=device))
            + token_time
        )

        timestep_blocks = torch.cat(
            [time_embeds, move_embeds, image_embeds, step_query_embeds, next_loc_embeds],
            dim=2,
        )
        sequence = torch.cat([prefix, rearrange(timestep_blocks, "b t n d -> b (t n) d")], dim=1)

        block_len = N + 4
        step_query_positions = self.prefix_len + torch.arange(T, device=device) * block_len + (N + 2)
        next_loc_token_positions = step_query_positions + 1
        return sequence, timestep_blocks, step_query_positions, next_loc_token_positions


def make_step_lvm_attention_mask(num_timesteps, num_image_tokens, device, prefix_len=2):
    """Return the allowed-attention mask for the Step-LVM token layout.

    Prefix tokens attend to each other. Within each timestep, observed tokens
    attend to the prefix, all earlier timestep blocks, and each other, except
    image tokens only attend to prefix, current TIME/MOVE_STATE, and themselves.
    The STEP_QUERY token can read the current observed tokens but not the
    current NEXT_LOC token. NEXT_LOC can read through its own position so later
    timesteps can condition on previous target locations.
    """
    block_len = num_image_tokens + 4
    seq_len = prefix_len + num_timesteps * block_len
    allowed = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
    allowed[:prefix_len, :prefix_len] = True

    for t in range(num_timesteps):
        block_start = prefix_len + t * block_len
        observed_slice = slice(block_start, block_start + 2 + num_image_tokens)
        image_start = block_start + 2
        image_slice = slice(image_start, image_start + num_image_tokens)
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
            image_start, image_start + num_image_tokens, device=device
        )
        allowed[image_slice, :] = False
        allowed[image_slice, :prefix_len] = True
        allowed[image_slice, block_start : block_start + 2] = True
        allowed[image_positions, image_positions] = True

    return allowed


class QuerySplitTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """Transformer layer that evaluates map and non-map query rows separately."""

    def __init__(self, *args, num_image_tokens, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_image_tokens = num_image_tokens

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        batch_size, seq_len, d_model = x.shape
        num_heads = self.self_attn.num_heads
        head_dim = d_model // num_heads
        block_len = self.num_image_tokens + 4
        num_timesteps = (seq_len - 2) // block_len

        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.unflatten(-1, (3, num_heads, head_dim)).permute(2, 0, 3, 1, 4)
        q_blocks = q[:, :, 2:].unflatten(2, (num_timesteps, block_len))
        k_blocks = k[:, :, 2:].unflatten(2, (num_timesteps, block_len))
        v_blocks = v[:, :, 2:].unflatten(2, (num_timesteps, block_len))
        dropout_p = self.self_attn.dropout if self.training else 0.0

        non_image_q_blocks = torch.cat([q_blocks[:, :, :, :2], q_blocks[:, :, :, -2:]], dim=3)
        non_image_q = torch.cat([q[:, :, :2], non_image_q_blocks.flatten(2, 3)], dim=2)
        mask_blocks = attn_mask[2:].unflatten(0, (num_timesteps, block_len))
        non_image_mask = torch.cat(
            [
                attn_mask[:2],
                torch.cat([mask_blocks[:, :2], mask_blocks[:, -2:]], dim=1).flatten(0, 1),
            ],
            dim=0,
        )
        non_image_out = F.scaled_dot_product_attention(
            non_image_q,
            k,
            v,
            attn_mask=non_image_mask,
            dropout_p=dropout_p,
        )

        prefix_k = k[:, :, :2].unsqueeze(2).expand(-1, -1, num_timesteps, -1, -1)
        prefix_v = v[:, :, :2].unsqueeze(2).expand(-1, -1, num_timesteps, -1, -1)
        image_q = q_blocks[:, :, :, 2:-2].transpose(1, 2)
        image_k = torch.cat([prefix_k, k_blocks[:, :, :, :-2]], dim=3).transpose(1, 2)
        image_v = torch.cat([prefix_v, v_blocks[:, :, :, :-2]], dim=3).transpose(1, 2)
        image_out = F.scaled_dot_product_attention(
            image_q,
            image_k,
            image_v,
            attn_mask=attn_mask[4:block_len, :block_len],
            dropout_p=dropout_p,
        ).transpose(1, 2)

        non_image_out_blocks = non_image_out[:, :, 2:].unflatten(2, (num_timesteps, 4))
        blocks = torch.cat(
            [non_image_out_blocks[:, :, :, :2], image_out, non_image_out_blocks[:, :, :, 2:]],
            dim=3,
        )
        out = torch.cat([non_image_out[:, :, :2], blocks.flatten(2, 3)], dim=2)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        return self.dropout1(self.self_attn.out_proj(out))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        x = src
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
        return x + self._ff_block(self.norm2(x))


class StepLVMAutoregressiveTransformer(nn.Module):
    """Decoder-only transformer for Step-LVM visual sentences."""

    def __init__(
        self,
        d_model,
        n_heads,
        n_layers,
        mlp_ratio,
        mask_hw,
        image_grid_hw,
        decoder,
        input_channels,
        dropout=0.1,
    ):
        super().__init__()
        mask_h, mask_w = mask_hw
        self.mask_h = mask_h
        self.mask_w = mask_w
        self.vocab_size = mask_h * mask_w
        self.image_h, self.image_w = image_grid_hw
        self.num_image_tokens = self.image_h * self.image_w
        self.requires_spatial_features = decoder == "unet"

        encoder_layer = QuerySplitTransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            num_image_tokens=self.num_image_tokens,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )
        if decoder == "linear":
            self.decoder = LinearCellDecoder(d_model, mask_hw)
        elif decoder == "unet":
            self.decoder = QueryConditionedUNetDecoder(
                d_model, input_channels, mask_hw
            )
        else:
            raise ValueError(f"Unknown decoder: {decoder}")

    def forward(
        self,
        sequence,
        attention_allowed,
        step_query_positions,
        target_loc_rowmajor=None,
        loss_mask=None,
        image_skips=None,
        image=None,
    ):
        attention_blocked = ~attention_allowed
        hidden = self.transformer(sequence, mask=attention_blocked)
        batch_size = sequence.shape[0]
        num_timesteps = len(step_query_positions)
        query_hidden = hidden[:, step_query_positions, :]
        query_hidden_flat = rearrange(query_hidden, "b t d -> (b t) d")

        if self.requires_spatial_features:
            timestep_hidden = hidden[:, 2:].reshape(
                batch_size,
                num_timesteps,
                self.num_image_tokens + 4,
                -1,
            )
            image_hidden = rearrange(
                timestep_hidden[:, :, 2 : 2 + self.num_image_tokens],
                "b t (h w) d -> (b t) d h w",
                h=self.image_h,
                w=self.image_w,
            )
            heatmaps_flat = self.decoder(
                image_hidden, query_hidden_flat, image_skips, image
            )
        else:
            heatmaps_flat = self.decoder(query_hidden_flat)

        next_step_heatmaps = heatmaps_flat.reshape(
            batch_size, num_timesteps, self.mask_h, self.mask_w
        )
        next_step_logits = next_step_heatmaps.flatten(2)
        out = {
            "hidden": hidden,
            "query_hidden": query_hidden,
            "next_step_logits": next_step_logits,
            "next_step_heatmaps": next_step_heatmaps,
        }

        if target_loc_rowmajor is not None:
            if target_loc_rowmajor.ndim == 1:
                target_loc_rowmajor = target_loc_rowmajor[None, :].expand(
                    batch_size, -1
                )
            target_loc_rowmajor = target_loc_rowmajor.to(sequence.device).long()
            out["target_loc_rowmajor"] = target_loc_rowmajor
            out["loss"] = F.cross_entropy(
                next_step_logits[loss_mask],
                target_loc_rowmajor[loss_mask],
            )

        return out
