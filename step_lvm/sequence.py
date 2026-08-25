from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import torch
import torch.nn as nn
from einops import rearrange


@dataclass(frozen=True)
class StepSequenceLayout:
    image_grid_hw: tuple[int, int]
    prefix_len: int = 2

    OBSERVED_LEN: ClassVar[int] = 2
    TRAILING_LEN: ClassVar[int] = 2

    @property
    def PREFIX_LEN(self) -> int:
        return self.prefix_len

    @property
    def image_h(self) -> int:
        return self.image_grid_hw[0]

    @property
    def image_w(self) -> int:
        return self.image_grid_hw[1]

    @property
    def num_image_tokens(self) -> int:
        return self.image_h * self.image_w

    @property
    def block_len(self) -> int:
        return self.OBSERVED_LEN + self.num_image_tokens + self.TRAILING_LEN

    @property
    def image_slice(self) -> slice:
        return slice(self.OBSERVED_LEN, self.OBSERVED_LEN + self.num_image_tokens)

    @property
    def query_offset(self) -> int:
        return self.image_slice.stop

    @property
    def next_location_offset(self) -> int:
        return self.query_offset + 1

    def sequence_length(self, num_timesteps: int) -> int:
        return self.PREFIX_LEN + num_timesteps * self.block_len

    def num_timesteps(self, sequence_length: int) -> int:
        return (sequence_length - self.PREFIX_LEN) // self.block_len

    def step_query_positions(
        self, num_timesteps: int, device: torch.device
    ) -> torch.Tensor:
        return (
            self.PREFIX_LEN
            + torch.arange(num_timesteps, device=device) * self.block_len
            + self.query_offset
        )

    @lru_cache(maxsize=4)
    def attention_mask(
        self, num_timesteps: int, device: torch.device
    ) -> torch.Tensor:
        """Return the blocked-attention mask for the Step-LVM token layout."""
        seq_len = self.sequence_length(num_timesteps)
        allowed = torch.zeros(
            seq_len,
            seq_len,
            dtype=torch.bool,
            device=device,
        )
        allowed[: self.PREFIX_LEN, : self.PREFIX_LEN] = True

        for t in range(num_timesteps):
            block_start = self.PREFIX_LEN + t * self.block_len
            observed_slice = slice(block_start, block_start + self.query_offset)
            image_start = block_start + self.image_slice.start
            image_stop = block_start + self.image_slice.stop
            image_slice = slice(image_start, image_stop)
            query_pos = block_start + self.query_offset
            loc_pos = block_start + self.next_location_offset
            block_slice = slice(block_start, block_start + self.block_len)

            allowed[block_slice, : self.PREFIX_LEN] = True
            allowed[block_slice, self.PREFIX_LEN : block_start] = True
            allowed[observed_slice, observed_slice] = True
            allowed[query_pos, observed_slice] = True
            allowed[query_pos, query_pos] = True
            allowed[loc_pos, block_start : loc_pos + 1] = True

            image_positions = torch.arange(image_start, image_stop, device=device)
            allowed[image_slice, :] = False
            allowed[image_slice, : self.PREFIX_LEN] = True
            allowed[
                image_slice, block_start : block_start + self.OBSERVED_LEN
            ] = True
            allowed[image_positions, image_positions] = True

        return ~allowed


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


class StepSequenceBuilder(nn.Module):
    """Embed global prefix plus per-step observed/query/target blocks."""

    TAXON = 0
    SCALE = 1
    TIME = 2
    MOVE_STATE = 3
    IMAGE = 4
    STEP_QUERY = 5
    NEXT_LOCATION = 6
    HORIZON = 7

    def __init__(
        self,
        d_model,
        layout: StepSequenceLayout,
        mask_hw,
        max_timesteps,
        num_taxonomy_nodes,
        next_location_encoding,
        horizon_conditioning=False,
    ):
        super().__init__()
        mask_h, mask_w = mask_hw

        self.layout = layout
        self.mask_h = mask_h
        self.mask_w = mask_w
        self.d_model = d_model
        self.next_location_encoding = next_location_encoding
        self.horizon_conditioning = bool(horizon_conditioning)

        self.type_embed = nn.Embedding(8 if self.horizon_conditioning else 7, d_model)
        self.position_embed = nn.Embedding(max_timesteps, d_model)
        self.taxon_embedder = HierarchicalTaxonEmbedding(
            num_taxonomy_nodes,
            d_taxon=128,
            d_model=d_model,
        )
        self.scale_proj = nn.Linear(1, d_model)
        if self.horizon_conditioning:
            self.horizon_proj = nn.Linear(1, d_model)
        self.time_proj = nn.Linear(4, d_model)
        self.move_proj = nn.Linear(5, d_model)
        self.step_duration_proj = nn.Linear(1, d_model, bias=False)

        if layout.num_image_tokens:
            self.img_row_embed = nn.Embedding(layout.image_h, d_model)
            self.img_col_embed = nn.Embedding(layout.image_w, d_model)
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
        horizon_features,
        taxon_node_ids,
    ) -> torch.Tensor:
        if image_tokens is None:
            assert self.layout.num_image_tokens == 0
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
            assert N == self.layout.num_image_tokens
            device = image_tokens.device
        N = image_tokens.shape[2]

        time_ids = torch.arange(T, device=device)
        token_time = self.position_embed(time_ids)[None, :, None, :]

        taxon_embeds = (
            self.taxon_embedder(taxon_node_ids)
            + self.type_embed(torch.full((B,), self.TAXON, device=device))
        )[:, None, :]
        scale_embeds = (
            self.scale_proj(scale_features.float())
            + self.type_embed(torch.full((B,), self.SCALE, device=device))
        )[:, None, :]
        prefix = [taxon_embeds, scale_embeds]
        if self.horizon_conditioning:
            horizon_embeds = (
                self.horizon_proj(horizon_features.float())
                + self.type_embed(torch.full((B,), self.HORIZON, device=device))
            )[:, None, :]
            prefix.append(horizon_embeds)
        prefix = torch.cat(prefix, dim=1)

        time_embeds = (
            self.time_proj(time_features.float())[:, :, None, :]
            + self.type_embed(torch.full((B, T, 1), self.TIME, device=device))
            + token_time
        )
        move_embeds = (
            self.move_proj(movement_features.float())[:, :, None, :]
            + self.type_embed(
                torch.full((B, T, 1), self.MOVE_STATE, device=device)
            )
            + token_time
        )

        if N:
            image_pos = torch.arange(N, device=device)
            image_rows = image_pos // self.layout.image_w
            image_cols = image_pos % self.layout.image_w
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
            geometry = self.next_location_proj(next_location_features.float())[
                :, :, None, :
            ]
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
            + self.step_duration_proj(step_duration_features.float())[:, :, None, :]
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
        return torch.cat(
            [
                prefix,
                rearrange(timestep_blocks, "b t n d -> b (t n) d"),
            ],
            dim=1,
        )
