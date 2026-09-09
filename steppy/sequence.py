from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn as nn
from einops import rearrange


@dataclass(frozen=True)
class StepSequenceLayout:
    prefix_len: int = 2

    @property
    def PREFIX_LEN(self) -> int:
        return self.prefix_len

    @property
    def block_len(self) -> int:
        return 4

    @property
    def query_offset(self) -> int:
        return 2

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

    @lru_cache(maxsize=256)
    def attention_mask(
        self, num_timesteps: int, device: torch.device
    ) -> torch.Tensor:
        """Return the blocked-attention mask for the Steppy token layout."""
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
            query_pos = block_start + self.query_offset
            loc_pos = block_start + self.next_location_offset
            block_slice = slice(block_start, block_start + self.block_len)

            allowed[block_slice, : self.PREFIX_LEN] = True
            allowed[block_slice, self.PREFIX_LEN : block_start] = True
            allowed[observed_slice, observed_slice] = True
            allowed[query_pos, observed_slice] = True
            allowed[query_pos, query_pos] = True
            allowed[loc_pos, block_start : loc_pos + 1] = True

        return ~allowed


class HierarchicalTaxonEmbedding(nn.Module):
    def __init__(
        self, num_taxonomy_nodes, d_taxon, d_model, num_ranks=7, rank_tokens=False
    ):
        super().__init__()
        self.rank_tokens = rank_tokens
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
        if self.rank_tokens:
            return self.proj(
                rank_vecs + self.depth_embed(known_count)[:, None, :]
            )
        taxon_vec = masked_rank_vecs.sum(dim=-2) / known_count.unsqueeze(-1)
        taxon_vec = taxon_vec + self.depth_embed(known_count)
        return self.proj(taxon_vec)


class StepSequenceBuilder(nn.Module):
    """Embed global prefix plus per-step observed/query/target blocks."""

    TAXON = 0
    SCALE = 1
    TIME = 2
    MOVE_STATE = 3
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
        taxon_rank_tokens=False,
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
            rank_tokens=taxon_rank_tokens,
        )
        self.scale_proj = nn.Linear(1, d_model)
        if self.horizon_conditioning:
            self.horizon_proj = nn.Linear(1, d_model)
        self.time_proj = nn.Linear(4, d_model)
        self.move_proj = nn.Linear(5, d_model)
        self.step_duration_proj = nn.Linear(1, d_model, bias=False)

        if next_location_encoding == "movement":
            self.next_location_proj = nn.Linear(3, d_model)
        else:
            self.loc_token_embed = nn.Embedding(mask_h * mask_w, d_model)
            self.loc_row_embed = nn.Embedding(mask_h, d_model)
            self.loc_col_embed = nn.Embedding(mask_w, d_model)
        self.step_query_embed = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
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
        B, T = target_loc_rowmajor.shape
        device = target_loc_rowmajor.device

        time_ids = torch.arange(T, device=device)
        token_time = self.position_embed(time_ids)[None, :, None, :]

        taxon_embeds = self.taxon_embedder(taxon_node_ids)
        if not self.taxon_embedder.rank_tokens:
            taxon_embeds = taxon_embeds[:, None, :]
        taxon_embeds = taxon_embeds + self.type_embed(
            torch.full((B, 1), self.TAXON, device=device)
        )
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
