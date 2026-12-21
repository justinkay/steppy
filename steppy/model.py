import math

import torch
from torch import nn
from torch.nn import functional as F


class HierarchicalTaxonEmbedding(nn.Module):
    def __init__(self, num_nodes, d_model):
        super().__init__()
        self.node_embed = nn.Embedding(num_nodes, 128, padding_idx=0)
        self.rank_embed = nn.Embedding(7, 128)
        self.depth_embed = nn.Embedding(8, 128)
        self.proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, d_model))

    def forward(self, node_ids):
        known = node_ids.ne(0)
        ranks = torch.arange(7, device=node_ids.device).expand_as(node_ids)
        vectors = self.node_embed(node_ids) + self.rank_embed(ranks)
        count = known.sum(-1).clamp_min(1)
        pooled = (vectors * known.unsqueeze(-1).to(vectors.dtype)).sum(-2)
        return self.proj(pooled / count.unsqueeze(-1) + self.depth_embed(count))


class ObservationEncoder(nn.Module):
    def __init__(self, num_nodes, d_model):
        super().__init__()
        self.type_embed = nn.Embedding(3, d_model)
        self.taxon_embedder = HierarchicalTaxonEmbedding(num_nodes, d_model)
        self.scale_proj = nn.Linear(1, d_model)
        self.horizon_proj = nn.Linear(1, d_model)
        self.observation_proj = nn.Linear(4, d_model)

    def forward(self, batch):
        prefix = torch.stack(
            (
                self.taxon_embedder(batch["taxon_node_ids"])
                + self.type_embed.weight[0],
                self.scale_proj(batch["log_meters_per_pixel"].float())
                + self.type_embed.weight[1],
                self.horizon_proj(batch["log_horizon_hours"].float())
                + self.type_embed.weight[2],
            ),
            dim=1,
        )
        return torch.cat(
            (prefix, self.observation_proj(batch["calendar_features"].float())), dim=1
        )


def apply_rope(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


class RotaryTransformer(nn.TransformerEncoder):
    def __init__(
        self,
        d_model,
        n_heads,
        n_layers,
        mlp_ratio,
        dropout,
        rope_temporal_dim,
        rope_spatial_base,
        rope_temporal_base,
    ):
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            int(d_model * mlp_ratio),
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        super().__init__(
            layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.n_heads = n_heads
        spatial_dim = d_model // n_heads - rope_temporal_dim
        if (
            spatial_dim <= 0
            or spatial_dim % 4
            or rope_temporal_dim <= 0
            or rope_temporal_dim % 2
        ):
            raise ValueError(
                "RoPE requires positive spatial / temporal blocks divisible by 4 / 2"
            )
        spatial = rope_spatial_base ** (
            -torch.arange(0, spatial_dim, 4).float() / spatial_dim
        )
        temporal = rope_temporal_base ** (
            -torch.arange(0, rope_temporal_dim, 2).float() / rope_temporal_dim
        )
        self.register_buffer(
            "spatial_frequencies",
            spatial.expand(n_layers, n_heads, 2, -1).clone(),
            persistent=False,
        )
        self.register_buffer(
            "temporal_frequencies",
            temporal.expand(n_layers, n_heads, -1).clone(),
            persistent=False,
        )

    def rotary_angles(self, positions, index):
        with torch.autocast(device_type=positions.device.type, enabled=False):
            xy = positions[..., :2].float()
            spatial = (
                xy[:, None, :, :, None]
                * self.spatial_frequencies[index][None, :, None].float()
            ).flatten(-2)
            temporal = (
                positions[:, None, :, 2:3].float()
                * self.temporal_frequencies[index][None, :, None].float()
            )
            return torch.cat((spatial, temporal), dim=-1)

    def forward(self, src, positions):
        batch_size, length, width = src.shape
        blocked = torch.ones(length, length, dtype=torch.bool, device=src.device).triu(
            1
        )
        blocked[:3, :3] = False
        # Real queries precede right padding; causality excludes every padded key.
        positions = F.pad(positions, (0, 0, 3, 0))
        context = (torch.arange(length, device=src.device) < 3)[None, None, :, None]
        hidden = src
        for index, layer in enumerate(self.layers):
            angles = self.rotary_angles(positions, index)
            cos, sin = angles.cos(), angles.sin()
            x = layer.norm1(hidden)
            qkv = F.linear(
                x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
            )
            q, k, v = (
                qkv.reshape(batch_size, length, 3, self.n_heads, -1)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            head_dim = q.shape[-1]
            raw_q, raw_k = q, k
            q = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype))
            k = apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))
            q = torch.cat((q, raw_q), dim=-1)
            k = torch.cat(
                (k.masked_fill(context, 0), raw_k.masked_fill(~context, 0)), dim=-1
            )
            v = F.pad(v, (0, head_dim))
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=~blocked,
                dropout_p=layer.self_attn.dropout if self.training else 0.0,
                scale=head_dim**-0.5,
            )[..., :head_dim]
            attended = attended.transpose(1, 2).reshape(batch_size, length, width)
            hidden = hidden + layer.dropout1(layer.self_attn.out_proj(attended))
            hidden = hidden + layer._ff_block(layer.norm2(hidden))
        return self.norm(hidden)


class GaussianFourierDecoder(nn.Module):
    def __init__(self, d_model, hidden_dim, num_frequencies, sigma, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer(
            "fourier_frequencies",
            torch.randn(num_frequencies, 2, generator=generator) * sigma,
        )
        y, x = torch.meshgrid(
            torch.linspace(1, -1, 101), torch.linspace(-1, 1, 101), indexing="ij"
        )
        self.register_buffer(
            "coordinate_xy",
            (torch.stack((x, y), dim=-1).flatten(0, 1) + 1) / 2,
            persistent=False,
        )
        self.query = nn.Linear(d_model, hidden_dim)
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(2 * num_frequencies, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )

    def coordinate_features(self):
        with torch.autocast(device_type=self.coordinate_xy.device.type, enabled=False):
            phases = (
                2 * math.pi * self.coordinate_xy.float()
            ) @ self.fourier_frequencies.float().T
            return torch.cat((phases.sin(), phases.cos()), dim=-1)

    def forward(self, queries):
        cells = self.coordinate_encoder(self.coordinate_features())
        return self.query(queries) @ cells.T


class Steppy(nn.Module):
    def __init__(
        self,
        num_taxonomy_nodes,
        *,
        d_model,
        n_layers,
        n_heads,
        mlp_ratio,
        dropout,
        rope_temporal_dim,
        rope_spatial_base,
        rope_temporal_base,
        decoder_hidden_dim,
        fourier_num_frequencies,
        fourier_sigma,
        fourier_seed
    ):
        super().__init__()
        self.observations = ObservationEncoder(num_taxonomy_nodes, d_model)
        self.transformer = RotaryTransformer(
            d_model,
            n_heads,
            n_layers,
            mlp_ratio,
            dropout,
            rope_temporal_dim,
            rope_spatial_base,
            rope_temporal_base,
        )
        self.decoder = GaussianFourierDecoder(
            d_model,
            decoder_hidden_dim,
            fourier_num_frequencies,
            fourier_sigma,
            fourier_seed,
        )

    def encode(self, batch):
        sequence = self.observations(batch)
        positions = (
            batch["observation_positions_m"].float()
            / batch["log_meters_per_pixel"].exp()[:, None]
        )
        times = (
            batch["observation_times_hours"].float() / batch["log_horizon_hours"].exp()
        )
        return self.transformer(
            sequence, torch.cat((positions, times[..., None]), dim=-1)
        )

    def forward(self, batch):
        hidden = self.encode(batch)
        rows = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        return self.decoder(hidden[rows, 3 + batch["query_indices"]])
