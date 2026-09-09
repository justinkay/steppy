import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from steppy.decoder import DecoderFeatures
from steppy.sequence import StepSequenceBuilder


MODEL_DIM = 768


def build_transformer_encoder(
    d_model,
    n_heads,
    n_layers,
    mlp_ratio,
    dropout=0.1,
    spatial_position_encoding="none",
):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=int(d_model * mlp_ratio),
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    kwargs = dict(num_layers=n_layers, norm=nn.LayerNorm(d_model))
    if spatial_position_encoding == "none":
        return nn.TransformerEncoder(encoder_layer, **kwargs)
    return SpatialTransformerEncoder(
        encoder_layer, encoding=spatial_position_encoding, **kwargs
    )


def apply_spatial_rope(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


class SpatialTransformerEncoder(nn.TransformerEncoder):
    """Continuous relative bias or axial 2D RoPE, alongside temporal embeddings."""

    def __init__(self, encoder_layer, *, encoding, **kwargs):
        super().__init__(encoder_layer, **kwargs)
        self.encoding = encoding
        self.n_heads = encoder_layer.self_attn.num_heads
        head_dim = encoder_layer.self_attn.head_dim
        if encoding == "bias":
            self.spatial_bias = nn.Sequential(
                nn.Linear(2, 32), nn.GELU(), nn.Linear(32, self.n_heads)
            )
            nn.init.zeros_(self.spatial_bias[-1].weight)
            nn.init.zeros_(self.spatial_bias[-1].bias)
        else:
            if head_dim % 4:
                raise ValueError("2D RoPE requires head dimension divisible by 4")
            self.register_buffer(
                "spatial_frequencies",
                10000.0 ** (-torch.arange(0, head_dim, 4).float() / head_dim),
                persistent=False,
            )

    def forward(self, src, *, mask, positions, prefix_len):
        # Positions use the prediction grid's pixels in a common geographic frame.
        if self.encoding == "bias":
            relative = positions[:, None, :, :] - positions[:, :, None, :]
            relative = relative.sign() * relative.abs().log1p()
            bias = self.spatial_bias(relative).permute(0, 3, 1, 2)
            bias = F.pad(bias, (prefix_len, 0, prefix_len, 0))
            bias = bias.masked_fill(mask, float("-inf")).flatten(0, 1)
        else:
            # Global prefix tokens remain unrotated. The frame origin is causal.
            positions = F.pad(positions, (0, 0, prefix_len, 0))
            angles = (positions[..., None] * self.spatial_frequencies).flatten(-2)
            cos, sin = angles.cos()[:, None], angles.sin()[:, None]
            allowed = ~mask  # SDPA uses True for allowed attention.

        batch_size, length, width = src.shape
        hidden = src
        for layer in self.layers:
            x = layer.norm1(hidden)
            if self.encoding == "bias":
                # EncoderLayer's fused inference path treats float biases as masks.
                attended = layer.self_attn(
                    x, x, x, attn_mask=bias, need_weights=False
                )[0]
            else:
                qkv = F.linear(
                    x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
                )
                q, k, v = qkv.reshape(
                    batch_size, length, 3, self.n_heads, -1
                ).permute(2, 0, 3, 1, 4).unbind(0)
                q = apply_spatial_rope(q, cos.to(q.dtype), sin.to(q.dtype))
                k = apply_spatial_rope(k, cos.to(k.dtype), sin.to(k.dtype))
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=allowed,
                    dropout_p=layer.self_attn.dropout if self.training else 0.0,
                )
                attended = attended.transpose(1, 2).reshape(batch_size, length, width)
                attended = layer.self_attn.out_proj(attended)
            hidden = hidden + layer.dropout1(attended)
            hidden = hidden + layer._ff_block(layer.norm2(hidden))
        return self.norm(hidden)


def _sequence_inputs(batch):
    return {
        "time_features": batch["time_features"],
        "movement_features": batch["movement_features"],
        "step_duration_features": batch["step_duration_features"],
        "next_location_features": batch["next_location_features"],
        "scale_features": batch["scale_features"],
        "horizon_features": batch["horizon_features"],
        "taxon_node_ids": batch["taxon_node_ids"],
    }


class TrajectoryBackbone(nn.Module):
    """Build and encode Steppy's movement-only trajectory sequence."""

    def __init__(self, sequence_builder: StepSequenceBuilder, transformer):
        super().__init__()
        self.sequence_builder = sequence_builder
        self.transformer = transformer
        self.layout = sequence_builder.layout

    def forward(self, batch):
        sequence = self.sequence_builder(
            batch["target_loc_rowmajor"].long(),
            **_sequence_inputs(batch),
        )
        num_timesteps = self.layout.num_timesteps(sequence.shape[1])
        mask = self.layout.attention_mask(num_timesteps, sequence.device)
        if isinstance(self.transformer, SpatialTransformerEncoder):
            start, end = batch["step_positions_m"].float().unbind(dim=2)
            positions = torch.stack((start, start, start, end), dim=2).flatten(1, 2)
            positions = positions / batch["scale_features"].exp()[:, None, :]
            hidden = self.transformer(
                sequence, mask=mask, positions=positions,
                prefix_len=self.layout.PREFIX_LEN,
            )
        else:
            hidden = self.transformer(sequence, mask=mask, is_causal=False)
        return hidden[
            :,
            self.layout.step_query_positions(num_timesteps, hidden.device),
        ]


class Steppy(nn.Module):
    def __init__(self, backbone, decoder):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.layout = backbone.layout

    def forward(self, batch, *, return_components=False) -> dict[str, torch.Tensor]:
        query_hidden = self.backbone(batch)
        batch_size, num_timesteps = query_hidden.shape[:2]
        features = DecoderFeatures(
            query_hidden=rearrange(query_hidden, "b t d -> (b t) d"),
            movement_features=rearrange(
                batch["movement_features"], "b t d -> (b t) d"
            ),
            log_meters_per_pixel=batch["scale_features"][:, None]
            .expand(-1, num_timesteps, -1)
            .reshape(-1, 1),
        )

        if return_components:
            target_log_probs, log_mixture = self.decoder(
                features,
                component_targets=batch["target_loc_rowmajor"].reshape(-1),
            )
        else:
            heatmaps_flat = self.decoder(features)

        out = {"query_hidden": query_hidden}
        if return_components:
            out["target_component_log_probs"] = target_log_probs.reshape(
                batch_size, num_timesteps, -1
            )
            out["log_mixture"] = log_mixture.reshape(
                batch_size, num_timesteps, -1
            )
        else:
            next_step_heatmaps = heatmaps_flat.reshape(
                batch_size, num_timesteps, *self.decoder.output_hw
            )
            out["next_step_logits"] = next_step_heatmaps.flatten(2)
            out["next_step_heatmaps"] = next_step_heatmaps
        return out

    def forward_selected(
        self,
        batch,
        batch_indices,
        timestep_indices,
        *,
        return_components=False,
        continuous_pdf_loss=False,
    ) -> dict[str, torch.Tensor]:
        query_hidden = self.backbone(batch)
        features = DecoderFeatures(
            query_hidden=query_hidden[batch_indices, timestep_indices],
            movement_features=batch["movement_features"][
                batch_indices, timestep_indices
            ],
            log_meters_per_pixel=batch["scale_features"][batch_indices],
        )
        out = {"query_hidden": query_hidden}
        if continuous_pdf_loss:
            target_log_probs, log_mixture = self.decoder.continuous_target_log_probs(
                features,
                batch["target_movement_features"][
                    batch_indices, timestep_indices
                ],
            )
            out["target_component_log_probs"] = target_log_probs
            out["log_mixture"] = log_mixture
        elif return_components:
            target_log_probs, log_mixture = self.decoder(
                features,
                component_targets=batch["target_loc_rowmajor"][
                    batch_indices, timestep_indices
                ],
            )
            out["target_component_log_probs"] = target_log_probs
            out["log_mixture"] = log_mixture
        else:
            heatmaps = self.decoder(features).squeeze(1)
            out["next_step_logits"] = heatmaps.flatten(1)
            out["next_step_heatmaps"] = heatmaps
        return out
