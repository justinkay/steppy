import torch
import torch.nn as nn
from einops import rearrange

from step_lvm.decoder import DecoderFeatures
from step_lvm.sequence import StepSequenceBuilder


MODEL_DIM = 768


def build_transformer_encoder(
    d_model,
    n_heads,
    n_layers,
    mlp_ratio,
    dropout=0.1,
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
    return nn.TransformerEncoder(
        encoder_layer,
        num_layers=n_layers,
        norm=nn.LayerNorm(d_model),
    )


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
        hidden = self.transformer(
            sequence,
            mask=self.layout.attention_mask(num_timesteps, sequence.device),
            is_causal=False,
        )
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


class AlignedHorizonSteppy(nn.Module):
    """Fuse horizon-specific causal query states at each forecast origin."""

    def __init__(
        self,
        backbone,
        horizon_transformer,
        decoder,
        horizons,
    ):
        super().__init__()
        self.backbone = backbone
        self.horizon_transformer = horizon_transformer
        self.decoder = decoder
        self.horizons = tuple(horizons)
        self.layout = backbone.layout

    def _encode_context(self, context, endpoint_mask):
        context_available = context["context_available"][endpoint_mask].bool()
        flat = {
            key: value[endpoint_mask][context_available]
            for key, value in context.items()
            if key != "context_available"
        }
        num_origins = context_available.shape[0]
        query_hidden = context["scale_features"].new_zeros(
            num_origins, self.backbone.sequence_builder.d_model
        )
        movement_features = context["movement_features"].new_zeros(
            num_origins, context["movement_features"].shape[-1]
        )
        scale_features = context["scale_features"].new_zeros(
            num_origins, context["scale_features"].shape[-1]
        )
        if bool(context_available.any()):
            encoded_query_hidden = self.backbone(flat)
            query_timestep = flat["real_mask"].sum(1).long() - 1
            row = torch.arange(
                len(query_timestep), device=encoded_query_hidden.device
            )
            query_hidden[context_available] = encoded_query_hidden[
                row, query_timestep
            ]
            movement_features[context_available] = flat[
                "movement_features"
            ][row, query_timestep]
            scale_features[context_available] = flat["scale_features"]
        return (
            query_hidden,
            movement_features,
            scale_features,
            context_available,
        )

    def forward(self, batch, *, return_components=False):
        endpoint_mask = batch["endpoint_mask"].bool()
        encoded = [
            self._encode_context(batch["contexts"][horizon], endpoint_mask)
            for horizon in self.horizons
        ]
        query_hidden = torch.stack([values[0] for values in encoded], dim=1)
        context_available = torch.stack(
            [values[3] for values in encoded], dim=1
        )
        query_hidden = self.horizon_transformer(
            query_hidden,
            src_key_padding_mask=~context_available,
        )
        query_hidden = query_hidden.masked_fill(
            ~context_available.unsqueeze(-1), 0
        )
        movement_features = torch.stack(
            [values[1] for values in encoded], dim=1
        )
        scale_features = torch.stack([values[2] for values in encoded], dim=1)
        num_origins, num_horizons = query_hidden.shape[:2]
        decode_mask = context_available
        features = DecoderFeatures(
            query_hidden=query_hidden[decode_mask],
            movement_features=movement_features[decode_mask],
            log_meters_per_pixel=scale_features[decode_mask],
        )

        def restore_horizons(values):
            output = values.new_zeros(
                num_origins, num_horizons, *values.shape[1:]
            )
            output[decode_mask] = values
            return output

        if return_components:
            component_targets = torch.stack(
                [
                    batch["targets"][horizon]["target_loc_rowmajor"][
                        endpoint_mask
                    ]
                    for horizon in self.horizons
                ],
                dim=1,
            )[decode_mask]
            available_target_log_probs, available_log_mixture = self.decoder(
                features,
                component_targets=component_targets,
            )
            target_log_probs = restore_horizons(available_target_log_probs)
            log_mixture = restore_horizons(available_log_mixture)
        else:
            heatmaps = restore_horizons(self.decoder(features))

        batch_size, num_endpoints = endpoint_mask.shape

        def scatter(values):
            output = values.new_zeros(
                batch_size, num_endpoints, *values.shape[1:]
            )
            output[endpoint_mask] = values
            return output

        out = {"query_hidden": scatter(query_hidden)}
        if return_components:
            out["target_component_log_probs"] = scatter(
                target_log_probs.reshape(num_origins, num_horizons, -1)
            )
            out["log_mixture"] = scatter(
                log_mixture.reshape(num_origins, num_horizons, -1)
            )
        else:
            out["next_step_heatmaps"] = scatter(heatmaps)
            out["next_step_logits"] = out["next_step_heatmaps"].flatten(3)
        return out
