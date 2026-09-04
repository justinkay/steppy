import torch
import torch.nn as nn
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
