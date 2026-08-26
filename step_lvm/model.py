import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from step_lvm.decoder import DecoderFeatures
from step_lvm.sequence import StepSequenceLayout


def build_transformer_encoder(d_model,
        n_heads,
        n_layers,
        mlp_ratio,
        layout: StepSequenceLayout,
        dropout=0.1,):

    if layout.num_image_tokens:
        encoder_layer = TrajAndMapTransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layout=layout,
        )
    else:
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
    

class TrajAndMapTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """Transformer layer that evaluates map and non-map query rows separately."""

    def __init__(self, *args, layout: StepSequenceLayout, **kwargs):
        super().__init__(*args, **kwargs)
        self.layout = layout

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        batch_size, seq_len, d_model = x.shape
        num_heads = self.self_attn.num_heads
        head_dim = d_model // num_heads
        layout = self.layout
        num_timesteps = layout.num_timesteps(seq_len)

        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.unflatten(-1, (3, num_heads, head_dim)).permute(2, 0, 3, 1, 4)
        block_shape = (num_timesteps, layout.block_len)
        q_blocks = q[:, :, layout.PREFIX_LEN :].unflatten(2, block_shape)
        k_blocks = k[:, :, layout.PREFIX_LEN :].unflatten(2, block_shape)
        v_blocks = v[:, :, layout.PREFIX_LEN :].unflatten(2, block_shape)
        dropout_p = self.self_attn.dropout if self.training else 0.0

        non_image_q_blocks = torch.cat(
            [
                q_blocks[:, :, :, : layout.OBSERVED_LEN],
                q_blocks[:, :, :, layout.query_offset :],
            ],
            dim=3,
        )
        non_image_q = torch.cat(
            [q[:, :, : layout.PREFIX_LEN], non_image_q_blocks.flatten(2, 3)],
            dim=2,
        )
        mask_blocks = attn_mask[layout.PREFIX_LEN :].unflatten(0, block_shape)
        non_image_mask = torch.cat(
            [
                attn_mask[: layout.PREFIX_LEN],
                torch.cat(
                    [
                        mask_blocks[:, : layout.OBSERVED_LEN],
                        mask_blocks[:, layout.query_offset :],
                    ],
                    dim=1,
                ).flatten(0, 1),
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

        prefix_k = (
            k[:, :, : layout.PREFIX_LEN]
            .unsqueeze(2)
            .expand(-1, -1, num_timesteps, -1, -1)
        )
        prefix_v = (
            v[:, :, : layout.PREFIX_LEN]
            .unsqueeze(2)
            .expand(-1, -1, num_timesteps, -1, -1)
        )
        image_q = q_blocks[:, :, :, layout.image_slice].transpose(1, 2)
        image_k = torch.cat(
            [prefix_k, k_blocks[:, :, :, : layout.query_offset]], dim=3
        ).transpose(1, 2)
        image_v = torch.cat(
            [prefix_v, v_blocks[:, :, :, : layout.query_offset]], dim=3
        ).transpose(1, 2)
        first_image_rows = slice(
            layout.PREFIX_LEN + layout.image_slice.start,
            layout.PREFIX_LEN + layout.image_slice.stop,
        )
        image_out = F.scaled_dot_product_attention(
            image_q,
            image_k,
            image_v,
            attn_mask=attn_mask[
                first_image_rows,
                : layout.PREFIX_LEN + layout.query_offset,
            ],
            dropout_p=dropout_p,
        ).transpose(1, 2)

        non_image_out_blocks = non_image_out[:, :, layout.PREFIX_LEN :].unflatten(
            2,
            (num_timesteps, layout.OBSERVED_LEN + layout.TRAILING_LEN),
        )
        blocks = torch.cat(
            [
                non_image_out_blocks[:, :, :, : layout.OBSERVED_LEN],
                image_out,
                non_image_out_blocks[:, :, :, layout.OBSERVED_LEN :],
            ],
            dim=3,
        )
        out = torch.cat(
            [non_image_out[:, :, : layout.PREFIX_LEN], blocks.flatten(2, 3)],
            dim=2,
        )
        out = out.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        return self.dropout1(self.self_attn.out_proj(out))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        # Step-LVM supplies the full mask, so padding and causal hints are unused.
        x = src
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
        return x + self._ff_block(self.norm2(x))


class Steppy(nn.Module):
    def __init__(self, encoder, transformer, decoder):
        super().__init__()
        self.encoder = encoder
        self.transformer = transformer
        self.decoder = decoder
        self.layout = encoder.layout

    def forward(self, batch, *, return_components=False) -> dict[str, torch.Tensor]:
        encoded = self.encoder(batch)

        num_timesteps = self.layout.num_timesteps(encoded.sequence.shape[1])
        attention_mask = self.layout.attention_mask(
            num_timesteps, encoded.sequence.device
        )
        hidden = self.transformer(
            encoded.sequence,
            mask=attention_mask,
            is_causal=False,
        )

        batch_size = hidden.shape[0]
        step_query_positions = self.layout.step_query_positions(
            num_timesteps, hidden.device
        )
        query_hidden = hidden[:, step_query_positions, :]
        query_hidden_flat = rearrange(query_hidden, "b t d -> (b t) d")

        image_hidden = None
        if encoded.spatial_skips is not None:
            timestep_hidden = hidden[:, self.layout.PREFIX_LEN :].reshape(
                batch_size,
                num_timesteps,
                self.layout.block_len,
                -1,
            )
            image_hidden = rearrange(
                timestep_hidden[:, :, self.layout.image_slice],
                "b t (h w) d -> (b t) d h w",
                h=self.layout.image_h,
                w=self.layout.image_w,
            )
        del hidden
        log_meters_per_pixel = batch.get("scale_features")
        if log_meters_per_pixel is not None:
            log_meters_per_pixel = log_meters_per_pixel[:, None].expand(
                -1, num_timesteps, -1
            ).reshape(-1, 1)

        features = DecoderFeatures(
            query_hidden=query_hidden_flat,
            movement_features=rearrange(
                batch["movement_features"], "b t d -> (b t) d"
            ),
            log_meters_per_pixel=log_meters_per_pixel,
            image_hidden=image_hidden,
            spatial_skips=encoded.spatial_skips,
            input_image=encoded.input_image,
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
        encoder,
        transformer,
        horizon_transformer,
        decoder,
        horizons,
    ):
        super().__init__()
        self.encoder = encoder
        self.transformer = transformer
        self.horizon_transformer = horizon_transformer
        self.decoder = decoder
        self.horizons = tuple(horizons)
        self.layout = encoder.layout

    def _encode_context(self, context, endpoint_mask):
        context_available = context["context_available"][endpoint_mask].bool()
        flat = {
            key: value[endpoint_mask][context_available]
            for key, value in context.items()
            if key != "context_available"
        }
        num_origins = context_available.shape[0]
        query_hidden = context["scale_features"].new_zeros(
            num_origins, self.encoder.sequence_builder.d_model
        )
        movement_features = context["movement_features"].new_zeros(
            num_origins, context["movement_features"].shape[-1]
        )
        scale_features = context["scale_features"].new_zeros(
            num_origins, context["scale_features"].shape[-1]
        )
        if bool(context_available.any()):
            encoded = self.encoder(flat)
            num_timesteps = self.layout.num_timesteps(
                encoded.sequence.shape[1]
            )
            hidden = self.transformer(
                encoded.sequence,
                mask=self.layout.attention_mask(
                    num_timesteps, encoded.sequence.device
                ),
                is_causal=False,
            )
            encoded_query_hidden = hidden[
                :,
                self.layout.step_query_positions(
                    num_timesteps, hidden.device
                ),
            ]
            query_timestep = flat["real_mask"].sum(1).long() - 1
            row = torch.arange(len(query_timestep), device=hidden.device)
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
        num_origins, num_horizons, _ = query_hidden.shape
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
