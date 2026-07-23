import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from step_lvm.decoder import (
    LinearCellDecoder,
    MovementKernelDecoder,
    QueryConditionedUNetDecoder,
)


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
        num_filters=4,
    ):
        super().__init__()
        if num_filters < 1:
            raise ValueError("num_filters must be positive")
        mask_h, mask_w = mask_hw
        self.mask_h = mask_h
        self.mask_w = mask_w
        self.vocab_size = mask_h * mask_w
        self.image_h, self.image_w = image_grid_hw
        self.num_image_tokens = self.image_h * self.image_w
        self.requires_spatial_features = decoder == "unet"
        self.requires_movement_features = decoder == "movement"

        if self.num_image_tokens:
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
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )
        if decoder == "linear":
            self.decoder = LinearCellDecoder(d_model, mask_hw)
        elif decoder == "movement":
            self.decoder = MovementKernelDecoder(
                d_model,
                mask_hw,
                num_filters=num_filters,
            )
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
        movement_features=None,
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
        elif self.requires_movement_features:
            heatmaps_flat = self.decoder(
                query_hidden_flat,
                rearrange(movement_features, "b t d -> (b t) d"),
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
