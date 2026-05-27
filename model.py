from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CandidateEncoder(nn.Module):
    def __init__(
        self,
        *,
        token_dim,
        candidate_dim,
        candidate_valid_dim,
        d_model=128,
        hidden=256,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        phi_dim = int(token_dim) + int(candidate_dim) + int(candidate_valid_dim)

        self.trunk = nn.Sequential(
            nn.Linear(phi_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(
        self,
        *,
        token_features,
        candidate_features,
        candidate_raster_valid,
        candidate_mask,
        step_mask,
    ):
        batch_size, seq_len, candidate_count, _ = candidate_features.shape
        step_mask = step_mask.bool()
        candidate_mask = candidate_mask.bool() & step_mask.unsqueeze(-1)

        token_rep = token_features.unsqueeze(2).expand(batch_size, seq_len, candidate_count, -1)
        phi = torch.cat([token_rep, candidate_features, candidate_raster_valid.float()], dim=-1)
        phi = torch.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)

        candidate_embed = self.trunk(phi)
        candidate_embed = candidate_embed * candidate_mask.unsqueeze(-1).to(candidate_embed.dtype)
        return candidate_embed


class ChoiceHistory(nn.Module):
    def __init__(
        self,
        *,
        d_model=128,
        event_hidden=256,
        num_history_layers=1,
        num_heads=1,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.event_head = nn.Sequential(
            nn.LayerNorm(3 * d_model + 3),
            nn.Linear(3 * d_model + 3, event_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(event_hidden, d_model),
        )

        history_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(history_layer, num_layers=num_history_layers)

        self.h_init = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.h_init, std=0.02)

    def forward(
        self,
        *,
        token_features,
        candidate_embed,
        candidate_raster_valid,
        candidate_mask,
        target_index,
        step_mask,
    ):
        del token_features
        batch_size, seq_len, candidate_count, candidate_dim = candidate_embed.shape
        if candidate_dim != self.d_model:
            raise ValueError(f"candidate_embed dim {candidate_dim} != d_model {self.d_model}")

        step_mask = step_mask.bool()
        candidate_mask = candidate_mask.bool() & step_mask.unsqueeze(-1)
        safe_target = target_index.clamp(0, candidate_count - 1)

        chosen_mask = F.one_hot(safe_target, num_classes=candidate_count).bool() & step_mask.unsqueeze(-1)
        chosen_embed = candidate_embed.gather(
            2,
            safe_target[:, :, None, None].expand(-1, -1, 1, self.d_model),
        ).squeeze(2)
        chosen_value = self.v_proj(chosen_embed)

        q = self.q_proj(chosen_embed)
        k = self.k_proj(candidate_embed)
        v = self.v_proj(candidate_embed)
        attn_logits = (q.unsqueeze(2) * k).sum(dim=-1) / math.sqrt(self.d_model)
        pseudo_mask = candidate_mask & ~chosen_mask
        has_pseudo = pseudo_mask.any(dim=-1, keepdim=True)
        safe_logits = attn_logits.masked_fill(~pseudo_mask, float("-inf")).masked_fill(~has_pseudo, 0.0)
        attention_weights = torch.softmax(safe_logits, dim=-1)
        attention_weights = torch.where(pseudo_mask, attention_weights, torch.zeros_like(attention_weights))
        attention_weights = torch.where(has_pseudo, attention_weights, torch.zeros_like(attention_weights))
        attended = (attention_weights.unsqueeze(-1) * v).sum(dim=2)

        candidate_valid_dim = int(candidate_raster_valid.shape[-1])
        if candidate_valid_dim:
            valid_float = candidate_raster_valid.float()
            chosen_valid = valid_float.gather(
                2,
                safe_target[:, :, None, None].expand(-1, -1, 1, candidate_valid_dim),
            ).squeeze(2)
            pseudo_valid_sum = (valid_float * pseudo_mask.unsqueeze(-1).to(valid_float.dtype)).sum(dim=(2, 3)).unsqueeze(-1)
            pseudo_count = pseudo_mask.sum(dim=-1, keepdim=True).float()
            pseudo_valid_denom = pseudo_count * float(candidate_valid_dim)
            frac_valid_pseudo = torch.where(
                pseudo_valid_denom > 0,
                pseudo_valid_sum / pseudo_valid_denom,
                torch.zeros_like(pseudo_valid_sum),
            )
            frac_valid_chosen = chosen_valid.mean(dim=-1, keepdim=True)
        else:
            pseudo_count = pseudo_mask.sum(dim=-1, keepdim=True).float()
            frac_valid_pseudo = candidate_embed.new_zeros((batch_size, seq_len, 1))
            frac_valid_chosen = candidate_embed.new_zeros((batch_size, seq_len, 1))

        availability_summary = torch.cat(
            [
                torch.log1p(pseudo_count),
                frac_valid_pseudo,
                frac_valid_chosen,
            ],
            dim=-1,
        )
        availability_summary = availability_summary * step_mask.unsqueeze(-1).to(availability_summary.dtype)

        event_inputs = torch.cat(
            [chosen_embed, attended, chosen_value - attended, availability_summary],
            dim=-1,
        )
        events = self.event_head(event_inputs)
        events = events * step_mask.unsqueeze(-1).to(events.dtype)

        history_inputs = torch.cat(
            [self.h_init.view(1, 1, -1).expand(batch_size, 1, -1), events[:, :-1]],
            dim=1,
        )
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=history_inputs.device, dtype=torch.bool),
            diagonal=1,
        )
        history_pad_mask = torch.cat(
            [
                torch.zeros((batch_size, 1), device=history_inputs.device, dtype=torch.bool),
                ~step_mask[:, :-1],
            ],
            dim=1,
        )
        history = self.history_encoder(
            history_inputs,
            mask=causal_mask,
            src_key_padding_mask=history_pad_mask,
        )
        history = history * step_mask.unsqueeze(-1).to(history.dtype)

        return {
            "history": history,
            "events": events,
            "attention_weights": attention_weights,
        }


class MoveFormerHistory(nn.Module):
    def __init__(
        self,
        *,
        token_dim,
        d_model=128,
        num_history_layers=6,
        num_heads=8,
        dropout=0.1,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.d_model = int(d_model)

        self.token_proj = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, d_model),
        )
        history_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(history_layer, num_layers=num_history_layers)
        self.history_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        *,
        token_features,
        candidate_embed,
        candidate_raster_valid,
        candidate_mask,
        target_index,
        step_mask,
    ):
        del candidate_embed, candidate_raster_valid, candidate_mask, target_index
        if token_features.shape[-1] != self.token_dim:
            raise ValueError(f"token_features dim {token_features.shape[-1]} != token_dim {self.token_dim}")

        step_mask = step_mask.bool()
        seq_len = token_features.shape[1]
        history_inputs = torch.nan_to_num(token_features, nan=0.0, posinf=0.0, neginf=0.0)
        history_inputs = self.token_proj(history_inputs)

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=history_inputs.device, dtype=torch.bool),
            diagonal=1,
        )
        history = self.history_encoder(
            history_inputs,
            mask=causal_mask,
            src_key_padding_mask=~step_mask,
        )
        history = self.history_norm(history)
        history = history * step_mask.unsqueeze(-1).to(history.dtype)
        return {
            "history": history,
        }


class SimpleChoiceForecastHead(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 128,
        hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)

        self.score_mlp = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        *,
        history,
        candidate_embed,
        step_mask,
        candidate_mask,
        offset=None,
    ):
        batch_size, seq_len, candidate_count, candidate_dim = candidate_embed.shape

        if candidate_dim != self.d_model:
            raise ValueError(f"candidate_embed dim {candidate_dim} != d_model {self.d_model}")

        if history.shape != (batch_size, seq_len, candidate_dim):
            raise ValueError(
                f"history shape should be {(batch_size, seq_len, candidate_dim)}, got {tuple(history.shape)}"
            )

        step_mask = step_mask.bool()
        candidate_mask = candidate_mask.bool() & step_mask.unsqueeze(-1)

        history = torch.nan_to_num(history, nan=0.0, posinf=0.0, neginf=0.0)
        candidate_embed = torch.nan_to_num(candidate_embed, nan=0.0, posinf=0.0, neginf=0.0)

        history_rep = history.unsqueeze(2).expand(batch_size, seq_len, candidate_count, candidate_dim)

        score_input = torch.cat(
            [
                history_rep,
                candidate_embed,
                history_rep * candidate_embed,
            ],
            dim=-1,
        )

        scores = self.score_mlp(score_input).squeeze(-1)

        if offset is not None:
            scores = scores + offset

        scores = scores.masked_fill(~candidate_mask, -1e9)
        scores = scores.masked_fill(~step_mask.unsqueeze(-1), -1e9)

        return {
            "scores": scores,
        }


class AttentionChoiceForecastHead(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 128,
        hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.score_mlp = nn.Sequential(
            nn.LayerNorm(5 * d_model),
            nn.Linear(5 * d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        *,
        history,
        candidate_embed,
        step_mask,
        candidate_mask,
        offset=None,
        return_attention: bool = True,
    ):
        batch_size, seq_len, candidate_count, candidate_dim = candidate_embed.shape

        if candidate_dim != self.d_model:
            raise ValueError(f"candidate_embed dim {candidate_dim} != d_model {self.d_model}")

        if history.shape != (batch_size, seq_len, candidate_dim):
            raise ValueError(
                f"history shape should be {(batch_size, seq_len, candidate_dim)}, got {tuple(history.shape)}"
            )

        step_mask = step_mask.bool()
        candidate_mask = candidate_mask.bool() & step_mask.unsqueeze(-1)

        history = torch.nan_to_num(history, nan=0.0, posinf=0.0, neginf=0.0)
        candidate_embed = torch.nan_to_num(candidate_embed, nan=0.0, posinf=0.0, neginf=0.0)

        q = self.q_proj(history)
        k = self.k_proj(candidate_embed)
        v = self.v_proj(candidate_embed)

        attn_logits = (q.unsqueeze(2) * k).sum(dim=-1) / math.sqrt(candidate_dim)

        has_candidate = candidate_mask.any(dim=-1, keepdim=True)

        safe_logits = attn_logits.masked_fill(~candidate_mask, float("-inf"))
        safe_logits = torch.where(
            has_candidate,
            safe_logits,
            torch.zeros_like(safe_logits),
        )

        set_attention = torch.softmax(safe_logits, dim=-1)
        set_attention = torch.where(
            candidate_mask,
            set_attention,
            torch.zeros_like(set_attention),
        )
        set_attention = torch.where(
            has_candidate,
            set_attention,
            torch.zeros_like(set_attention),
        )

        set_context = (set_attention.unsqueeze(-1) * v).sum(dim=2)
        set_context = set_context * step_mask.unsqueeze(-1).to(set_context.dtype)

        history_rep = history.unsqueeze(2).expand(batch_size, seq_len, candidate_count, candidate_dim)
        set_context_rep = set_context.unsqueeze(2).expand(batch_size, seq_len, candidate_count, candidate_dim)

        score_input = torch.cat(
            [
                history_rep,
                candidate_embed,
                history_rep * candidate_embed,
                set_context_rep,
                candidate_embed - set_context_rep,
            ],
            dim=-1,
        )

        scores = self.score_mlp(score_input).squeeze(-1)

        if offset is not None:
            scores = scores + offset

        scores = scores.masked_fill(~candidate_mask, -1e9)
        scores = scores.masked_fill(~step_mask.unsqueeze(-1), -1e9)

        outputs = {
            "scores": scores,
        }

        if return_attention:
            outputs["set_attention"] = set_attention

        return outputs


class MovementChoiceModel(nn.Module):
    def __init__(self, candidate_encoder, history_module, forecast_head, *, use_proposal_offset=True):
        super().__init__()
        self.candidate_encoder = candidate_encoder
        self.history_module = history_module
        self.forecast_head = forecast_head
        self.use_proposal_offset = bool(use_proposal_offset)

    def forward(
        self,
        *,
        token_features,
        candidate_features,
        candidate_raster_valid,
        candidate_proposal_features,
        candidate_mask,
        target_index,
        step_mask,
    ):
        candidate_embed = self.candidate_encoder(
            token_features=token_features,
            candidate_features=candidate_features,
            candidate_raster_valid=candidate_raster_valid,
            candidate_mask=candidate_mask,
            step_mask=step_mask,
        )

        history_out = self.history_module(
            token_features=token_features,
            candidate_embed=candidate_embed,
            candidate_raster_valid=candidate_raster_valid,
            candidate_mask=candidate_mask,
            target_index=target_index,
            step_mask=step_mask,
        )

        offset = None
        if self.use_proposal_offset:
            offset = -candidate_proposal_features.squeeze(-1)

        forecast_out = self.forecast_head(
            history=history_out["history"],
            candidate_embed=candidate_embed,
            step_mask=step_mask,
            candidate_mask=candidate_mask,
            offset=offset,
        )

        return {
            **history_out,
            "candidate_embed": candidate_embed,
            **forecast_out,
        }


__all__ = [
    "AttentionChoiceForecastHead",
    "CandidateEncoder",
    "ChoiceHistory",
    "MoveFormerHistory",
    "MovementChoiceModel",
    "SimpleChoiceForecastHead",
]
