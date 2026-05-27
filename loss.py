from __future__ import annotations

import torch.nn.functional as F


def masked_choice_loss(
    *,
    scores,
    target_index,
    step_mask,
    candidate_mask,
):
    batch_size, seq_len, candidate_count = scores.shape

    step_mask = step_mask.bool()
    candidate_mask = candidate_mask.bool() & step_mask.unsqueeze(-1)

    valid_target = (target_index >= 0) & (target_index < candidate_count)
    safe_target = target_index.clamp(0, candidate_count - 1)

    target_is_available = candidate_mask.gather(
        2,
        safe_target.unsqueeze(-1),
    ).squeeze(-1)

    valid_loss = step_mask & valid_target & target_is_available

    loss_flat = F.cross_entropy(
        scores.reshape(batch_size * seq_len, candidate_count),
        safe_target.reshape(batch_size * seq_len),
        reduction="none",
    )

    loss = loss_flat.view(batch_size, seq_len)

    denom = valid_loss.float().sum().clamp_min(1.0)
    return (loss * valid_loss.float()).sum() / denom


__all__ = ["masked_choice_loss"]
