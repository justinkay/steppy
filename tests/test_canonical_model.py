import copy

import torch
from torch.nn import functional as F

from steppy.config import load_config
from steppy.model import GaussianFourierModel, apply_rope
from steppy.training import initialize_ema, query_loss, update_ema


def small_model(dropout=0):
    config = load_config("configs/models/raw-gaussian-fourier.yaml")["model"]
    config.update(
        d_model=32,
        n_layers=2,
        n_heads=2,
        mlp_ratio=2,
        dropout=dropout,
        rope_temporal_dim=8,
        decoder_hidden_dim=8,
        fourier_num_frequencies=8,
    )
    return GaussianFourierModel(12, **config)


def batch(length=6):
    return {
        "calendar_features": torch.randn(2, length, 4),
        "observation_positions_m": torch.randn(2, length, 2, dtype=torch.float64),
        "observation_times_hours": torch.arange(length, dtype=torch.float64)
        .expand(2, -1)
        .clone(),
        "taxon_node_ids": torch.tensor([[1, 2, 3, 0, 0, 0, 0], [4, 5, 6, 7, 8, 9, 10]]),
        "log_meters_per_pixel": torch.tensor([[2.0], [3.0]]),
        "log_horizon_hours": torch.tensor([[0.0], [1.0]]),
        "query_indices": torch.tensor([[1, length - 1], [0, length - 2]]),
    }


def test_standard_initialization_and_fixed_bank_restore():
    torch.manual_seed(13)
    first = small_model()
    torch.manual_seed(13)
    second = small_model()
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[key], atol=0, rtol=0)
    # The actual four-input Linear uses PyTorch's standard U(-.5,.5).
    projection = first.observations.observation_proj.weight
    assert projection.abs().max() <= 0.5 and projection.abs().max() > 1 / 7**0.5
    expected = torch.randn(8, 2, generator=torch.Generator().manual_seed(1)) * 4
    torch.testing.assert_close(
        first.decoder.fourier_frequencies, expected, atol=0, rtol=0
    )
    with torch.no_grad():
        first.decoder.fourier_frequencies.add_(1)
    second.load_state_dict(first.state_dict(), strict=True)
    torch.testing.assert_close(
        first.decoder.coordinate_features(),
        second.decoder.coordinate_features(),
        atol=0,
        rtol=0,
    )
    ema = initialize_ema(second)
    with torch.no_grad():
        second.decoder.fourier_frequencies.add_(2)
        second.decoder.query.bias.add_(1)
    before = ema["decoder.query.bias"].clone()
    update_ema(ema, second, 0.999)
    torch.testing.assert_close(
        ema["decoder.fourier_frequencies"],
        second.decoder.fourier_frequencies,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        ema["decoder.query.bias"], before * 0.999 + second.decoder.query.bias * 0.001
    )


def test_grid_orientation_unit_square_sin_then_cos_and_precision():
    decoder = small_model().decoder
    with torch.no_grad():
        decoder.fourier_frequencies.zero_()
        decoder.fourier_frequencies[:2] = torch.eye(2) / 2
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features = decoder.coordinate_features()
    assert features.dtype == torch.float32
    torch.testing.assert_close(
        decoder.coordinate_xy[[0, 100, 5100, 10100, 10200]],
        torch.tensor([[0.0, 1.0], [1.0, 1.0], [0.5, 0.5], [0.0, 0.0], [1.0, 0.0]]),
        atol=1e-7,
        rtol=0,
    )
    torch.testing.assert_close(features[5100, :2], torch.ones(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(features[5100, 8:10], torch.zeros(2), atol=1e-6, rtol=0)


def test_causality_prefix_effectiveness_padding_and_query_gathering():
    torch.manual_seed(7)
    model = small_model().eval()
    inputs = batch()
    initial = model.encode(inputs)
    changed = copy.deepcopy(inputs)
    changed["calendar_features"][:, 3:] += 100
    changed["observation_positions_m"][:, 3:] += 100
    changed["observation_times_hours"][:, 3:] += 100
    after = model.encode(changed)
    torch.testing.assert_close(initial[:, :6], after[:, :6], atol=0, rtol=0)
    assert not torch.equal(initial[:, 6:], after[:, 6:])
    changed = copy.deepcopy(inputs)
    changed["taxon_node_ids"].zero_()
    assert not torch.allclose(model(inputs), model(changed))
    shifted = copy.deepcopy(inputs)
    shifted["observation_positions_m"] += 10
    shifted["observation_times_hours"] += 12
    torch.testing.assert_close(model(inputs), model(shifted), atol=1e-5, rtol=1e-5)
    padded = copy.deepcopy(inputs)
    for name in (
        "calendar_features",
        "observation_positions_m",
        "observation_times_hours",
    ):
        value = inputs[name]
        padded[name] = torch.cat((value, torch.randn_like(value)), dim=1)
    torch.testing.assert_close(model(inputs), model(padded), atol=1e-5, rtol=1e-5)
    rows = torch.arange(2)[:, None]
    torch.testing.assert_close(
        model(inputs),
        model.decoder(initial[rows, 3 + inputs["query_indices"]]),
        atol=0,
        rtol=0,
    )


def test_taxonomy_mask_mean_depth_and_no_unknown_rank_leak():
    model = small_model()
    embed = model.observations.taxon_embedder
    ids = torch.tensor([[1, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]])
    result = embed(ids)
    expected = embed.proj(
        torch.stack(
            (
                (
                    embed.node_embed.weight[1]
                    + embed.rank_embed.weight[0]
                    + embed.node_embed.weight[2]
                    + embed.rank_embed.weight[1]
                )
                / 2
                + embed.depth_embed.weight[2],
                embed.depth_embed.weight[1],
            )
        )
    )
    torch.testing.assert_close(result, expected)
    with torch.no_grad():
        embed.rank_embed.weight[2:] += 100
    torch.testing.assert_close(embed(ids), result, atol=0, rtol=0)


def test_attention_one_softmax_unrotated_prefix_and_backward():
    torch.manual_seed(5)
    transformer = small_model().transformer
    hidden = torch.randn(2, 8, 32, requires_grad=True)
    positions = torch.randn(2, 5, 3)
    result = transformer(hidden, positions)
    manual = hidden
    all_positions = F.pad(positions, (0, 0, 3, 0))
    mask = torch.ones(8, 8, dtype=torch.bool).triu(1)
    mask[:3, :3] = False
    for i, layer in enumerate(transformer.layers):
        x = layer.norm1(manual)
        q, k, v = (
            F.linear(x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            .reshape(2, 8, 3, 2, 16)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        angles = transformer.rotary_angles(all_positions, i)
        rq, rk = apply_rope(q, angles.cos(), angles.sin()), apply_rope(
            k, angles.cos(), angles.sin()
        )
        scores = (
            torch.cat(
                (
                    q @ k[..., :3, :].transpose(-2, -1),
                    rq @ rk[..., 3:, :].transpose(-2, -1),
                ),
                dim=-1,
            )
            * 16**-0.5
        )
        probs = scores.masked_fill(mask, -float("inf")).softmax(-1)
        attended = (probs @ v).transpose(1, 2).reshape(2, 8, 32)
        manual = manual + layer.self_attn.out_proj(attended)
        manual = manual + layer._ff_block(layer.norm2(manual))
    manual = transformer.norm(manual)
    torch.testing.assert_close(result, manual, atol=1e-5, rtol=1e-5)
    parameters = [hidden, transformer.layers[0].self_attn.in_proj_weight]
    cotangent = torch.randn_like(result) / result.numel() ** 0.5
    a = torch.autograd.grad(result, parameters, cotangent, retain_graph=True)
    b = torch.autograd.grad(manual, parameters, cotangent)
    for actual, expected in zip(a, b):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)


def test_query_loss_is_global_query_mean_and_masked_padding_has_no_gradient():
    logits = torch.randn(2, 3, 10, requires_grad=True)
    targets = torch.tensor([[1, 2, 3], [4, 0, 0]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    loss = query_loss(logits, targets, mask)
    expected = (
        sum(
            F.cross_entropy(logits[b, q][None], targets[b, q][None])
            for b, q in mask.nonzero()
        )
        / 4
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(logits.grad[~mask]) == 0


def test_strict_offline_mapping_and_production_parameter_count():
    from scripts.import_reference import map_state
    from steppy.artifacts import reference_manifest

    config = load_config("configs/models/raw-gaussian-fourier.yaml")["model"]
    model = GaussianFourierModel(261, **config)
    assert (
        sum(p.numel() for p in model.parameters())
        == reference_manifest()["parameter_count"]
        == 28677376
    )
    small = small_model()
    old = {}
    for key, value in small.state_dict().items():
        name = (
            key.replace("observations.", "backbone.sequence_builder.", 1)
            if key.startswith("observations.")
            else "backbone." + key if key.startswith("transformer.") else key
        )
        if key == "observations.observation_proj.weight":
            value = torch.cat((torch.zeros(value.shape[0], 3), value), dim=1)
        if key == "observations.type_embed.weight":
            value = torch.cat(
                (value[:2], torch.zeros(5, value.shape[1]), value[2:]), dim=0
            )
        old[name] = value.clone()
    mapped, mapping = map_state(old, small)
    assert mapping["observations.observation_proj.weight"]["operation"] == "columns 3:7"
    assert mapping["observations.type_embed.weight"]["operation"] == "rows [0, 1, 7]"
    for key, value in small.state_dict().items():
        torch.testing.assert_close(mapped[key], value, atol=0, rtol=0)
    import pytest

    with pytest.raises(ValueError, match="unmapped"):
        map_state({**old, "unused": torch.tensor(1)}, small)
    del old["decoder.query.bias"]
    with pytest.raises(KeyError):
        map_state(old, small)
