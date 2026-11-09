import copy
from types import SimpleNamespace

import torch

from steppy.config import load_config
from steppy.data import TrainingBatches
from steppy.taxonomy import load_taxonomy_vocabulary
from steppy.training import (
    build_model,
    checkpoint_payload,
    initialize_ema,
    load_resume,
    optimizer_for,
    restore_training,
    save_checkpoint,
    train_update,
    training_loader,
)
from tests.test_raw_data import source


def assert_equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b


def test_cleaned_run_resume_weights_optimizer_ema_rng_and_sample_index(
    tmp_path, monkeypatch
):
    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    c["model"].update(
        d_model=32,
        n_layers=2,
        n_heads=2,
        mlp_ratio=2,
        rope_temporal_dim=8,
        decoder_hidden_dim=8,
        fourier_num_frequencies=8,
    )
    c["training"].update(
        batch_size=2,
        num_workers=0,
        max_steps=4,
        validation_interval=2,
        pin_memory=False,
    )
    c["data"].update(context_length=12, horizon_min_hours=1, horizon_max_hours=2)
    s = source()
    compiled = SimpleNamespace(
        manifest=SimpleNamespace(study_order=["fixture"]),
        study=lambda name, **kwargs: s,
    )
    dataset = TrainingBatches(compiled, c["data"], c["training"])
    taxonomy = load_taxonomy_vocabulary(c["data"]["taxonomy_csv"])
    device = torch.device("cpu")
    identities = {"taxonomy_csv": taxonomy.csv_sha256}
    monkeypatch.setattr(
        "steppy.training.artifact_identities", lambda config: identities
    )
    torch.manual_seed(1)
    model = build_model(c, taxonomy, device)
    optimizer = optimizer_for(model, c, device)
    ema = initialize_ema(model)
    bank = ema["decoder.fourier_frequencies"].clone()
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    sequence = []
    saved = None
    rng = torch.get_rng_state().clone()
    iterator = iter(training_loader(dataset, c, 0))
    assert_equal(rng, torch.get_rng_state())
    for step, batch in enumerate(iterator, 1):
        sequence.append((batch["point_id_start"], batch["horizon_hours"]))
        loss, _ = train_update(model, optimizer, ema, batch, c, device)
        assert torch.isfinite(torch.tensor(loss))
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        if step == 2:
            saved = save_checkpoint(
                tmp_path,
                checkpoint_payload(
                    model,
                    optimizer,
                    ema,
                    step,
                    c,
                    taxonomy,
                    identities,
                    {"kind": "test"},
                    "test",
                    {"training": "test", "validation": "test-val"},
                    {"step": 2, "metric": 1.0},
                ),
            )
    expected = copy.deepcopy(
        (model.state_dict(), optimizer.state_dict(), ema, torch.get_rng_state())
    )
    assert all(not torch.equal(before[k], v) for k, v in model.named_parameters())
    assert_equal(bank, ema["decoder.fourier_frequencies"])
    checkpoint, restored_taxonomy = load_resume(saved)
    assert checkpoint["selection"] == {"step": 2, "metric": 1.0}
    torch.manual_seed(99)
    resumed = build_model(c, restored_taxonomy, device)
    resumed_optimizer = optimizer_for(resumed, c, device)
    resumed_ema = restore_training(checkpoint, resumed, resumed_optimizer)
    for index, batch in enumerate(training_loader(dataset, c, checkpoint["step"]), 2):
        assert (batch["point_id_start"], batch["horizon_hours"]) == sequence[index]
        train_update(resumed, resumed_optimizer, resumed_ema, batch, c, device)
    assert_equal(
        expected,
        (
            resumed.state_dict(),
            resumed_optimizer.state_dict(),
            resumed_ema,
            torch.get_rng_state(),
        ),
    )


def test_workers_preserve_order_and_samples():
    c = load_config("configs/models/raw-gaussian-fourier.yaml")
    c["training"].update(batch_size=2, max_steps=3, num_workers=0, pin_memory=False)
    c["data"].update(context_length=8, horizon_min_hours=1, horizon_max_hours=2)
    s = source()
    compiled = SimpleNamespace(
        manifest=SimpleNamespace(study_order=["fixture"]),
        study=lambda name, **kwargs: s,
    )
    dataset = TrainingBatches(compiled, c["data"], c["training"])
    expected = [
        (b["sample_index"], b["point_id_start"], b["horizon_hours"])
        for b in training_loader(dataset, c, 1)
    ]
    c["training"]["num_workers"] = 2
    actual = [
        (b["sample_index"], b["point_id_start"], b["horizon_hours"])
        for b in training_loader(dataset, c, 1)
    ]
    assert actual == expected
