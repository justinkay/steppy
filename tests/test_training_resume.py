import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from steppy.artifacts import (
    CHECKPOINT_FORMAT,
    WEIGHTS_FORMAT,
    artifact_identities,
    benchmark_manifest,
    sha256,
)
from steppy.config import ROOT, load_config
from steppy.data import TrainingBatches
from steppy.evaluation import load_evaluation_model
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


@pytest.mark.parametrize("publication", ["complete", "first", "later"])
def test_cleaned_run_resume_weights_optimizer_ema_rng_and_sample_index(
    tmp_path, monkeypatch, publication
):
    c = load_config("configs/models/steppy.yaml")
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
    c["data"]["taxonomy_csv"] = str(ROOT / "taxonomy_mappings.csv")
    original_taxonomy = load_taxonomy_vocabulary(c["data"]["taxonomy_csv"])
    paths = {}
    for key in (
        "train_dataset", "evaluation_dataset", "validation_manifest", "taxonomy_csv"
    ):
        path = tmp_path / key
        c["data"][key], original = str(path), Path(c["data"][key])
        if key.endswith("dataset"):
            path.mkdir()
            path = path / "manifest.json"
        path.write_bytes(original.read_bytes() if key == "taxonomy_csv" else b"{}\n")
        paths[key] = path
    benchmark = benchmark_manifest()
    benchmark["sha256"].update({key: sha256(path) for key, path in paths.items()})
    monkeypatch.setattr("steppy.artifacts.benchmark_manifest", lambda *args: benchmark)
    original_identities = artifact_identities(c)
    paths["train_dataset"].write_text('{"fixture": "cleaned"}\n')
    with paths["taxonomy_csv"].open("a") as handle:
        handle.write("Unknown taxon,,,,,,,,,,,\n")
    identities = artifact_identities(c)
    for key in ("train_dataset", "taxonomy_csv"):
        assert identities[key] != original_identities[key]
        assert identities[key] == sha256(paths[key])
    taxonomy = load_taxonomy_vocabulary(c["data"]["taxonomy_csv"])
    assert taxonomy.node_to_id == original_taxonomy.node_to_id
    assert not taxonomy.encode("Unknown taxon")[0].any()
    device = torch.device("cpu")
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
        if step == 2 or (step == 1 and publication == "later"):
            payload = checkpoint_payload(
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
                {"step": step, "metric": 1.0},
            )
            assert payload["format"] == CHECKPOINT_FORMAT
            if step == 1 or publication == "complete":
                saved = save_checkpoint(tmp_path, payload)
            else:
                def interrupted(*args):
                    raise OSError("interrupted before last.pt publication")

                with monkeypatch.context() as patch:
                    patch.setattr("steppy.training.replace_link", interrupted)
                    with pytest.raises(OSError, match="interrupted"):
                        save_checkpoint(tmp_path, payload)
                saved = tmp_path / "checkpoints/last.pt"
                if publication == "first":
                    assert not saved.exists()
                else:
                    assert torch.load(saved, weights_only=False)["step"] == 1
    expected = copy.deepcopy(
        (model.state_dict(), optimizer.state_dict(), ema, torch.get_rng_state())
    )
    assert all(not torch.equal(before[k], v) for k, v in model.named_parameters())
    assert_equal(bank, ema["decoder.fourier_frequencies"])
    checkpoint, restored_taxonomy = load_resume(saved)
    assert checkpoint["format"] == CHECKPOINT_FORMAT
    assert checkpoint["step"] == 2
    assert checkpoint["selection"] == {"step": 2, "metric": 1.0}
    if publication == "complete":
        weights_path = tmp_path / "weights.pt"
        torch.save({
            **{key: checkpoint[key] for key in ("config", "taxonomy", "identities", "step")},
            "format": WEIGHTS_FORMAT,
            "model": checkpoint["ema"],
            "model_weights": "ema",
        }, weights_path)
        for path, expected_format in ((saved, CHECKPOINT_FORMAT), (weights_path, WEIGHTS_FORMAT)):
            digest = sha256(path)
            evaluation_model, _, metadata = load_evaluation_model(path, device)
            assert metadata["format"] == expected_format
            assert_equal(evaluation_model.state_dict(), checkpoint["ema"])
            assert sha256(path) == digest
    if publication != "complete":
        import train

        snapshot = tmp_path / "checkpoints/step_2.pt"
        digest = sha256(snapshot)

        def before_cuda_allocation(*args):
            assert saved.samefile(snapshot)
            raise RuntimeError("stop before CUDA allocation")

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "is_available", lambda: True)
            patch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
            patch.setattr(train, "build_model", before_cuda_allocation)
            with pytest.raises(RuntimeError, match="stop before CUDA"):
                train.run_training(c, tmp_path, resume=checkpoint)
        assert sha256(snapshot) == digest
        with pytest.raises(FileExistsError, match="immutable"):
            save_checkpoint(tmp_path, checkpoint)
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
    for key, path in paths.items():
        content = path.read_bytes()
        path.write_bytes(content + b"\n")
        error = (
            "resume artifact identities changed"
            if key in ("train_dataset", "taxonomy_csv")
            else f"benchmark artifact mismatch: {key}"
        )
        with pytest.raises(ValueError, match=error):
            load_resume(saved)
        path.write_bytes(content)


def test_workers_preserve_order_and_samples():
    c = load_config("configs/models/steppy.yaml")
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
