"""Bounded production-shape smoke: two updates plus one resumed replay (three total)."""

import argparse
import copy
import json
from pathlib import Path
import time
import uuid

import torch

from steppy.artifacts import ROOT, artifact_identities, write_json
from steppy.compiled_data import CompiledDataset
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
    runtime_provenance,
    save_checkpoint,
    train_update,
    training_loader,
)
from steppy.wandb_logging import start_logging
from validate import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA bfloat16 required")
    config = load_config("configs/models/raw-gaussian-fourier.yaml")
    device = torch.device("cuda")
    taxonomy = load_taxonomy_vocabulary(config["data"]["taxonomy_csv"])
    identities = artifact_identities(config)
    provenance = {**runtime_provenance(device), "kind": "gpu-smoke"}
    write_json(run_dir / "provenance.json", provenance)
    torch.manual_seed(config["training"]["seed"])
    model = build_model(config, taxonomy, device)
    optimizer = optimizer_for(model, config, device)
    ema = initialize_ema(model)
    initial = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    bank = model.decoder.fourier_frequencies.clone()
    dataset = TrainingBatches(
        CompiledDataset(config["data"]["train_dataset"], taxonomy),
        config["data"],
        config["training"],
    )
    loader = training_loader(dataset, config, 0)
    iterator = iter(loader)
    run_id = uuid.uuid4().hex[:12]
    logging_ids = {"training": run_id, "validation": run_id + "-validation"}
    logger = start_logging(
        config,
        "training",
        run_id,
        run_dir,
        extra={"smoke": True, "runtime": provenance},
    )
    measurements = []
    start = time.monotonic()
    checkpoint = None
    for step in (1, 2):
        batch = next(iterator)
        assert batch["calendar_features"].shape == (8, 512, 4)
        loss, queries = train_update(model, optimizer, ema, batch, config, device)
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        torch.testing.assert_close(
            model.decoder.fourier_frequencies, bank, atol=0, rtol=0
        )
        torch.testing.assert_close(
            ema["decoder.fourier_frequencies"], bank, atol=0, rtol=0
        )
        record = {
            "completed_updates": step,
            "loss": loss,
            "valid_queries": queries,
            "horizon_hours": batch["horizon_hours"],
            "shape": list(batch["calendar_features"].shape),
            "max_memory_bytes": torch.cuda.max_memory_allocated(),
        }
        measurements.append(record)
        logger.log({k: v for k, v in record.items() if k != "shape"})
        print(json.dumps(record), flush=True)
        if step == 1:
            checkpoint = save_checkpoint(
                run_dir,
                checkpoint_payload(
                    model,
                    optimizer,
                    ema,
                    step,
                    config,
                    taxonomy,
                    identities,
                    provenance,
                    run_id,
                    logging_ids,
                    None,
                ),
            )
    expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    expected_ema = {k: v.detach().cpu().clone() for k, v in ema.items()}
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    changed = {
        k: not torch.equal(initial[k], v.detach().cpu())
        for k, v in model.named_parameters()
    }
    assert all(changed.values()), [k for k, v in changed.items() if not v]
    del iterator, loader, ema, optimizer, model
    torch.cuda.empty_cache()
    loaded, _ = load_resume(checkpoint)
    model = build_model(config, taxonomy, device)
    optimizer = optimizer_for(model, config, device)
    ema = restore_training(loaded, model, optimizer)
    # A third execution replays update two; the production-shape data recipe is unchanged.
    train_update(model, optimizer, ema, dataset[1], config, device)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value.cpu(), expected[name], atol=0, rtol=0)
    for name, value in ema.items():
        torch.testing.assert_close(value.cpu(), expected_ema[name], atol=0, rtol=0)
    for key, state in optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value, expected_optimizer["state"][key][name], atol=0, rtol=0
            )
    report = {
        "passed": True,
        "completed_updates": 2,
        "total_optimizer_executions": 3,
        "batch_size": 8,
        "context_length": 512,
        "precision": "cuda-bfloat16-autocast",
        "resume_max_abs": 0.0,
        "measurements": measurements,
        "seconds": time.monotonic() - start,
        "provenance": provenance,
        "active_parameter_tensors_updated": len(changed),
    }
    logger.finish()
    del model, optimizer, ema, loaded
    torch.cuda.empty_cache()
    result = validate(
        checkpoint,
        device=device,
        output=run_dir / "validation-sample.json",
        sample_limit=1,
    )
    assert result["complete"] is False
    report["validation_cases"] = sum(
        g["count"] for groups in result["groups"].values() for g in groups.values()
    )
    write_json(run_dir / "smoke-report.json", report)
    write_json(ROOT / "reference_results/gpu-smoke.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
