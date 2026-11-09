"""Focused imported-EMA and real-data comparison; no full benchmark replay."""

import argparse
import json
from pathlib import Path

import torch

from steppy.artifacts import ROOT, WEIGHTS_FORMAT, sha256, write_json
from steppy.compiled_data import CompiledDataset
from steppy.data import EvaluationCases, TrainingBatches, collate
from steppy.metrics import grid_energy_scores
from steppy.evaluation import score_dataset, study_macro, load_validation_manifest
from steppy.model import GaussianFourierModel
from steppy.taxonomy import TaxonomyVocabulary
from steppy.training import model_batch


def compare(a, b, atol, rtol):
    a, b = a.cpu(), b.cpu()
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol, check_dtype=True)
    delta = (a.double() - b.double()).abs()
    return {
        "max_abs": float(delta.max()),
        "max_relative": float((delta / b.double().abs().clamp_min(1e-12)).max()),
        "nonfinite": int((~torch.isfinite(a)).sum()),
    }


def compare_batch(new, old):
    fields = {
        "calendar_features": "observation_features",
        "observation_positions_m": "observation_positions_m",
        "observation_times_hours": "observation_times_hours",
        "query_indices": "observation_query_indices",
        "query_mask": "real_mask",
        "target_cells": "target_loc_rowmajor",
        "taxon_node_ids": "taxon_node_ids",
        "log_meters_per_pixel": "scale_features",
        "log_horizon_hours": "horizon_features",
        "target_xy_m": "target_xy_m",
    }
    for key, legacy in fields.items():
        expected = old[legacy][..., 3:7] if key == "calendar_features" else old[legacy]
        torch.testing.assert_close(new[key], expected, atol=0, rtol=0, msg=key)
    assert new["study_id"] == old["study_id"]
    assert list(new["point_id_start"]) == old["point_id_start"].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "artifacts/reference-ema.pt"
    )
    parser.add_argument(
        "--fixture", type=Path, default=ROOT / "artifacts/reference-fixture-cpu.pt"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reference_results/cpu-equivalence.json"
    )
    args = parser.parse_args()
    weights = torch.load(args.weights, map_location="cpu", weights_only=False)
    fixture = torch.load(args.fixture, map_location="cpu", weights_only=False)
    assert weights["format"] == WEIGHTS_FORMAT
    assert weights["source_checkpoint_sha256"] == fixture["reference_checkpoint_sha256"]
    assert fixture["device"] == args.device
    device = torch.device(args.device)
    config = weights["config"]
    taxonomy = TaxonomyVocabulary.from_dict(weights["taxonomy"])
    model = GaussianFourierModel(taxonomy.num_nodes, **config["model"]).to(device)
    model.load_state_dict(weights["model"], strict=True)
    model.eval()
    compiled = CompiledDataset(config["data"]["evaluation_dataset"], taxonomy)
    results = []
    validation = load_validation_manifest(config["data"]["validation_manifest"])
    for entry in fixture["evaluations"]:
        dataset = EvaluationCases(
            compiled,
            entry["horizon"],
            entry["split"],
            config["data"]["context_length"],
            samples=entry["samples"],
        )
        batch = collate([dataset[i] for i in range(len(dataset))])
        compare_batch(batch, entry["batch"])
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = model(model_batch(batch, device))[:, 0]
        probabilities = logits.double().softmax(-1)
        energy = grid_energy_scores(
            probabilities.reshape(-1, 101, 101),
            batch["target_xy_m"].to(device),
            batch["log_meters_per_pixel"].exp().squeeze(-1).to(device),
        )
        nll = (
            -logits.double()
            .log_softmax(-1)
            .gather(1, batch["target_cells"].to(device))
            .squeeze(-1)
        )
        tolerance = (1e-5, 1e-5) if args.device == "cpu" else (0.0, 0.0)
        result = {
            "horizon": entry["horizon"],
            "split": entry["split"],
            "count": len(dataset),
            "lengths": batch["observation_lengths"].tolist(),
            "logits": compare(logits, entry["logits"], *tolerance),
            "probabilities": compare(
                probabilities,
                entry["logits"].to(device).double().softmax(-1),
                *tolerance
            ),
            "nll": compare(nll, entry["nll"], *tolerance),
            "energy": compare(energy, entry["energy"], 1e-8, 1e-8),
        }
        scored = list(
            score_dataset(
                model, dataset, config, device, batch_size=len(dataset), num_workers=0
            )
        )
        reference_rows = [
            {
                "study_id": sample["study_id"],
                "point_id_start": sample["point_id_start"],
                "nll": float(entry["nll"][i]),
                "energy_score_m": float(entry["energy"][i]),
            }
            for i, sample in enumerate(entry["samples"])
        ]
        result["shared_evaluator_energy"] = compare(
            torch.tensor([r["energy_score_m"] for r in scored], dtype=torch.float64),
            entry["energy"],
            1e-8,
            1e-8,
        )
        denominators = validation["timescales"][entry["horizon"]][entry["split"]][
            "studies"
        ]
        actual_macro, expected_macro = study_macro(scored, denominators), study_macro(
            reference_rows, denominators
        )
        assert actual_macro == expected_macro
        result["normalized_study_macro_energy"] = actual_macro[
            "normalized_study_macro_energy"
        ]
        results.append(result)
        print(json.dumps(result), flush=True)
    if fixture["training"]:
        training = TrainingBatches(
            CompiledDataset(config["data"]["train_dataset"], taxonomy),
            config["data"],
            config["training"],
        )
        for index, expected in fixture["training"].items():
            actual = training[index]
            compare_batch(actual, expected)
            assert actual["horizon_hours"] == expected["horizon_hours"]
            print("exact training batch", index, flush=True)
    write_json(
        args.report,
        {
            "weights_sha256": sha256(args.weights),
            "fixture_sha256": sha256(args.fixture),
            "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "tolerances": {
                "logits_atol": tolerance[0],
                "logits_rtol": tolerance[1],
                "energy_atol": 1e-8,
                "energy_rtol": 1e-8,
            },
            "evaluations": results,
            "exact_training_sample_indices": list(fixture["training"]),
        },
    )


if __name__ == "__main__":
    main()
