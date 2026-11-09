"""Explicit offline conversion of the one verified historical trained EMA."""

import argparse
import json
from pathlib import Path

import torch

from full_evaluate import prepare
from steppy.artifacts import (
    WEIGHTS_FORMAT,
    artifact_identities,
    reference_manifest,
    save_torch,
    sha256,
    write_json,
)
from steppy.config import ROOT, load_config
from steppy.model import GaussianFourierModel
from steppy.taxonomy import TaxonomyVocabulary, load_taxonomy_vocabulary


def map_state(old_state, model):
    mapped, mapping = {}, {}
    for name, target in model.state_dict().items():
        if name.startswith("observations."):
            old_name = name.replace("observations.", "backbone.sequence_builder.", 1)
        elif name.startswith("transformer."):
            old_name = "backbone." + name
        else:
            old_name = name
        value = old_state[old_name]
        operation = "copy"
        if name == "observations.observation_proj.weight":
            if value.shape != (target.shape[0], 7):
                raise ValueError("expected historical seven-input projection")
            value, operation = value[:, 3:7], "columns 3:7"
        if name == "observations.type_embed.weight":
            if value.shape != (8, target.shape[1]):
                raise ValueError("expected historical eight-row type table")
            value, operation = value[[0, 1, 7]], "rows [0, 1, 7]"
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"tensor schema mismatch: {old_name} -> {name}")
        mapped[name] = value.clone().contiguous()
        mapping[name] = {
            "source": old_name,
            "operation": operation,
            "shape": list(target.shape),
        }
    if set(old_state) != {value["source"] for value in mapping.values()}:
        raise ValueError("unmapped or unexpected historical tensors")
    model.load_state_dict(mapped, strict=True)
    return mapped, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", default="configs/models/raw-gaussian-fourier.yaml")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/reference-ema.pt"
    )
    parser.add_argument(
        "--evaluation-dir", type=Path, default=ROOT / "artifacts/reference-evaluation"
    )
    args = parser.parse_args()
    config, reference = load_config(args.config), reference_manifest()
    digest = sha256(args.checkpoint)
    if digest != reference["sha256"]["checkpoint"]:
        raise ValueError("not the identified reference checkpoint")
    old = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (
        old["checkpoint_version"] != 12
        or old["step"] != reference["selected_step"]
        or old["geometry"] != reference["geometry"]
    ):
        raise ValueError("historical checkpoint identity mismatch")
    taxonomy = TaxonomyVocabulary.from_dict(old["taxonomy"])
    if (
        taxonomy.to_dict()
        != load_taxonomy_vocabulary(config["data"]["taxonomy_csv"]).to_dict()
    ):
        raise ValueError("taxonomy mapping changed")
    model = GaussianFourierModel(taxonomy.num_nodes, **config["model"])
    if sum(p.numel() for p in model.parameters()) != reference["parameter_count"]:
        raise ValueError("canonical parameter count changed")
    state, mapping = map_state(old["ema_model"], model)
    artifact = {
        "format": WEIGHTS_FORMAT,
        "model": state,
        "config": config,
        "taxonomy": taxonomy.to_dict(),
        "identities": artifact_identities(config),
        "step": old["step"],
        "model_weights": "ema",
        "source_checkpoint_sha256": digest,
        "selection": {
            "step": old["step"],
            "mean_normalized_study_macro_energy": reference["fixed_validation_score"],
            "status": "historical-selection",
        },
        "provenance": {
            "kind": "reference-import",
            "checkpoint": str(args.checkpoint.resolve()),
            "source": reference["source"],
            "tensor_mapping": mapping,
        },
    }
    if args.output.exists():
        existing = torch.load(args.output, map_location="cpu", weights_only=False)
        if (
            existing["format"] != WEIGHTS_FORMAT
            or existing["config"] != config
            or existing["source_checkpoint_sha256"] != digest
            or existing["taxonomy"] != taxonomy.to_dict()
            or existing["step"] != old["step"]
            or existing["model_weights"] != "ema"
            or existing["model"].keys() != state.keys()
            or any(
                not torch.equal(existing["model"][key], value)
                for key, value in state.items()
            )
        ):
            raise ValueError(
                "existing immutable weights artifact differs from this import"
            )
    else:
        save_torch(args.output, artifact)
    report = {
        "weights": str(args.output.resolve()),
        "weights_sha256": sha256(args.output),
        "source_checkpoint_sha256": digest,
        "step": old["step"],
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "tensor_mapping": mapping,
    }
    write_json(ROOT / "reference_results/tensor-mapping.json", report)
    manifest_path = prepare(weights=args.output, output_dir=args.evaluation_dir)
    print(
        json.dumps(
            {
                **{
                    key: value
                    for key, value in report.items()
                    if key != "tensor_mapping"
                },
                "evaluation_manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
