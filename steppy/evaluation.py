"""Shared terminal-query scoring and fixed study-macro aggregation."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from movebench.geometry import LOCAL_GEOMETRY

from steppy.artifacts import CHECKPOINT_FORMAT, WEIGHTS_FORMAT, identity_hash, sha256
from steppy.config import validate_config
from steppy.data import collate
from steppy.metrics import grid_energy_scores
from steppy.model import GaussianFourierModel
from steppy.taxonomy import TaxonomyVocabulary, load_taxonomy_vocabulary
from steppy.training import model_batch


def load_evaluation_model(path, device, *, data_paths=None):
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("format") not in (CHECKPOINT_FORMAT, WEIGHTS_FORMAT):
        raise ValueError("expected current checkpoint or evaluation weights artifact")
    if data_paths:
        artifact["config"]["data"].update(data_paths)
    config = validate_config(artifact["config"])
    taxonomy = TaxonomyVocabulary.from_dict(artifact["taxonomy"])
    if (
        taxonomy.to_dict()
        != load_taxonomy_vocabulary(config["data"]["taxonomy_csv"]).to_dict()
    ):
        raise ValueError("evaluation taxonomy mapping changed")
    identities = artifact["identities"]
    if identities["geometry"] != LOCAL_GEOMETRY:
        raise ValueError("evaluation geometry mismatch")
    for key in ("evaluation_dataset", "validation_manifest", "taxonomy_csv"):
        path_to_hash = Path(config["data"][key])
        if key.endswith("dataset"):
            path_to_hash /= "manifest.json"
        if sha256(path_to_hash) != identities[key]:
            raise ValueError(f"evaluation artifact changed: {key}")
    state = (
        artifact["ema"]
        if artifact["format"] == CHECKPOINT_FORMAT
        else artifact["model"]
    )
    if artifact["format"] == WEIGHTS_FORMAT and artifact["model_weights"] != "ema":
        raise ValueError("evaluation requires EMA weights")
    model = GaussianFourierModel(taxonomy.num_nodes, **config["model"]).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    metadata = {
        key: value
        for key, value in artifact.items()
        if key
        not in ("model", "ema", "optimizer", "torch_rng_state", "cuda_rng_states")
    }
    metadata["config"] = config
    return model, taxonomy, metadata


def load_validation_manifest(path):
    payload = Path(path).read_bytes()
    manifest = json.loads(payload)
    if (
        manifest.get("version") != 5
        or manifest.get("geometry") != LOCAL_GEOMETRY
        or manifest["num_samples_per_split"] != 5000
    ):
        raise ValueError("expected frozen v5 validation cohort")
    if set(manifest["timescales"]) != {"1h", "12h", "1d", "7d"} or manifest[
        "splits"
    ] != ["test_temporal", "test_individual"]:
        raise ValueError("validation groups changed")
    for horizon, splits in manifest["timescales"].items():
        if set(splits) != set(manifest["splits"]):
            raise ValueError("validation splits changed")
        for split, section in splits.items():
            identities = [
                (sample["study_id"], sample["point_id_start"])
                for sample in section["samples"]
            ]
            counts = Counter(name for name, _ in identities)
            studies = section["studies"]
            valid = (
                len(identities) == len(set(identities)) == 5000
                and identity_hash(identities) == section["selection_sha256"]
                and set(counts) == set(studies)
                and len(studies) == section["eligible_study_count"]
                and sum(study["eligible_count"] for study in studies.values())
                == section["eligible_count"]
                and all(
                    study["sample_count"] == counts[name]
                    and math.isfinite(study["baseline_nomove_mean_energy_m"])
                    and study["baseline_nomove_mean_energy_m"] > 0
                    for name, study in studies.items()
                )
            )
            if not valid:
                raise ValueError(f"invalid fixed cohort: {horizon} {split}")
    return manifest


def score_dataset(model, dataset, config, device, *, batch_size=None, num_workers=None):
    t = config["training"]
    workers = t["num_workers"] if num_workers is None else num_workers
    loader = DataLoader(
        dataset,
        batch_size=batch_size or t["validation_batch_size"],
        shuffle=False,
        num_workers=workers,
        pin_memory=t["pin_memory"],
        collate_fn=collate,
        generator=torch.Generator().manual_seed(0),
        **({"prefetch_factor": t["prefetch_factor"]} if workers else {}),
    )
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(model_batch(batch, device))[:, 0]
            log_probs = logits.double().log_softmax(-1)
            probabilities = torch.softmax(logits.double(), dim=-1)
            targets = batch["target_cells"][:, 0].to(device)
            nll = -log_probs.gather(1, targets[:, None]).squeeze(-1)
            # Reference scoring exponentiates the stored float32 log scale on CPU.
            pixels = batch["log_meters_per_pixel"].exp().squeeze(-1).to(device)
            energy = grid_energy_scores(
                probabilities.reshape(-1, 101, 101),
                batch["target_xy_m"].to(device),
                pixels,
            )
            if not torch.isfinite(energy).all() or not torch.isfinite(nll).all():
                raise FloatingPointError("nonfinite evaluation score")
            for study, point, loss, score in zip(
                batch["study_id"],
                batch["point_id_start"],
                nll.tolist(),
                energy.tolist(),
            ):
                yield {
                    "study_id": study,
                    "point_id_start": int(point),
                    "nll": loss,
                    "energy_score_m": score,
                }


def study_macro(rows, normalizers):
    totals = defaultdict(lambda: [0, 0.0, 0.0])
    seen = set()
    for row in rows:
        identity = row["study_id"], row["point_id_start"]
        if identity in seen:
            raise ValueError(f"duplicate scored case: {identity}")
        seen.add(identity)
        if not math.isfinite(row["energy_score_m"]) or not math.isfinite(row["nll"]):
            raise ValueError("nonfinite score")
        total = totals[row["study_id"]]
        total[0] += 1
        total[1] += row["energy_score_m"]
        total[2] += row["nll"]
    studies = {}
    for name, (count, energy, nll) in totals.items():
        denominator = normalizers[name]["baseline_nomove_mean_energy_m"]
        if denominator is None or not math.isfinite(denominator) or denominator <= 0:
            raise ValueError(f"invalid no-move denominator: {name}")
        studies[name] = {
            "count": count,
            "mean_energy_m": energy / count,
            "mean_nll": nll / count,
            "normalized_energy": energy / count / denominator,
        }
    score = (
        sum(studies[name]["normalized_energy"] for name in sorted(studies))
        / len(studies)
        if studies
        else None
    )
    return {
        "count": len(seen),
        "studies": studies,
        "normalized_study_macro_energy": score,
    }
