"""Atomic artifact IO and content identities."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import torch
from movebench.geometry import LOCAL_GEOMETRY

from steppy.config import ROOT

CHECKPOINT_FORMAT = "steppy.gaussian-fourier.resume.v1"
WEIGHTS_FORMAT = "steppy.gaussian-fourier.weights.v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity_hash(identities):
    return hashlib.sha256(
        json.dumps(list(identities), separators=(",", ":")).encode()
    ).hexdigest()


@contextmanager
def atomic_file(path, mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode, dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, payload):
    with atomic_file(path, "w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")


def save_torch(path, payload):
    with atomic_file(path) as handle:
        torch.save(payload, handle)


def replace_link(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}")
    try:
        os.link(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def reference_manifest():
    return json.loads(
        (ROOT / "reference_results/raw-gaussian-fourier-reference.json").read_text()
    )


def artifact_identities(config):
    data = config["data"]
    identities = {
        key: sha256(
            Path(data[key]) / "manifest.json" if key.endswith("dataset") else data[key]
        )
        for key in (
            "train_dataset",
            "evaluation_dataset",
            "validation_manifest",
            "taxonomy_csv",
        )
    }
    reference = reference_manifest()
    for key, value in identities.items():
        if value != reference["sha256"][key]:
            raise ValueError(f"reference artifact mismatch: {key}")
    if LOCAL_GEOMETRY != reference["geometry"]:
        raise ValueError("MoveBench geometry identity mismatch")
    return {
        **identities,
        "geometry": LOCAL_GEOMETRY,
        "training_target_time_tolerance_factor": data["target_time_tolerance_factor"],
        "cohort_target_time_tolerance_factor": 2.0,
        "initialization": "pytorch-defaults-cleaned-modules",
        "seed": config["training"]["seed"],
    }
