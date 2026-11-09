"""Read-only verification of frozen sources and every compiled array."""

import json
from pathlib import Path

from reference.preparation.compile_dataset import _validate_study
from steppy.artifacts import artifact_identities, reference_manifest, sha256, write_json
from steppy.config import ROOT, load_config, resolve_path


def main():
    config = load_config("configs/models/raw-gaussian-fourier.yaml")
    identities = artifact_identities(config)
    source = resolve_path(reference_manifest()["source"])
    hashes = json.loads((source.parent / "source-hashes.json").read_text())
    for name, expected in hashes.items():
        if sha256(source / name) != expected:
            raise ValueError(f"frozen source changed: {name}")
    datasets = {}
    for key in ("train_dataset", "evaluation_dataset"):
        root = Path(config["data"][key])
        manifest = json.loads((root / "manifest.json").read_text())
        arrays = rows = 0
        for name in manifest["study_order"]:
            entry = manifest["studies"][name]
            path = root / entry["manifest"]
            if sha256(path) != entry["manifest_sha256"]:
                raise ValueError(f"study manifest changed: {name}")
            study = json.loads(path.read_text())
            _validate_study(root, study)
            rows += study["row_count"]
            arrays += len(study["arrays"]) + len(study["evaluation_indexes"])
        datasets[key] = {
            "studies": len(manifest["study_order"]),
            "rows": rows,
            "verified_arrays": arrays,
        }
        print(key, datasets[key], flush=True)
    report = {
        "frozen_source_files": len(hashes),
        "source_hash_record_sha256": sha256(source.parent / "source-hashes.json"),
        "identities": identities,
        "datasets": datasets,
    }
    write_json(ROOT / "reference_results/artifact-verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
