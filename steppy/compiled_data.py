from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from movebench.study import NAMED_STUDY_SETS


COMPILED_DATASET_VERSION = 1
COMPILED_STUDY_VERSION = 1
ARRAY_NAMES = (
    "point_ids",
    "timestamps_ns",
    "latitudes",
    "longitudes",
    "time_features",
    "taxon_codes",
    "individual_starts",
    "burst_starts",
    "burst_ends",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _selection_tokens(selection) -> tuple[str, ...]:
    if selection is None:
        return ()
    values = (selection,) if isinstance(selection, str) else selection
    return tuple(
        token
        for value in values
        for token in str(value).replace(",", " ").split()
    )


def _load_array(root: Path, descriptor: dict) -> np.ndarray:
    path = root / descriptor["path"]
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.dtype(descriptor["dtype"]):
        raise ValueError(f"array dtype mismatch: {path}")
    if list(array.shape) != descriptor["shape"]:
        raise ValueError(f"array shape mismatch: {path}")
    if path.stat().st_size != descriptor["size"]:
        raise ValueError(f"array size mismatch: {path}")
    return np.asarray(array)


@dataclass(frozen=True)
class CompiledDatasetManifest:
    root: Path
    version: int
    dataset_id: str
    source_snapshot: str
    kind: str
    study_order: tuple[str, ...]
    studies: dict
    compiler_config: dict
    manifest_sha256: str

    @classmethod
    def load(cls, root: str | Path) -> "CompiledDatasetManifest":
        root = Path(root)
        data = (root / "manifest.json").read_bytes()
        payload = json.loads(data)
        if payload["version"] != COMPILED_DATASET_VERSION:
            raise ValueError(
                f"unsupported compiled dataset version: {payload['version']}"
            )
        study_order = tuple(payload["study_order"])
        studies = payload["studies"]
        if len(study_order) != len(set(study_order)):
            raise ValueError("compiled dataset manifest is inconsistent")
        if set(study_order) != set(studies):
            raise ValueError("compiled dataset manifest is inconsistent")
        return cls(
            root=root,
            version=payload["version"],
            dataset_id=payload["dataset_id"],
            source_snapshot=payload["source_snapshot"],
            kind=payload["kind"],
            study_order=study_order,
            studies=studies,
            compiler_config=payload["compiler_config"],
            manifest_sha256=_sha256(data),
        )

    def select_studies(self, selection) -> tuple[str, ...]:
        tokens = _selection_tokens(selection)
        if not tokens or "all" in {token.lower() for token in tokens}:
            return self.study_order
        available = set(self.study_order)
        selected = set()
        for token in tokens:
            named = NAMED_STUDY_SETS.get(token.lower())
            if named is not None:
                selected.update(available.intersection(named))
            elif token in available:
                selected.add(token)
            else:
                raise ValueError(f"study not in compiled dataset: {token}")
        return tuple(
            study_id for study_id in self.study_order if study_id in selected
        )

    def study_manifest_path(self, study_id: str) -> Path:
        return self.root / self.studies[study_id]["manifest"]


class CompiledStudy:
    @classmethod
    def load(
        cls,
        root: str | Path,
        manifest_path: str | Path,
        taxonomy,
        *,
        meta_idx: int = 0,
        expected_sha256: str | None = None,
    ) -> "CompiledStudy":
        if taxonomy is None:
            raise ValueError("taxonomy is required to open compiled studies")
        root = Path(root)
        manifest_path = Path(manifest_path)
        data = manifest_path.read_bytes()
        if expected_sha256 is not None and _sha256(data) != expected_sha256:
            raise ValueError(f"study manifest checksum mismatch: {manifest_path}")
        payload = json.loads(data)
        if payload["version"] != COMPILED_STUDY_VERSION:
            raise ValueError(
                f"unsupported compiled study version: {payload['version']}"
            )

        study = cls()
        study.meta_idx = int(meta_idx)
        study.study_id = payload["study_id"]
        study.row_count = int(payload["row_count"])
        study.source_identity = payload["source_identity"]
        for name in ARRAY_NAMES:
            setattr(study, name, _load_array(root, payload["arrays"][name]))
        if any(
            len(getattr(study, name)) != study.row_count for name in ARRAY_NAMES
        ):
            raise ValueError(f"row count mismatch: {manifest_path}")

        study.support_horizons = np.asarray(
            payload["support_horizons"], dtype=np.float64
        )
        study.support_meters = np.asarray(
            payload["support_meters"], dtype=np.float64
        )
        study.taxon_dictionary = tuple(payload["taxon_dictionary"])
        study.individual_boundary_starts = np.asarray(
            payload["individual_boundary_starts"], dtype=np.int64
        )
        study.individual_names = tuple(payload["individual_names"])
        study.evaluation_indexes = {
            key: _load_array(root, descriptor)
            for key, descriptor in payload.get("evaluation_indexes", {}).items()
        }
        study.taxonomy_node_table = tuple(
            taxonomy.encode(name)[0].detach().cpu().contiguous()
            for name in study.taxon_dictionary
        )
        return study

    def has_support(self, horizon_hours: float) -> bool:
        return bool(np.any(self.support_horizons == float(horizon_hours)))

    def support(self, horizon_hours: float) -> float:
        horizon_hours = float(horizon_hours)
        exact = np.flatnonzero(self.support_horizons == horizon_hours)
        if len(exact):
            return float(self.support_meters[exact[0]])
        return float(
            math.exp(
                np.interp(
                    math.log(horizon_hours),
                    np.log(self.support_horizons),
                    np.log(self.support_meters),
                )
            )
        )

    def individual_id(self, row_idx: int) -> str:
        index = np.searchsorted(
            self.individual_boundary_starts, int(row_idx), side="right"
        ) - 1
        return self.individual_names[int(index)]

    def taxon_name(self, row_idx: int) -> str:
        return self.taxon_dictionary[int(self.taxon_codes[row_idx])]

    def taxonomy_nodes(self, row_idx: int) -> torch.Tensor:
        return self.taxonomy_node_table[int(self.taxon_codes[row_idx])]

    def time_features_for(self, row_indices) -> torch.Tensor:
        return torch.from_numpy(self.time_features[row_indices])

    def evaluation_rows(self, split: str, timescale: str):
        return self.evaluation_indexes.get(f"{split}:{timescale}")


class CompiledDataset:
    def __init__(self, root: str | Path, taxonomy):
        self.manifest = CompiledDatasetManifest.load(root)
        self.taxonomy = taxonomy
        self._studies = {}

    def study(self, study_id: str, *, meta_idx: int = 0) -> CompiledStudy:
        key = study_id, int(meta_idx)
        if key not in self._studies:
            entry = self.manifest.studies[study_id]
            self._studies[key] = CompiledStudy.load(
                self.manifest.root,
                self.manifest.study_manifest_path(study_id),
                self.taxonomy,
                meta_idx=meta_idx,
                expected_sha256=entry["manifest_sha256"],
            )
        return self._studies[key]
