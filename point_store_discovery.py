from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re

import pandas as pd


TRAIN_SPLIT = "train"
VAL_SPLIT = "test_temporal"


def format_step_time_s(step_time_s: int) -> str:
    step_time_s = int(step_time_s)
    if step_time_s % 86400 == 0:
        return f"{step_time_s // 86400}d"
    if step_time_s % 3600 == 0:
        return f"{step_time_s // 3600}h"
    if step_time_s % 60 == 0:
        return f"{step_time_s // 60}m"
    return f"{step_time_s}s"


def _load_manifest_json(manifest_path: Path) -> dict:
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _step_time_s_from_rasters_hash(rasters_hash: str) -> int:
    prefix = str(rasters_hash).split("-", 1)[0]
    match = re.fullmatch(r"st(\d+)([smhdw])", prefix)
    if match is None:
        raise ValueError(f"Could not parse step_time_s from rasters_hash={rasters_hash!r}")
    value = int(match.group(1))
    unit = match.group(2)
    unit_seconds = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    return value * unit_seconds[unit]


def discover_point_store_manifests(
    studies_root: Path,
    selected_studies=None,
    selected_timescales_s=None,
    selected_splits=(TRAIN_SPLIT, VAL_SPLIT),
):
    if isinstance(selected_studies, str):
        selected_studies = [selected_studies]
    if selected_studies is not None:
        selected_studies = {str(study_id) for study_id in selected_studies}
    if selected_timescales_s is not None:
        selected_timescales_s = {int(step_time_s) for step_time_s in selected_timescales_s}
    selected_splits = {str(split) for split in selected_splits}

    by_timescale = defaultdict(list)
    for study_dir in sorted(Path(studies_root).iterdir()):
        if not study_dir.is_dir():
            continue
        if selected_studies is not None and study_dir.name not in selected_studies:
            continue
        point_root = study_dir / "features" / "points"
        if not point_root.exists():
            continue
        for manifest_path in sorted(point_root.glob("*/*/*/manifest.json")):
            split = manifest_path.parents[2].name
            if split not in selected_splits:
                continue
            step_time_s = _step_time_s_from_rasters_hash(manifest_path.parents[1].name)
            if selected_timescales_s is not None and step_time_s not in selected_timescales_s:
                continue
            by_timescale[step_time_s].append(manifest_path)

    return {step_time_s: by_timescale[step_time_s] for step_time_s in sorted(by_timescale)}


def describe_manifest_paths_by_timescale(manifest_paths_by_timescale, *, train_split=TRAIN_SPLIT, val_split=VAL_SPLIT):
    rows = []
    for step_time_s, manifest_paths in manifest_paths_by_timescale.items():
        all_band_ids = []
        seen = set()
        categorical_band_ids = set()
        train_stores = 0
        val_stores = 0
        train_studies = set()
        val_studies = set()
        points_per_step = set()

        for manifest_path in manifest_paths:
            manifest = _load_manifest_json(Path(manifest_path))
            split = str(manifest["split"])
            study_id = str(manifest["study_id"])
            points_per_step.add(int(manifest["extraction"]["points_per_step"]))
            if split == train_split:
                train_stores += 1
                train_studies.add(study_id)
            elif split == val_split:
                val_stores += 1
                val_studies.add(study_id)

            for layer in manifest["layers"].values():
                for band_id in layer["band_ids"]:
                    band_id = str(band_id)
                    if band_id not in seen:
                        seen.add(band_id)
                        all_band_ids.append(band_id)
            categorical_band_ids |= {
                str(band_id)
                for band_id, meta in manifest["bands"].items()
                if bool(meta["categorical"])
            }

        rows.append(
            {
                "step_time_s": int(step_time_s),
                "timescale": format_step_time_s(step_time_s),
                "train_stores": train_stores,
                "val_stores": val_stores,
                "train_studies": len(train_studies),
                "val_studies": len(val_studies),
                "points_per_step": sorted(points_per_step),
                "band_count": len(all_band_ids),
                "continuous_bands": sum(band_id not in categorical_band_ids for band_id in all_band_ids),
                "categorical_bands": sum(band_id in categorical_band_ids for band_id in all_band_ids),
            }
        )

    return pd.DataFrame(rows).sort_values("step_time_s").reset_index(drop=True)
