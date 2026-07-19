from bisect import bisect_left
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer
from pyproj.enums import TransformDirection
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, rowcol
from torch.utils.data import Dataset

from step_lvm.defaults import MOVEBENCH_DATA_ROOT, OUTPUT_HW
from step_lvm.taxonomy import TAXONOMY_RANKS, TaxonomyVocabulary
from step_lvm.training import atomic_torch_save

os.environ.setdefault("MOVEBENCH_DATA_ROOT", MOVEBENCH_DATA_ROOT)
os.environ.setdefault("CPL_LOG", os.devnull)

from movebench import Study, paths
from movebench.bench import config as bench_config
from movebench.datasets.chips import ChipDataset as MoveBenchChipDataset
from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.rasters import reproject_to_meters
from movebench.study import resolve_study_selection
from movebench.trajectories import INDIVIDUAL_COL, POINT_ID_COL


TAXON_COL = "individual-taxon-canonical-name"
EARTH_RADIUS_M = 6_371_000.0

DATASET_CACHE_VERSION = 7


class ChipDataset(MoveBenchChipDataset):
    """Load Step-LVM chips on a start-centered physical-distance grid."""

    def __getitem__(self, idx):
        step = self.step_starts_df.iloc[int(idx)]
        height, width = self.output_hw
        pixel_size_m = self.pixel_size_m
        edge_m = self.step_buffer_m + 0.5 * pixel_size_m
        target_crs = (
            f"+proj=aeqd +lat_0={float(step['start_lat']):.17g} "
            f"+lon_0={float(step['start_lon']):.17g} +R={EARTH_RADIUS_M:.17g} "
            "+units=m +no_defs +type=crs"
        )
        to_target = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
        left, bottom, right, top = to_target.transform_bounds(
            -edge_m,
            -edge_m,
            edge_m,
            edge_m,
            densify_pts=max(height, width),
            direction=TransformDirection.INVERSE,
        )
        source_bounds = (
            [(left, bottom, right, top)]
            if left <= right
            else [
                (left, bottom, 180.0, top),
                (-180.0, bottom, right, top),
            ]
        )
        dst_transform = from_bounds(
            -edge_m, -edge_m, edge_m, edge_m, width, height
        )

        values = None
        for bounds in source_bounds:
            raster = self.io.load_layer(
                self.plan.layers_in_order[0],
                bounds_latlon=bounds,
                timestamp=step["timestamp"],
            )
            (aligned,), final_transform, final_crs = reproject_to_meters(
                [raster],
                dst_crs=target_crs,
                resampling=Resampling.bilinear,
                dst_height=height,
                dst_width=width,
                dst_transform=dst_transform,
            )
            values = (
                aligned
                if values is None
                else np.where(np.isfinite(values), values, aligned)
            )

        env = torch.from_numpy(values.astype(np.float32, copy=False))
        valid = torch.isfinite(env)
        env = torch.where(valid, env, torch.zeros_like(env))
        x_m, y_m = to_target.transform(
            float(step["end_lon"]), float(step["end_lat"])
        )
        row, col = rowcol(final_transform, x_m, y_m)
        target = torch.zeros((height, width), dtype=torch.float32)
        target[int(row), int(col)] = 1.0
        return env, valid, target, final_transform, str(final_crs)


@dataclass(frozen=True)
class StepRecord:
    chip_idx: int
    row_idx: int
    split_key: str
    point_id_start: int
    point_id_end: int
    timestamp_ns: int
    timestamp_end_ns: int
    burst_id: int


def time_features(timestamps):
    ts = pd.to_datetime(timestamps, utc=True, errors="raise")
    doy = ts.dt.dayofyear.to_numpy(dtype=np.float64)
    hour_frac = (
        ts.dt.hour.to_numpy(dtype=np.float64)
        + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
        + ts.dt.second.to_numpy(dtype=np.float64) / 3600.0
    )
    return torch.from_numpy(
        np.stack(
            [
                np.sin(2.0 * math.pi * hour_frac / 24.0),
                np.cos(2.0 * math.pi * hour_frac / 24.0),
                np.sin(2.0 * math.pi * doy / 365.25),
                np.cos(2.0 * math.pi * doy / 365.25),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
    )


def predecessors_for_records(records, *, step_time_ns):
    """Return each record's exact or latest completed predecessor."""
    ordered = sorted(records, key=lambda r: (r.timestamp_ns, r.point_id_start))
    records_by_endpoint = {}
    records_by_end_time = {}
    for record in ordered:
        records_by_endpoint.setdefault(
            (record.burst_id, record.point_id_end, record.timestamp_end_ns), []
        ).append(record)
        records_by_end_time.setdefault(record.timestamp_end_ns, []).append(record)
    end_times = sorted(records_by_end_time)

    predecessor = {record: None for record in ordered}
    for record in ordered:
        candidates = records_by_endpoint.get(
            (record.burst_id, record.point_id_start, record.timestamp_ns), []
        )
        if not candidates:
            insert = bisect_left(end_times, record.timestamp_ns)
            if insert == 0:
                continue
            candidates = records_by_end_time[end_times[insert - 1]]
        predecessor[record] = min(
            candidates,
            key=lambda candidate: (
                abs(
                    candidate.timestamp_end_ns
                    - candidate.timestamp_ns
                    - step_time_ns
                ),
                -candidate.timestamp_ns,
                candidate.point_id_start,
            ),
        )
    return predecessor


class AllStudyStepSequenceDataset(Dataset):
    def __init__(
        self,
        *,
        studies,
        timescale_key,
        split,
        sequence_len,
        output_hw,
        taxonomy: TaxonomyVocabulary,
        context_splits=None,
    ):
        self.target_split = str(split)
        self.context_splits = list(dict.fromkeys([str(x) for x in (context_splits or [split])]))
        if self.target_split not in self.context_splits:
            self.context_splits.append(self.target_split)
        self.sequence_len = int(sequence_len)
        self.output_hw = tuple(output_hw)
        self.taxonomy = taxonomy
        self.study_ids = []
        self.chips = []
        self.meta = []
        self.windows = []
        self.prev_records = {}
        self.skipped = []
        self.band_ids = None

        for study_id in resolve_study_selection(studies):
            study = Study(study_id)
            timescale = bench_config.resolve_timescale(timescale_key, study_id=study_id)
            step_time_ns = int(timescale["step_time_s"]) * 1_000_000_000
            base_config = load_layers_config(paths.repo_root() / str(timescale["layers_config"]))
            alphaearth_config = replace(base_config, layers=["alphaearth_embeddings"])
            plan = REGISTRY.resolve(alphaearth_config)
            tile_dir = study.study_dir / "rasters" / str(plan.rasters_hash) / "tiles" / "alphaearth_embeddings"
            if not any(tile_dir.glob("index*.json")):
                self.skipped.append((study_id, f"missing alphaearth_embeddings tile index: {tile_dir}"))
                continue
            records_by_group = {}

            for split_key in self.context_splits:
                try:
                    chips = ChipDataset(
                        study_dir=study.study_dir,
                        trajectories_path=study.trajectories_path,
                        split=split_key,
                        selected_splits=self.context_splits,
                        plan=plan,
                        output_hw=self.output_hw,
                        normalize=False,
                        mode="steps",
                    )
                except ValueError as exc:
                    msg = str(exc)
                    if (
                        "No valid step starts" in msg
                        or "No rows found" in msg
                        or "requires a non-empty train split" in msg
                        or "No valid interval step lengths computed" in msg
                    ):
                        continue
                    raise

                band_ids = plan.band_ids_in_order()
                if self.band_ids is None:
                    self.band_ids = band_ids
                elif band_ids != self.band_ids:
                    raise ValueError(f"AlphaEarth band ids differ for study {study_id}")

                steps = chips.step_starts_df.reset_index(drop=True).copy()
                taxon_by_point = chips.df.drop_duplicates(POINT_ID_COL).set_index(POINT_ID_COL)[TAXON_COL]
                steps["taxon_name"] = steps["point_id_start"].map(taxon_by_point).astype(str).str.strip()
                missing_taxa = sorted(set(steps["taxon_name"]) - set(self.taxonomy.by_input))
                if missing_taxa:
                    raise KeyError(f"taxonomy vocabulary missing taxa for {study_id}: {missing_taxa}")

                node_rows, rank_rows, known_rows = [], [], []
                for taxon_name in steps["taxon_name"]:
                    node_ids, rank_ids, known = self.taxonomy.encode(taxon_name)
                    node_rows.append(node_ids)
                    rank_rows.append(rank_ids)
                    known_rows.append(known)

                chip_idx = len(self.chips)
                self.chips.append(chips)
                self.meta.append(
                    {
                        "study_id": study_id,
                        "split_key": split_key,
                        "step_time_ns": step_time_ns,
                        "time_features": time_features(steps["timestamp"]),
                        "taxon_node_ids": torch.stack(node_rows),
                        "taxon_rank_ids": torch.stack(rank_rows),
                        "taxon_known_mask": torch.stack(known_rows),
                        "individual_id": steps[INDIVIDUAL_COL].astype(str).tolist(),
                        "taxon_name": steps["taxon_name"].tolist(),
                    }
                )

                for row_idx, row in steps.iterrows():
                    record = StepRecord(
                        chip_idx=chip_idx,
                        row_idx=int(row_idx),
                        split_key=split_key,
                        point_id_start=int(row["point_id_start"]),
                        point_id_end=int(row["point_id_end"]),
                        timestamp_ns=int(pd.Timestamp(row["timestamp"]).value),
                        timestamp_end_ns=int(pd.Timestamp(row["timestamp_end"]).value),
                        burst_id=int(row["burst_id"]),
                    )
                    key = str(row[INDIVIDUAL_COL])
                    records_by_group.setdefault(key, []).append(record)

            study_windows = []
            for records in records_by_group.values():
                self.prev_records.update(
                    predecessors_for_records(records, step_time_ns=step_time_ns)
                )
                study_windows.extend(
                    record for record in records if record.split_key == self.target_split
                )

            if not study_windows:
                self.skipped.append((study_id, f"no {self.target_split} windows"))
                continue

            self.study_ids.append(study_id)
            self.windows.extend(study_windows)

        if not self.windows:
            raise ValueError(f"No {self.target_split!r} sequence windows found for studies={studies!r}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        record = self.windows[int(idx)]
        window = []
        while record is not None and len(window) < self.sequence_len:
            window.append(record)
            record = self.prev_records[record]
        window.reverse()
        n = len(window)
        rows = [self.chips[record.chip_idx][record.row_idx] for record in window]
        env = torch.stack([row[0] for row in rows])
        env_valid = torch.stack([row[1] for row in rows]).all(dim=1, keepdim=True)
        y = torch.stack([row[2] for row in rows])

        time = torch.zeros((n, 4), dtype=torch.float32)
        movement_features = torch.zeros((n, 4), dtype=torch.float32)
        step_duration_features = torch.zeros((n, 1), dtype=torch.float32)
        taxon_node_ids = torch.zeros((n, len(TAXONOMY_RANKS)), dtype=torch.long)
        taxon_rank_ids = torch.arange(len(TAXONOMY_RANKS), dtype=torch.long).expand(n, -1).clone()
        taxon_known_mask = torch.zeros((n, len(TAXONOMY_RANKS)), dtype=torch.bool)
        individual_id = []
        taxon_name = []

        for t, record in enumerate(window):
            meta = self.meta[record.chip_idx]
            row_idx = int(record.row_idx)
            step_row = self.chips[record.chip_idx].step_starts_df.iloc[row_idx]
            prev_record = window[t - 1] if t else None
            if prev_record is None:
                prev_length_m = 0.0
                gap_feature = 1.0
            elif prev_record.timestamp_end_ns == record.timestamp_ns:
                prev_row = self.chips[prev_record.chip_idx].step_starts_df.iloc[
                    int(prev_record.row_idx)
                ]
                prev_length_m = float(prev_row["step_length_m"])
                gap_feature = 0.0
            else:
                prev_length_m = 0.0
                gap_feature = 1.0 + math.log1p(
                    (record.timestamp_ns - prev_record.timestamp_end_ns)
                    / meta["step_time_ns"]
                )
            movement_features[t] = torch.tensor(
                [
                    math.sin(float(step_row["start_bearing"])),
                    math.cos(float(step_row["start_bearing"])),
                    math.log1p(prev_length_m),
                    gap_feature,
                ],
                dtype=torch.float32,
            )
            step_duration_features[t, 0] = math.log(
                (record.timestamp_end_ns - record.timestamp_ns) / meta["step_time_ns"]
            )
            time[t] = meta["time_features"][row_idx]
            taxon_node_ids[t] = meta["taxon_node_ids"][row_idx]
            taxon_rank_ids[t] = meta["taxon_rank_ids"][row_idx]
            taxon_known_mask[t] = meta["taxon_known_mask"][row_idx]
            individual_id.append(meta["individual_id"][row_idx])
            taxon_name.append(meta["taxon_name"][row_idx])

        real_mask = torch.ones((n,), dtype=torch.bool)
        target_valid_mask = y.reshape(n, -1).sum(dim=1).eq(1.0)
        target_loc_rowmajor = y.reshape(n, -1).argmax(dim=1).long()
        target_loc_rowmajor[~target_valid_mask] = 0

        return {
            "x": env.contiguous(),
            "map_valid": env_valid.contiguous(),
            "target_loc_rowmajor": target_loc_rowmajor,
            "target_valid_mask": target_valid_mask,
            "real_mask": real_mask,
            "time_features": time,
            "movement_features": movement_features,
            "step_duration_features": step_duration_features,
            "scale_features": torch.tensor(
                [math.log(float(self.chips[window[0].chip_idx].pixel_size_m))],
                dtype=torch.float32,
            ),
            "point_id_start": torch.tensor(window[-1].point_id_start, dtype=torch.long),
            "taxon_node_ids": taxon_node_ids,
            "taxon_rank_ids": taxon_rank_ids,
            "taxon_known_mask": taxon_known_mask,
            "study_id": self.meta[window[0].chip_idx]["study_id"],
            "individual_id": individual_id,
            "taxon_name": taxon_name,
            "band_ids": list(self.band_ids),
            "max_sequence_len": self.sequence_len,
        }


def make_dataset(args, taxonomy, split, context_splits):
    return AllStudyStepSequenceDataset(
        studies=args.studies,
        timescale_key=args.timescale,
        split=split,
        context_splits=context_splits,
        sequence_len=args.sequence_len,
        output_hw=OUTPUT_HW,
        taxonomy=taxonomy,
    )


def dataset_cache_key(args, taxonomy, split, context_splits):
    payload = {
        "version": DATASET_CACHE_VERSION,
        "studies": list(resolve_study_selection(args.studies)),
        "timescale": args.timescale,
        "split": split,
        "context_splits": list(context_splits),
        "sequence_len": args.sequence_len,
        "output_hw": list(OUTPUT_HW),
        "taxonomy_sha256": taxonomy.csv_sha256,
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def cached_dataset(cache_dir, cache_key, build_fn):
    if cache_dir is None:
        return build_fn()
    path = Path(cache_dir) / f"{cache_key}.pt"
    if path.exists():
        print(f"loading dataset cache: {path}")
        return torch.load(path, weights_only=False)
    dataset = build_fn()
    atomic_torch_save(path, dataset)
    print(f"saved dataset cache: {path}")
    return dataset


def pad_time_tensor(value, max_len):
    if value.shape[0] == max_len:
        return value
    pad_shape = (max_len - value.shape[0], *value.shape[1:])
    return torch.cat([value, torch.zeros(pad_shape, dtype=value.dtype)], dim=0)


def collate_step_sequences(items):
    time_keys = [
        "x",
        "map_valid",
        "target_loc_rowmajor",
        "target_valid_mask",
        "real_mask",
        "time_features",
        "movement_features",
        "step_duration_features",
        "taxon_node_ids",
        "taxon_rank_ids",
        "taxon_known_mask",
    ]
    max_len = max(int(item["real_mask"].shape[0]) for item in items)
    batch = {key: torch.stack([pad_time_tensor(item[key], max_len) for item in items]) for key in time_keys}
    batch["scale_features"] = torch.stack([item["scale_features"] for item in items])
    batch["point_id_start"] = torch.stack([item["point_id_start"] for item in items])
    batch["study_id"] = [item["study_id"] for item in items]
    batch["individual_id"] = [item["individual_id"] + [""] * (max_len - len(item["individual_id"])) for item in items]
    batch["taxon_name"] = [item["taxon_name"] + [""] * (max_len - len(item["taxon_name"])) for item in items]
    batch["band_ids"] = items[0]["band_ids"]
    batch["max_sequence_len"] = max(int(item["max_sequence_len"]) for item in items)
    return batch
