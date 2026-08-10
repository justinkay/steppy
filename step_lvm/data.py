from bisect import bisect_left
from collections import Counter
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
from rasterio.transform import from_bounds
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from step_lvm.alphaearth import AlphaEarthCatalog, EARTH_RADIUS_M
from step_lvm.defaults import MOVEBENCH_DATA_ROOT, OUTPUT_HW
from step_lvm.taxonomy import TaxonomyVocabulary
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
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    SET_COL,
    TIME_COL,
    bearing_rad,
    fit_interval_gap_cutoffs,
    haversine_distance_m,
    load_trajectories_csv,
    prepare_interval_step_starts,
)


TAXON_COL = "individual-taxon-canonical-name"

DATASET_CACHE_VERSION = 13


def _target_geometry(steps, idx, pixel_size_m, output_hw):
    distance_m = float(steps.at[idx, "step_length_m"])
    heading = float(steps.at[idx, "start_bearing"]) + float(
        steps.at[idx, "turn_angle_rad"]
    )
    x_m = distance_m * math.sin(heading)
    y_m = distance_m * math.cos(heading)
    height, width = output_hw
    row = math.floor(height / 2.0 - y_m / pixel_size_m)
    col = math.floor(width / 2.0 + x_m / pixel_size_m)
    return x_m, y_m, row * width + col


class ChipDataset(MoveBenchChipDataset):
    """Patch for coordinate reference system mismatch in MoveBench - correctly account for 
    distortion at higher latitudes. TODO: Fix this upstream in MoveBench.
    """

    def _environment_geometry(self, idx):
        step = self.step_starts_df.iloc[int(idx)]
        height, width = self.output_hw
        pixel_size_m = self.pixel_size_m
        edge_m = self.step_buffer_m + 0.5 * pixel_size_m
        target_crs = (
            f"+proj=aeqd +lat_0={float(step['start_lat']):.17g} "
            f"+lon_0={float(step['start_lon']):.17g} +R={EARTH_RADIUS_M:.17g} "
            "+units=m +no_defs +type=crs"
        )
        to_target = Transformer.from_crs(
            "EPSG:4326",
            target_crs,
            always_xy=True,
        )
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
            -edge_m,
            -edge_m,
            edge_m,
            edge_m,
            width,
            height,
        )
        return step, target_crs, source_bounds, dst_transform

    def target_xy_m(self, idx):
        return _target_geometry(
            self.step_starts_df, int(idx), self.pixel_size_m, self.output_hw
        )[:2]

    def __getitem__(self, idx):
        step, target_crs, source_bounds, dst_transform = (
            self._environment_geometry(idx)
        )
        height, width = self.output_hw

        values = None
        for bounds in source_bounds:
            raster = self.io.load_layer(
                self.plan.layers_in_order[0],
                bounds_latlon=bounds,
                timestamp=step["timestamp"],
            )
            (aligned,), _, _ = reproject_to_meters(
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
        return env, valid


@dataclass(frozen=True)
class StepRecord:
    chip_idx: int
    row_idx: int
    point_id_start: int
    point_id_end: int
    timestamp_ns: int
    timestamp_end_ns: int
    burst_id: int


def time_features(timestamps, longitudes):
    ts = pd.to_datetime(timestamps, utc=True, errors="raise")

    # convert to mean solar time (local time) rather than UTC
    ts += pd.to_timedelta(
        np.asarray(longitudes, dtype=np.float64) / 15.0,
        unit="h",
    )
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


def _incoming_movement_metadata(
    prepared,
    steps,
    *,
    step_time_s,
    max_step_length_m,
):
    steps = steps.reset_index(drop=True)
    n = len(steps)
    incoming_valid = np.zeros(n, dtype=bool)
    incoming_interval_feature = np.zeros(n, dtype=np.float32)
    previous_step_length_m = np.zeros(n, dtype=np.float32)
    start_bearing = np.zeros(n, dtype=np.float32)
    turn_angle_rad = np.zeros(n, dtype=np.float32)

    starts = prepared.set_index(POINT_ID_COL).loc[
        steps["point_id_start"].to_numpy()
    ]
    start_burst = starts["burst_id"].to_numpy(dtype=np.int64, copy=False)
    step_times = (
        pd.to_datetime(steps["timestamp"])
        .to_numpy(dtype="datetime64[ns]", copy=False)
        .astype(np.int64, copy=False)
    )
    horizon_ns = int(step_time_s) * 1_000_000_000

    for individual, indices in steps.groupby(INDIVIDUAL_COL, sort=False).groups.items():
        indices = np.asarray(indices, dtype=np.int64)
        trajectory = prepared.loc[
            prepared[INDIVIDUAL_COL] == individual
        ].sort_values([TIME_COL, POINT_ID_COL])
        raw_times = (
            trajectory[TIME_COL]
            .to_numpy(dtype="datetime64[ns]", copy=False)
            .astype(np.int64, copy=False)
        )
        targets = step_times[indices] - horizon_ns
        insert = np.searchsorted(raw_times, targets, side="left")
        left = insert - 1
        right = insert
        left_valid = left >= 0
        right_valid = right < len(raw_times)
        right_rows = np.flatnonzero(right_valid)
        right_valid[right_rows] &= (
            raw_times[right[right_rows]] < step_times[indices[right_rows]]
        )

        max_error = np.iinfo(np.int64).max
        left_error = np.full(len(indices), max_error, dtype=np.int64)
        right_error = np.full(len(indices), max_error, dtype=np.int64)
        left_error[left_valid] = np.abs(
            raw_times[left[left_valid]] - targets[left_valid]
        )
        right_error[right_valid] = np.abs(
            raw_times[right[right_valid]] - targets[right_valid]
        )
        chosen = np.full(len(indices), -1, dtype=np.int64)
        chosen[left_valid] = left[left_valid]
        choose_right = right_valid & (right_error <= left_error)
        chosen[choose_right] = right[choose_right]

        found = chosen >= 0
        if not found.any():
            continue
        output_indices = indices[found]
        candidates = trajectory.iloc[chosen[found]]
        intervals_s = (
            step_times[output_indices] - raw_times[chosen[found]]
        ) / 1_000_000_000.0
        incoming_interval_feature[output_indices] = np.log(
            intervals_s / float(step_time_s)
        )

        selected = steps.iloc[output_indices]
        lengths = haversine_distance_m(
            candidates[LAT_COL].to_numpy(dtype=np.float64, copy=False),
            candidates[LON_COL].to_numpy(dtype=np.float64, copy=False),
            selected["start_lat"].to_numpy(dtype=np.float64, copy=False),
            selected["start_lon"].to_numpy(dtype=np.float64, copy=False),
        )
        incoming_bearings = bearing_rad(
            candidates[LAT_COL].to_numpy(dtype=np.float64, copy=False),
            candidates[LON_COL].to_numpy(dtype=np.float64, copy=False),
            selected["start_lat"].to_numpy(dtype=np.float64, copy=False),
            selected["start_lon"].to_numpy(dtype=np.float64, copy=False),
        )
        outgoing_bearings = selected["start_bearing"].to_numpy(
            dtype=np.float64, copy=False
        ) + selected["turn_angle_rad"].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        turns = (outgoing_bearings - incoming_bearings + np.pi) % (
            2.0 * np.pi
        ) - np.pi
        valid = (
            candidates["burst_id"].to_numpy(dtype=np.int64, copy=False)
            == start_burst[output_indices]
        ) & (
            np.abs(intervals_s - float(step_time_s))
            <= float(step_time_s) / 2.0
        )
        valid &= (
            np.isfinite(lengths)
            & (lengths > 0.0)
            & (lengths <= float(max_step_length_m))
            & np.isfinite(incoming_bearings)
            & np.isfinite(outgoing_bearings)
        )
        valid_indices = output_indices[valid]
        incoming_valid[valid_indices] = True
        previous_step_length_m[valid_indices] = lengths[valid]
        start_bearing[valid_indices] = incoming_bearings[valid]
        turn_angle_rad[valid_indices] = turns[valid]

    return {
        "incoming_valid": torch.from_numpy(incoming_valid),
        "incoming_interval_feature": torch.from_numpy(incoming_interval_feature),
        "previous_step_length_m": torch.from_numpy(previous_step_length_m),
        "start_bearing": torch.from_numpy(start_bearing),
        "turn_angle_rad": torch.from_numpy(turn_angle_rad),
    }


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


def loss_boundary_mask(window, mode, shared_predecessors=()):
    """Mask loss before the most recent fallback or fan-out boundary."""
    mask = torch.ones(len(window), dtype=torch.bool)
    if mode == "none":
        return mask

    start = 0
    for i, (older, newer) in enumerate(zip(window, window[1:]), start=1):
        exact = (
            older.burst_id == newer.burst_id
            and older.point_id_end == newer.point_id_start
            and older.timestamp_end_ns == newer.timestamp_ns
        )
        if (mode == "fallback" and not exact) or (
            mode == "fanout" and older in shared_predecessors
        ):
            start = i
    mask[:start] = False
    return mask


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
        include_environment,
        alphaearth_gpu_cache=False,
        loss_boundary="none",
        context_splits=None,
    ):
        self.include_environment = bool(include_environment)
        self.alphaearth_gpu_cache = bool(alphaearth_gpu_cache)
        self.loss_boundary = loss_boundary
        self.target_split = str(split)
        self.context_splits = list(dict.fromkeys([str(x) for x in (context_splits or [split])]))
        if self.target_split not in self.context_splits:
            self.context_splits.append(self.target_split)
        self.sequence_len = int(sequence_len)
        self.output_hw = tuple(output_hw)
        self.study_ids = []
        self.chips = []
        self.meta = []
        self.windows = []
        self.prev_records = {}
        self.skipped = []
        self.band_ids = None

        study_plans = []
        for study_id in resolve_study_selection(studies):
            study = Study(study_id)
            timescale = bench_config.resolve_timescale(timescale_key, study_id=study_id)
            base_config = load_layers_config(paths.repo_root() / str(timescale["layers_config"]))
            alphaearth_config = replace(base_config, layers=["alphaearth_embeddings"])
            plan = REGISTRY.resolve(alphaearth_config)
            tile_dir = study.study_dir / "rasters" / str(plan.rasters_hash) / "tiles" / "alphaearth_embeddings"
            if not any(tile_dir.glob("index*.json")):
                self.skipped.append((study_id, f"missing alphaearth_embeddings tile index: {tile_dir}"))
                continue
            study_plans.append((study_id, study, timescale, plan, tile_dir))

        self.alphaearth_catalog = AlphaEarthCatalog.from_tile_directories(
            (study_id, tile_dir)
            for study_id, _, _, _, tile_dir in study_plans
        )

        for study_id, study, timescale, plan, _ in study_plans:
            step_time_s = int(timescale["step_time_s"])
            step_time_ns = step_time_s * 1_000_000_000
            trajectories = load_trajectories_csv(study.trajectories_path)
            gap_q = float(plan.step_spec.gap_q)
            gap_cutoffs = fit_interval_gap_cutoffs(
                trajectories.loc[trajectories[SET_COL] == "train"],
                gap_q=gap_q,
            )
            prepared = prepare_interval_step_starts(
                trajectories.loc[
                    trajectories[SET_COL].isin(self.context_splits)
                ].copy(),
                step_time_s=step_time_s,
                gap_q=gap_q,
                gap_cutoffs=gap_cutoffs,
            )

            records_by_group = {}
            target_records = set()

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
                missing_taxa = sorted(set(steps["taxon_name"]) - set(taxonomy.by_input))
                if missing_taxa:
                    raise KeyError(f"taxonomy vocabulary missing taxa for {study_id}: {missing_taxa}")

                node_rows = [taxonomy.encode(name)[0] for name in steps["taxon_name"]]

                chip_idx = len(self.chips)
                self.chips.append(chips)
                metadata = {
                    **_incoming_movement_metadata(
                        prepared,
                        steps,
                        step_time_s=step_time_s,
                        max_step_length_m=chips.step_buffer_m,
                    ),
                    "study_id": study_id,
                    "step_time_ns": step_time_ns,
                    "time_features": time_features(
                        steps["timestamp"], steps["start_lon"]
                    ),
                    "taxon_node_ids": torch.stack(node_rows),
                    "individual_id": steps[INDIVIDUAL_COL].astype(str).tolist(),
                    "taxon_name": steps["taxon_name"].tolist(),
                }
                if self.include_environment and self.alphaearth_gpu_cache:
                    years = pd.to_datetime(steps["timestamp"]).dt.year
                    metadata["alphaearth_group_id"] = torch.tensor(
                        [
                            self.alphaearth_catalog.resolve_group_id(
                                study_id, year
                            )
                            for year in years
                        ],
                        dtype=torch.long,
                    )
                    metadata["alphaearth_center_deg"] = torch.from_numpy(
                        steps[["start_lon", "start_lat"]].to_numpy(
                            dtype=np.float64,
                            copy=True,
                        )
                    )
                self.meta.append(metadata)

                for row_idx, row in steps.iterrows():
                    record = StepRecord(
                        chip_idx=chip_idx,
                        row_idx=int(row_idx),
                        point_id_start=int(row["point_id_start"]),
                        point_id_end=int(row["point_id_end"]),
                        timestamp_ns=int(pd.Timestamp(row["timestamp"]).value),
                        timestamp_end_ns=int(pd.Timestamp(row["timestamp_end"]).value),
                        burst_id=int(row["burst_id"]),
                    )
                    key = str(row[INDIVIDUAL_COL])
                    records_by_group.setdefault(key, []).append(record)
                    if split_key == self.target_split:
                        target_records.add(record)

            study_windows = []
            for records in records_by_group.values():
                self.prev_records.update(
                    predecessors_for_records(records, step_time_ns=step_time_ns)
                )
                study_windows.extend(
                    record for record in records if record in target_records
                )

            if not study_windows:
                self.skipped.append((study_id, f"no {self.target_split} windows"))
                continue

            self.study_ids.append(study_id)
            self.windows.extend(study_windows)

        self.shared_predecessors = set()
        if self.loss_boundary == "fanout":
            predecessor_counts = Counter(
                record for record in self.prev_records.values() if record is not None
            )
            self.shared_predecessors = {
                record for record, count in predecessor_counts.items() if count > 1
            }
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
        boundary_mask = loss_boundary_mask(
            window,
            getattr(self, "loss_boundary", "none"),
            getattr(self, "shared_predecessors", ()),
        )
        n = len(window)
        if self.include_environment and not self.alphaearth_gpu_cache:
            rows = [
                self.chips[record.chip_idx][record.row_idx]
                for record in window
            ]
            env = torch.stack([row[0] for row in rows])
            env_valid = torch.stack([row[1] for row in rows]).all(
                dim=1,
                keepdim=True,
            )
        target_loc_rowmajor = torch.empty(n, dtype=torch.long)

        time = torch.zeros((n, 4), dtype=torch.float32)
        movement_features = torch.zeros((n, 5), dtype=torch.float32)
        next_location_features = torch.zeros((n, 3), dtype=torch.float32)
        step_duration_features = torch.zeros((n, 1), dtype=torch.float32)
        first_record = window[0]
        first_meta = self.meta[first_record.chip_idx]
        taxon_node_ids = first_meta["taxon_node_ids"][first_record.row_idx]
        individual_id = []
        taxon_name = []

        for t, record in enumerate(window):
            meta = self.meta[record.chip_idx]
            row_idx = int(record.row_idx)
            chip = self.chips[record.chip_idx]
            steps = chip.step_starts_df
            target_loc_rowmajor[t] = _target_geometry(
                steps,
                row_idx,
                chip.pixel_size_m,
                chip.output_hw,
            )[2]
            incoming_valid = bool(meta["incoming_valid"][row_idx])
            start_bearing = float(meta["start_bearing"][row_idx])
            turn_angle = float(meta["turn_angle_rad"][row_idx])
            previous_length = float(meta["previous_step_length_m"][row_idx])
            movement_features[t] = torch.tensor(
                [
                    math.sin(start_bearing) if incoming_valid else 0.0,
                    math.cos(start_bearing) if incoming_valid else 0.0,
                    math.log1p(previous_length) if incoming_valid else 0.0,
                    float(incoming_valid),
                    float(meta["incoming_interval_feature"][row_idx]),
                ],
                dtype=torch.float32,
            )
            next_location_features[t] = torch.tensor(
                [
                    math.log1p(float(steps.at[row_idx, "step_length_m"])),
                    math.sin(turn_angle) if incoming_valid else 0.0,
                    math.cos(turn_angle) if incoming_valid else 0.0,
                ],
                dtype=torch.float32,
            )
            step_duration_features[t, 0] = math.log(
                (record.timestamp_end_ns - record.timestamp_ns) / meta["step_time_ns"]
            )
            time[t] = meta["time_features"][row_idx]
            individual_id.append(meta["individual_id"][row_idx])
            taxon_name.append(meta["taxon_name"][row_idx])

        real_mask = torch.ones((n,), dtype=torch.bool)

        item = {
            "target_loc_rowmajor": target_loc_rowmajor,
            "real_mask": real_mask,
            "loss_boundary_mask": boundary_mask,
            "time_features": time,
            "next_location_features": next_location_features,
            "movement_features": movement_features,
            "step_duration_features": step_duration_features,
            "scale_features": torch.tensor(
                [math.log(float(self.chips[window[0].chip_idx].pixel_size_m))],
                dtype=torch.float32,
            ),
            "point_id_start": torch.tensor(window[-1].point_id_start, dtype=torch.long),
            "taxon_node_ids": taxon_node_ids,
            "study_id": first_meta["study_id"],
            "individual_id": individual_id,
            "taxon_name": taxon_name,
            "band_ids": list(self.band_ids),
        }
        if self.include_environment:
            if self.alphaearth_gpu_cache:
                item["alphaearth_group_id"] = torch.stack(
                    [
                        self.meta[record.chip_idx]["alphaearth_group_id"][
                            record.row_idx
                        ]
                        for record in window
                    ]
                )
                item["alphaearth_center_deg"] = torch.stack(
                    [
                        self.meta[record.chip_idx]["alphaearth_center_deg"][
                            record.row_idx
                        ]
                        for record in window
                    ]
                )
            else:
                item["x"] = env.contiguous()
                item["map_valid"] = env_valid.contiguous()
        return item


def load_dataset(args, taxonomy, split, context_splits):
    context_splits = list(context_splits)
    alphaearth_gpu_cache = getattr(args, "alphaearth_gpu_cache", False)
    loss_boundary = getattr(args, "loss_boundary", "none")
    cache_path = None
    if args.dataset_cache_dir is not None:
        payload = {
            "version": DATASET_CACHE_VERSION,
            "encoder": args.encoder,
            "alphaearth_gpu_cache": alphaearth_gpu_cache,
            "loss_boundary": loss_boundary,
            "studies": list(resolve_study_selection(args.studies)),
            "timescale": args.timescale,
            "split": split,
            "context_splits": context_splits,
            "sequence_len": args.sequence_len,
            "output_hw": list(OUTPUT_HW),
            "taxonomy_sha256": taxonomy.csv_sha256,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        cache_path = Path(args.dataset_cache_dir) / f"{digest}.pt"
        if cache_path.exists():
            print(f"loading dataset cache: {cache_path}")
            return torch.load(cache_path, weights_only=False)

    dataset = AllStudyStepSequenceDataset(
        studies=args.studies,
        timescale_key=args.timescale,
        split=split,
        context_splits=context_splits,
        sequence_len=args.sequence_len,
        output_hw=OUTPUT_HW,
        taxonomy=taxonomy,
        include_environment=args.encoder == "spatial",
        alphaearth_gpu_cache=alphaearth_gpu_cache,
        loss_boundary=loss_boundary,
    )
    if cache_path is not None:
        atomic_torch_save(cache_path, dataset)
        print(f"saved dataset cache: {cache_path}")
    return dataset


def collate_step_sequences(items):
    time_keys = [
        "target_loc_rowmajor",
        "real_mask",
        "loss_boundary_mask",
        "time_features",
        "movement_features",
        "next_location_features",
        "step_duration_features",
    ]
    if "alphaearth_group_id" in items[0]:
        time_keys = [
            "alphaearth_group_id",
            "alphaearth_center_deg",
            *time_keys,
        ]
    elif "x" in items[0]:
        time_keys = ["x", "map_valid", *time_keys]
    batch = {
        key: pad_sequence([item[key] for item in items], batch_first=True)
        for key in time_keys
    }
    max_len = batch["real_mask"].shape[1]
    batch["taxon_node_ids"] = torch.stack([item["taxon_node_ids"] for item in items])
    batch["scale_features"] = torch.stack([item["scale_features"] for item in items])
    batch["point_id_start"] = torch.stack([item["point_id_start"] for item in items])
    batch["study_id"] = [item["study_id"] for item in items]
    batch["individual_id"] = [item["individual_id"] + [""] * (max_len - len(item["individual_id"])) for item in items]
    batch["taxon_name"] = [item["taxon_name"] + [""] * (max_len - len(item["taxon_name"])) for item in items]
    batch["band_ids"] = items[0]["band_ids"]
    return batch
