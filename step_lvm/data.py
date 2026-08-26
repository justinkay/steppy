from bisect import bisect_left
from collections import Counter
from copy import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from movebench import Study, paths
from movebench.bench import config as bench_config
from movebench.datasets.chips import ChipDataset
from movebench.geometry import (
    LOCAL_GEOMETRY,
    geodesic_distance_m,
    local_xy_m_from_lonlat,
)
from movebench.layers import REGISTRY
from movebench.layers.config import load_layers_config
from movebench.study import resolve_study_selection
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    SET_COL,
    TIME_COL,
    arrival_bearing_rad,
    fit_interval_gap_cutoffs,
    load_trajectories_csv,
    prepare_interval_step_starts,
)

from step_lvm.alphaearth import AlphaEarthCatalog, alphaearth_query_geometry
from step_lvm.defaults import MOVEBENCH_DATA_ROOT
from step_lvm.taxonomy import TaxonomyVocabulary
from step_lvm.training import atomic_torch_save

os.environ.setdefault("MOVEBENCH_DATA_ROOT", MOVEBENCH_DATA_ROOT)
os.environ.setdefault("CPL_LOG", os.devnull)


TAXON_COL = "individual-taxon-canonical-name"
ALIGNED_HORIZONS = ("1h", "12h", "1d", "7d")

DATASET_CACHE_VERSION = 16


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


def _incoming_state_metadata(
    prepared,
    origins,
    *,
    step_time_s,
    max_step_length_m,
    outgoing_bearings=None,
):
    origins = origins.reset_index(drop=True)
    n = len(origins)
    incoming_valid = np.zeros(n, dtype=bool)
    incoming_interval_feature = np.zeros(n, dtype=np.float32)
    previous_step_length_m = np.zeros(n, dtype=np.float32)
    start_bearing = np.zeros(n, dtype=np.float32)
    turn_angle_rad = (
        None
        if outgoing_bearings is None
        else np.zeros(n, dtype=np.float32)
    )

    starts = prepared.set_index(POINT_ID_COL).loc[
        origins["point_id_start"].to_numpy()
    ]
    start_burst = starts["burst_id"].to_numpy(dtype=np.int64, copy=False)
    step_times = (
        pd.to_datetime(origins["timestamp"])
        .to_numpy(dtype="datetime64[ns]", copy=False)
        .astype(np.int64, copy=False)
    )
    horizon_ns = int(step_time_s) * 1_000_000_000

    for individual, indices in origins.groupby(
        INDIVIDUAL_COL, sort=False
    ).groups.items():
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

        selected = origins.iloc[output_indices]
        lengths = geodesic_distance_m(
            candidates[LAT_COL].to_numpy(dtype=np.float64, copy=False),
            candidates[LON_COL].to_numpy(dtype=np.float64, copy=False),
            selected["start_lat"].to_numpy(dtype=np.float64, copy=False),
            selected["start_lon"].to_numpy(dtype=np.float64, copy=False),
        )
        incoming_bearings = arrival_bearing_rad(
            candidates[LAT_COL].to_numpy(dtype=np.float64, copy=False),
            candidates[LON_COL].to_numpy(dtype=np.float64, copy=False),
            selected["start_lat"].to_numpy(dtype=np.float64, copy=False),
            selected["start_lon"].to_numpy(dtype=np.float64, copy=False),
        )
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
        )
        if outgoing_bearings is not None:
            selected_outgoing = outgoing_bearings[output_indices]
            valid &= np.isfinite(selected_outgoing)
        valid_indices = output_indices[valid]
        incoming_valid[valid_indices] = True
        previous_step_length_m[valid_indices] = lengths[valid]
        start_bearing[valid_indices] = incoming_bearings[valid]
        if outgoing_bearings is not None:
            turn_angle_rad[valid_indices] = (
                selected_outgoing[valid] - incoming_bearings[valid] + np.pi
            ) % (2.0 * np.pi) - np.pi

    metadata = {
        "incoming_valid": torch.from_numpy(incoming_valid),
        "incoming_interval_feature": torch.from_numpy(incoming_interval_feature),
        "previous_step_length_m": torch.from_numpy(previous_step_length_m),
        "start_bearing": torch.from_numpy(start_bearing),
    }
    if turn_angle_rad is not None:
        metadata["turn_angle_rad"] = torch.from_numpy(turn_angle_rad)
    return metadata


def _incoming_movement_metadata(
    prepared,
    steps,
    *,
    step_time_s,
    max_step_length_m,
):
    steps = steps.reset_index(drop=True)
    outgoing_bearings = steps["start_bearing"].to_numpy(
        dtype=np.float64, copy=False
    ) + steps["turn_angle_rad"].to_numpy(dtype=np.float64, copy=False)
    return _incoming_state_metadata(
        prepared,
        steps,
        step_time_s=step_time_s,
        max_step_length_m=max_step_length_m,
        outgoing_bearings=outgoing_bearings,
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


def _record_index(records):
    ordered = sorted(records, key=lambda r: (r.timestamp_ns, r.point_id_start))
    records_by_endpoint = {}
    records_by_end_time = {}
    for record in ordered:
        records_by_endpoint.setdefault(
            (record.burst_id, record.point_id_end, record.timestamp_end_ns), []
        ).append(record)
        records_by_end_time.setdefault(record.timestamp_end_ns, []).append(record)
    return records_by_endpoint, records_by_end_time, sorted(records_by_end_time)


def _choose_record(candidates, step_time_ns):
    return min(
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


def predecessor_for_boundary(index, boundary, *, step_time_ns):
    """Return the same predecessor choice used for an existing record boundary."""
    records_by_endpoint, records_by_end_time, end_times = index
    candidates = records_by_endpoint.get(
        (boundary.burst_id, boundary.point_id_start, boundary.timestamp_ns), []
    )
    if not candidates:
        insert = bisect_left(end_times, boundary.timestamp_ns)
        if insert == 0:
            return None
        candidates = records_by_end_time[end_times[insert - 1]]
    return _choose_record(candidates, step_time_ns)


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
        taxonomy: TaxonomyVocabulary,
        include_environment,
        alphaearth_gpu_cache=False,
        loss_boundary="none",
        context_splits=None,
        allow_empty=False,
    ):
        self.include_environment = bool(include_environment)
        self.alphaearth_gpu_cache = bool(alphaearth_gpu_cache)
        self.loss_boundary = loss_boundary
        self.target_split = str(split)
        self.context_splits = list(
            dict.fromkeys(str(x) for x in (context_splits or [split]))
        )
        if self.target_split not in self.context_splits:
            self.context_splits.append(self.target_split)
        self.sequence_len = int(sequence_len)
        timescale = bench_config.resolve_timescale(timescale_key)
        self.output_hw = tuple(timescale["output_hw"])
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

                target_x_m, target_y_m = local_xy_m_from_lonlat(
                    steps["start_lon"].to_numpy(dtype=np.float64),
                    steps["start_lat"].to_numpy(dtype=np.float64),
                    steps["end_lon"].to_numpy(dtype=np.float64),
                    steps["end_lat"].to_numpy(dtype=np.float64),
                )
                target_rows = np.floor(
                    chips.output_hw[0] / 2.0 - target_y_m / chips.pixel_size_m
                ).astype(np.int64)
                target_cols = np.floor(
                    chips.output_hw[1] / 2.0 + target_x_m / chips.pixel_size_m
                ).astype(np.int64)
                target_xy_m = torch.from_numpy(
                    np.column_stack((target_x_m, target_y_m))
                )
                target_loc_rowmajor = torch.from_numpy(
                    target_rows * chips.output_hw[1] + target_cols
                )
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
                    "target_loc_rowmajor": target_loc_rowmajor,
                    "target_xy_m": target_xy_m,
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
        if not self.windows and not allow_empty:
            raise ValueError(
                f"No {self.target_split!r} sequence windows found "
                f"for studies={studies!r}"
            )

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
            self.loss_boundary,
            self.shared_predecessors,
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
        target_loc_rowmajor = torch.stack(
            [
                self.meta[record.chip_idx]["target_loc_rowmajor"][record.row_idx]
                for record in window
            ]
        )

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
        final_record = window[-1]
        final_meta = self.meta[final_record.chip_idx]

        item = {
            "target_loc_rowmajor": target_loc_rowmajor,
            "target_xy_m": final_meta["target_xy_m"][final_record.row_idx],
            "real_mask": real_mask,
            "loss_boundary_mask": boundary_mask,
            "time_features": time,
            "next_location_features": next_location_features,
            "movement_features": movement_features,
            "step_duration_features": step_duration_features,
            "scale_features": torch.tensor(
                [math.log(float(self.chips[final_record.chip_idx].pixel_size_m))],
                dtype=torch.float32,
            ),
            "horizon_features": torch.tensor(
                [math.log(final_meta["step_time_ns"] / 3_600_000_000_000)],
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
                item["alphaearth_output_hw"] = self.output_hw
            else:
                item["x"] = env.contiguous()
                item["map_valid"] = env_valid.contiguous()
        return item

    def sequence_records(self, record):
        """Return the same backward record walk used by __getitem__."""
        window = []
        while record is not None and len(window) < self.sequence_len:
            window.append(record)
            record = self.prev_records[record]
        window.reverse()
        return window

    def item_for_record(self, record):
        """Materialize an arbitrary record through the unchanged item path."""
        dataset = copy(self)
        dataset.windows = (record,)
        return dataset[0]


def _aligned_origin_metadata(datasets, reference_horizon, all_endpoints):
    reference = datasets[reference_horizon]
    origins_by_study = {}
    for window in reference.windows:
        records = (
            reference.sequence_records(window)
            if all_endpoints
            else (window,)
        )
        for record in records:
            group = AlignedHorizonSequenceDataset._record_group(
                reference, record
            )
            key = (group, record.point_id_start, record.timestamp_ns)
            origins_by_study.setdefault(group[0], set()).add(key)

    trajectories_by_study = {}
    for study_id in origins_by_study:
        study = Study(study_id)
        trajectories_by_study[study_id] = load_trajectories_csv(
            study.trajectories_path
        )
    origin_features = {horizon: {} for horizon in ALIGNED_HORIZONS}
    study_static_features = {}
    study_context_available = {}
    for horizon, dataset in datasets.items():
        chips_by_study = {}
        for chip_idx, metadata in enumerate(dataset.meta):
            chips_by_study.setdefault(
                metadata["study_id"], dataset.chips[chip_idx]
            )

        for study_id, required_keys in origins_by_study.items():
            trajectories = trajectories_by_study[study_id]
            chip = chips_by_study.get(study_id)
            if chip is None:
                origin_features[horizon].update(
                    {
                        key: (torch.zeros(4), torch.zeros(5))
                        for key in required_keys
                    }
                )
                study_static_features[horizon, study_id] = (
                    torch.zeros(1),
                    torch.zeros(1),
                )
                study_context_available[horizon, study_id] = False
                continue

            study_context_available[horizon, study_id] = True
            plan = chip.plan
            max_step_length_m = float(chip.step_buffer_m)
            pixel_size_m = float(chip.pixel_size_m)

            step_time_s = int(plan.step_spec.step_time_s)
            gap_q = float(plan.step_spec.gap_q)
            gap_cutoffs = fit_interval_gap_cutoffs(
                trajectories.loc[trajectories[SET_COL] == "train"],
                gap_q=gap_q,
            )
            prepared = prepare_interval_step_starts(
                trajectories.loc[
                    trajectories[SET_COL].isin(dataset.context_splits)
                ].copy(),
                step_time_s=step_time_s,
                gap_q=gap_q,
                gap_cutoffs=gap_cutoffs,
            )
            required_point_ids = {
                key[1] for key in required_keys
            }
            candidates = prepared.loc[
                prepared[POINT_ID_COL].isin(required_point_ids)
            ].copy()
            candidate_keys = [
                (
                    (study_id, str(row[INDIVIDUAL_COL])),
                    int(row[POINT_ID_COL]),
                    int(pd.Timestamp(row[TIME_COL]).value),
                )
                for _, row in candidates.iterrows()
            ]
            keep = [key in required_keys for key in candidate_keys]
            candidates = candidates.loc[keep].reset_index(drop=True)
            candidate_keys = [
                key for key, include in zip(candidate_keys, keep) if include
            ]
            origins = candidates.rename(
                columns={
                    POINT_ID_COL: "point_id_start",
                    TIME_COL: "timestamp",
                    LON_COL: "start_lon",
                    LAT_COL: "start_lat",
                }
            )
            incoming = _incoming_state_metadata(
                prepared,
                origins,
                step_time_s=step_time_s,
                max_step_length_m=max_step_length_m,
            )
            movement = torch.zeros((len(origins), 5), dtype=torch.float32)
            valid = incoming["incoming_valid"]
            movement[:, 3] = valid
            movement[:, 4] = incoming["incoming_interval_feature"]
            movement[valid, 0] = incoming["start_bearing"][valid].sin()
            movement[valid, 1] = incoming["start_bearing"][valid].cos()
            movement[valid, 2] = incoming["previous_step_length_m"][valid].log1p()
            times = time_features(origins["timestamp"], origins["start_lon"])
            origin_features[horizon].update(
                {
                    key: (times[index], movement[index])
                    for index, key in enumerate(candidate_keys)
                }
            )
            missing = required_keys - origin_features[horizon].keys()
            if missing:
                raise KeyError(
                    f"aligned origins missing from {horizon} trajectory: "
                    f"{sorted(missing)[:3]}"
                )
            study_static_features[horizon, study_id] = (
                torch.tensor([math.log(pixel_size_m)], dtype=torch.float32),
                torch.tensor(
                    [math.log(step_time_s / 3600.0)], dtype=torch.float32
                ),
            )

    return origin_features, study_static_features, study_context_available


class AlignedHorizonSequenceDataset(Dataset):
    """Group horizon-specific contexts at aligned forecast origins."""

    temporal_keys = (
        "target_loc_rowmajor",
        "real_mask",
        "time_features",
        "movement_features",
        "next_location_features",
        "step_duration_features",
    )
    static_keys = (
        "taxon_node_ids",
        "scale_features",
        "horizon_features",
        "context_available",
    )
    target_keys = (
        "target_valid",
        "target_loc_rowmajor",
        "target_xy_m",
        "next_location_features",
        "step_duration_features",
        "point_id_end",
        "timestamp_end_ns",
    )

    def __init__(
        self,
        datasets,
        origin_features,
        study_static_features,
        study_context_available,
        *,
        reference_horizon="1h",
        all_endpoints=True,
    ):
        self.datasets = {
            horizon: datasets[horizon] for horizon in ALIGNED_HORIZONS
        }
        self.reference_horizon = reference_horizon
        self.all_endpoints = bool(all_endpoints)
        self.reference = self.datasets[reference_horizon]
        self.windows = self.reference.windows
        self.meta = self.reference.meta
        self.sequence_len = self.reference.sequence_len
        self.sequence_lens = {
            horizon: dataset.sequence_len
            for horizon, dataset in self.datasets.items()
        }
        self.band_ids = self.reference.band_ids
        self.output_hw = self.reference.output_hw
        self.study_ids = self.reference.study_ids
        self.skipped = {
            horizon: dataset.skipped
            for horizon, dataset in self.datasets.items()
        }
        self.origin_features = origin_features
        self.study_static_features = study_static_features
        self.study_context_available = study_context_available

        self.target_records = {}
        self.context_indexes = {}
        self.step_time_ns = {}
        for horizon, dataset in self.datasets.items():
            records_by_group = {}
            target_candidates = {}
            for record in dataset.prev_records:
                group = self._record_group(dataset, record)
                records_by_group.setdefault(group, []).append(record)
                key = (group, record.point_id_start, record.timestamp_ns)
                target_candidates.setdefault(key, []).append(record)

            for group, records in records_by_group.items():
                first = records[0]
                step_time_ns = int(
                    dataset.meta[first.chip_idx]["step_time_ns"]
                )
                self.context_indexes[horizon, group] = _record_index(records)
                self.step_time_ns[horizon, group] = step_time_ns

            self.target_records[horizon] = {
                key: _choose_record(
                    candidates,
                    self.step_time_ns[horizon, key[0]],
                )
                for key, candidates in target_candidates.items()
            }

    @staticmethod
    def _record_group(dataset, record):
        meta = dataset.meta[record.chip_idx]
        return (
            meta["study_id"],
            meta["individual_id"][record.row_idx],
        )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[int(idx)]
        endpoints = (
            self.reference.sequence_records(window)
            if self.all_endpoints
            else (window,)
        )
        contexts = {horizon: [] for horizon in ALIGNED_HORIZONS}
        targets = {horizon: [] for horizon in ALIGNED_HORIZONS}
        study_ids = []
        individual_ids = []

        for endpoint in endpoints:
            group = self._record_group(self.reference, endpoint)
            study_ids.append(group[0])
            individual_ids.append(group[1])
            key = (group, endpoint.point_id_start, endpoint.timestamp_ns)
            for horizon in ALIGNED_HORIZONS:
                context, target = self._context_and_target(
                    horizon,
                    group,
                    key,
                    endpoint,
                )
                contexts[horizon].append(context)
                targets[horizon].append(target)

        return {
            "point_id_start": torch.tensor(
                [record.point_id_start for record in endpoints],
                dtype=torch.long,
            ),
            "timestamp_ns": torch.tensor(
                [record.timestamp_ns for record in endpoints],
                dtype=torch.long,
            ),
            "study_id": study_ids,
            "individual_id": individual_ids,
            "contexts": contexts,
            "targets": targets,
        }

    def _context_and_target(self, horizon, group, key, endpoint):
        dataset = self.datasets[horizon]
        target_record = self.target_records[horizon].get(key)
        if target_record is not None:
            item = dataset.item_for_record(target_record)
            target = {
                "target_valid": torch.tensor(True),
                "target_loc_rowmajor": item["target_loc_rowmajor"][-1].clone(),
                "target_xy_m": item["target_xy_m"].clone(),
                "next_location_features": item["next_location_features"][
                    -1
                ].clone(),
                "step_duration_features": item["step_duration_features"][
                    -1
                ].clone(),
                "point_id_end": torch.tensor(
                    target_record.point_id_end,
                    dtype=torch.long,
                ),
                "timestamp_end_ns": torch.tensor(
                    target_record.timestamp_end_ns,
                    dtype=torch.long,
                ),
            }
            return self._context_with_query(
                horizon, group, key, endpoint, item, drop_final=True
            ), target

        index = self.context_indexes.get((horizon, group))
        anchor = (
            None
            if index is None
            else predecessor_for_boundary(
                index,
                endpoint,
                step_time_ns=self.step_time_ns[horizon, group],
            )
        )
        history = None if anchor is None else dataset.item_for_record(anchor)
        context = self._context_with_query(
            horizon, group, key, endpoint, history, drop_final=False
        )
        return context, self._empty_target()

    def _context_with_query(
        self,
        horizon,
        group,
        key,
        endpoint,
        history,
        *,
        drop_final,
    ):
        available = 0 if history is None else len(history["real_mask"])
        if drop_final:
            available -= 1
        history_len = min(available, self.sequence_lens[horizon] - 1)
        history_slice = slice(available - history_len, available)
        query_time, query_movement = self.origin_features[horizon][key]

        def append_query(field, value):
            previous = (
                value.new_empty((0, *value.shape))
                if history is None
                else history[field][history_slice]
            )
            return torch.cat((previous, value.unsqueeze(0)))

        scale, horizon_feature = self.study_static_features[
            horizon, group[0]
        ]
        reference_meta = self.reference.meta[endpoint.chip_idx]
        return {
            "target_loc_rowmajor": append_query(
                "target_loc_rowmajor", torch.tensor(0, dtype=torch.long)
            ),
            "real_mask": torch.ones(history_len + 1, dtype=torch.bool),
            "time_features": append_query("time_features", query_time),
            "movement_features": append_query(
                "movement_features", query_movement
            ),
            "next_location_features": append_query(
                "next_location_features", torch.zeros(3)
            ),
            "step_duration_features": append_query(
                "step_duration_features", torch.zeros(1)
            ),
            "taxon_node_ids": reference_meta["taxon_node_ids"][
                endpoint.row_idx
            ],
            "scale_features": scale,
            "horizon_features": horizon_feature,
            "context_available": torch.tensor(
                self.study_context_available[horizon, group[0]]
            ),
        }

    @staticmethod
    def _empty_target():
        return {
            "target_valid": torch.tensor(False),
            "target_loc_rowmajor": torch.tensor(0, dtype=torch.long),
            "target_xy_m": torch.zeros(2, dtype=torch.float64),
            "next_location_features": torch.zeros(3, dtype=torch.float32),
            "step_duration_features": torch.zeros(1, dtype=torch.float32),
            "point_id_end": torch.tensor(-1, dtype=torch.long),
            "timestamp_end_ns": torch.tensor(-1, dtype=torch.long),
        }


def load_dataset(args, taxonomy, split, context_splits, *, allow_empty=False):
    context_splits = list(context_splits)
    timescale = bench_config.resolve_timescale(args.timescale)
    alphaearth_gpu_cache = args.alphaearth_gpu_cache
    loss_boundary = args.loss_boundary
    cache_path = None
    if args.dataset_cache_dir is not None:
        payload = {
            "version": DATASET_CACHE_VERSION,
            "encoder": args.encoder,
            "alphaearth_gpu_cache": alphaearth_gpu_cache,
            "loss_boundary": loss_boundary,
            "allow_empty": allow_empty,
            "studies": list(resolve_study_selection(args.studies)),
            "timescale": args.timescale,
            "split": split,
            "context_splits": context_splits,
            "sequence_len": args.sequence_len,
            "output_hw": list(timescale["output_hw"]),
            "geometry": LOCAL_GEOMETRY,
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
        taxonomy=taxonomy,
        include_environment=args.encoder == "spatial",
        alphaearth_gpu_cache=alphaearth_gpu_cache,
        loss_boundary=loss_boundary,
        allow_empty=allow_empty,
    )
    if cache_path is not None:
        atomic_torch_save(cache_path, dataset)
        print(f"saved dataset cache: {cache_path}")
    return dataset


def load_aligned_dataset(
    args,
    taxonomy,
    split,
    context_splits,
    *,
    reference_horizon="1h",
    all_endpoints=True,
):
    datasets = {}
    for horizon in ALIGNED_HORIZONS:
        horizon_args = copy(args)
        horizon_args.timescale = horizon
        horizon_args.sequence_len = args.sequence_lens[horizon]
        datasets[horizon] = load_dataset(
            horizon_args,
            taxonomy,
            split,
            context_splits,
            allow_empty=horizon != reference_horizon,
        )
    (
        origin_features,
        study_static_features,
        study_context_available,
    ) = _aligned_origin_metadata(
        datasets, reference_horizon, all_endpoints
    )
    return AlignedHorizonSequenceDataset(
        datasets,
        origin_features,
        study_static_features,
        study_context_available,
        reference_horizon=reference_horizon,
        all_endpoints=all_endpoints,
    )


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
    batch["target_xy_m"] = torch.stack([item["target_xy_m"] for item in items])
    batch["scale_features"] = torch.stack([item["scale_features"] for item in items])
    batch["horizon_features"] = torch.stack(
        [item["horizon_features"] for item in items]
    )
    if "alphaearth_center_deg" in batch:
        real_mask = batch["real_mask"].bool()
        centers = batch.pop("alphaearth_center_deg")[real_mask].numpy()
        scales = (
            batch["scale_features"]
            .exp()
            .expand(-1, max_len)[real_mask]
            .numpy()
        )
        longitude, latitude, bounds = alphaearth_query_geometry(
            centers, scales, items[0]["alphaearth_output_hw"]
        )
        batch["alphaearth_longitude_deg"] = torch.from_numpy(longitude)
        batch["alphaearth_latitude_deg"] = torch.from_numpy(latitude)
        batch["alphaearth_bounds_deg"] = torch.from_numpy(bounds)
    batch["point_id_start"] = torch.stack([item["point_id_start"] for item in items])
    batch["study_id"] = [item["study_id"] for item in items]
    batch["individual_id"] = [
        item["individual_id"] + [""] * (max_len - len(item["individual_id"]))
        for item in items
    ]
    batch["taxon_name"] = [
        item["taxon_name"] + [""] * (max_len - len(item["taxon_name"]))
        for item in items
    ]
    batch["band_ids"] = items[0]["band_ids"]
    return batch


def collate_aligned_horizon_sequences(items):
    endpoint_counts = [len(item["point_id_start"]) for item in items]
    max_endpoints = max(endpoint_counts)
    endpoint_mask = torch.arange(max_endpoints)[None] < torch.tensor(
        endpoint_counts
    )[:, None]
    batch = {
        "horizons": ALIGNED_HORIZONS,
        "endpoint_mask": endpoint_mask,
        "point_id_start": pad_sequence(
            [item["point_id_start"] for item in items],
            batch_first=True,
            padding_value=-1,
        ),
        "timestamp_ns": pad_sequence(
            [item["timestamp_ns"] for item in items],
            batch_first=True,
            padding_value=-1,
        ),
        "study_id": [
            item["study_id"]
            + [""] * (max_endpoints - len(item["study_id"]))
            for item in items
        ],
        "individual_id": [
            item["individual_id"]
            + [""] * (max_endpoints - len(item["individual_id"]))
            for item in items
        ],
        "contexts": {},
        "targets": {},
    }

    endpoint_slices = []
    start = 0
    for count in endpoint_counts:
        endpoint_slices.append(slice(start, start + count))
        start += count

    for horizon in ALIGNED_HORIZONS:
        flat_contexts = [
            context
            for item in items
            for context in item["contexts"][horizon]
        ]
        contexts = {}
        for key in AlignedHorizonSequenceDataset.temporal_keys:
            padded = pad_sequence(
                [context[key] for context in flat_contexts],
                batch_first=True,
            )
            values = padded.new_zeros(
                (len(items), max_endpoints, *padded.shape[1:])
            )
            for batch_index, endpoint_slice in enumerate(endpoint_slices):
                values[batch_index, : endpoint_counts[batch_index]] = padded[
                    endpoint_slice
                ]
            contexts[key] = values

        for key in AlignedHorizonSequenceDataset.static_keys:
            stacked = torch.stack(
                [context[key] for context in flat_contexts]
            )
            values = stacked.new_zeros(
                (len(items), max_endpoints, *stacked.shape[1:])
            )
            for batch_index, endpoint_slice in enumerate(endpoint_slices):
                values[batch_index, : endpoint_counts[batch_index]] = stacked[
                    endpoint_slice
                ]
            contexts[key] = values
        batch["contexts"][horizon] = contexts

        flat_targets = [
            target
            for item in items
            for target in item["targets"][horizon]
        ]
        targets = {}
        for key in AlignedHorizonSequenceDataset.target_keys:
            stacked = torch.stack([target[key] for target in flat_targets])
            fill_value = -1 if key in ("point_id_end", "timestamp_end_ns") else 0
            values = stacked.new_full(
                (len(items), max_endpoints, *stacked.shape[1:]),
                fill_value,
            )
            for batch_index, endpoint_slice in enumerate(endpoint_slices):
                values[batch_index, : endpoint_counts[batch_index]] = stacked[
                    endpoint_slice
                ]
            targets[key] = values
        batch["targets"][horizon] = targets

    return batch
