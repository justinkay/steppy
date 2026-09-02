from bisect import bisect_left, bisect_right
from collections import Counter
from copy import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from movebench import Study
from movebench.geometry import (
    LOCAL_GEOMETRY,
    geodesic_distance_m,
    local_xy_m_from_lonlat,
)
from movebench.study import resolve_study_selection
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    SET_COL,
    TIME_COL,
    arrival_bearing_rad,
    bearing_rad,
    fit_interval_gap_cutoffs,
    fit_interval_step_length_cutoff_m,
    fit_interval_step_support,
    load_trajectories_csv,
    prepare_interval_step_starts,
    select_step_starts_with_support,
)

from steppy.defaults import MOVEBENCH_DATA_ROOT
from steppy.taxonomy import TaxonomyVocabulary
from steppy.timescales import (
    continuous_sequence_length,
    power_law_horizon,
    resolve_movement_timescale,
)
from steppy.training import atomic_torch_save

os.environ.setdefault("MOVEBENCH_DATA_ROOT", MOVEBENCH_DATA_ROOT)


TAXON_COL = "individual-taxon-canonical-name"
ALIGNED_HORIZONS = ("1h", "12h", "1d", "7d")

DATASET_CACHE_VERSION = 17
CONTINUOUS_DATASET_CACHE_VERSION = 1
HOUR_NS = 3_600_000_000_000


@dataclass(frozen=True)
class StepRecord:
    meta_idx: int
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
        loss_boundary="none",
        context_splits=None,
        allow_empty=False,
    ):
        self.loss_boundary = loss_boundary
        self.target_split = str(split)
        self.context_splits = list(
            dict.fromkeys(str(x) for x in (context_splits or [split]))
        )
        if self.target_split not in self.context_splits:
            self.context_splits.append(self.target_split)
        self.sequence_len = int(sequence_len)
        self.step_spec = resolve_movement_timescale(timescale_key)
        self.output_hw = self.step_spec.output_hw
        self.study_ids = []
        self.meta = []
        self.windows = []
        self.prev_records = {}
        self.skipped = []
        self.study_supports = {}
        self.study_pixel_sizes_m = {}
        self.pixel_sizes_m = []

        for study_id in resolve_study_selection(studies):
            study = Study(study_id)
            step_time_s = self.step_spec.step_time_s
            step_time_ns = step_time_s * 1_000_000_000
            trajectories = load_trajectories_csv(study.trajectories_path)
            try:
                support = fit_interval_step_support(
                    trajectories.loc[trajectories[SET_COL] == "train"],
                    step_time_s=step_time_s,
                    gap_q=self.step_spec.gap_q,
                    step_q=self.step_spec.step_q,
                    max_step_q=self.step_spec.max_step_q,
                    step_multiplier=self.step_spec.step_multiplier,
                )
            except ValueError as exc:
                if "No valid interval step lengths computed" not in str(exc):
                    raise
                self.skipped.append((study_id, str(exc)))
                continue
            context_trajectories = trajectories.loc[
                trajectories[SET_COL].isin(self.context_splits)
            ].copy()
            prepared = prepare_interval_step_starts(
                context_trajectories,
                step_time_s=step_time_s,
                gap_q=self.step_spec.gap_q,
                gap_cutoffs=support.gap_cutoffs,
            )
            all_steps = select_step_starts_with_support(
                context_trajectories,
                step_time_s=step_time_s,
                gap_q=self.step_spec.gap_q,
                support=support,
            )
            pixel_size_m = (
                2.0 * support.max_step_length_m / (self.output_hw[1] - 1.0)
            )

            records_by_group = {}
            target_records = set()

            for split_key in self.context_splits:
                steps = all_steps.loc[
                    all_steps[SET_COL] == split_key
                ].reset_index(drop=True)
                if len(steps) == 0:
                    continue
                split_trajectories = trajectories.loc[
                    trajectories[SET_COL] == split_key
                ]
                taxon_by_point = split_trajectories.drop_duplicates(
                    POINT_ID_COL
                ).set_index(POINT_ID_COL)[TAXON_COL]
                steps["taxon_name"] = (
                    steps["point_id_start"]
                    .map(taxon_by_point)
                    .astype(str)
                    .str.strip()
                )
                missing_taxa = sorted(
                    set(steps["taxon_name"]) - set(taxonomy.by_input)
                )
                if missing_taxa:
                    raise KeyError(
                        f"taxonomy vocabulary missing taxa for {study_id}: "
                        f"{missing_taxa}"
                    )

                node_rows = [taxonomy.encode(name)[0] for name in steps["taxon_name"]]

                target_x_m, target_y_m = local_xy_m_from_lonlat(
                    steps["start_lon"].to_numpy(dtype=np.float64),
                    steps["start_lat"].to_numpy(dtype=np.float64),
                    steps["end_lon"].to_numpy(dtype=np.float64),
                    steps["end_lat"].to_numpy(dtype=np.float64),
                )
                target_rows = np.floor(
                    self.output_hw[0] / 2.0 - target_y_m / pixel_size_m
                ).astype(np.int64)
                target_cols = np.floor(
                    self.output_hw[1] / 2.0 + target_x_m / pixel_size_m
                ).astype(np.int64)
                target_xy_m = torch.from_numpy(
                    np.column_stack((target_x_m, target_y_m))
                )
                target_loc_rowmajor = torch.from_numpy(
                    target_rows * self.output_hw[1] + target_cols
                )
                meta_idx = len(self.meta)
                self.pixel_sizes_m.append(pixel_size_m)
                self.study_supports.setdefault(study_id, support)
                self.study_pixel_sizes_m.setdefault(study_id, pixel_size_m)
                metadata = {
                    **_incoming_movement_metadata(
                        prepared,
                        steps,
                        step_time_s=step_time_s,
                        max_step_length_m=support.max_step_length_m,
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
                    "step_length_m": torch.from_numpy(
                        steps["step_length_m"].to_numpy(copy=True)
                    ),
                    "pixel_size_m": pixel_size_m,
                    "taxon_name": steps["taxon_name"].tolist(),
                }
                self.meta.append(metadata)

                for row_idx, row in steps.iterrows():
                    record = StepRecord(
                        meta_idx=meta_idx,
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
        target_loc_rowmajor = torch.stack(
            [
                self.meta[record.meta_idx]["target_loc_rowmajor"][record.row_idx]
                for record in window
            ]
        )

        time = torch.zeros((n, 4), dtype=torch.float32)
        movement_features = torch.zeros((n, 5), dtype=torch.float32)
        next_location_features = torch.zeros((n, 3), dtype=torch.float32)
        step_duration_features = torch.zeros((n, 1), dtype=torch.float32)
        first_record = window[0]
        first_meta = self.meta[first_record.meta_idx]
        taxon_node_ids = first_meta["taxon_node_ids"][first_record.row_idx]
        individual_id = []
        taxon_name = []

        for t, record in enumerate(window):
            meta = self.meta[record.meta_idx]
            row_idx = int(record.row_idx)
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
                    math.log1p(float(meta["step_length_m"][row_idx])),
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
        final_meta = self.meta[final_record.meta_idx]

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
                [math.log(final_meta["pixel_size_m"])],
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
        }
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


@dataclass
class ContinuousStudyData:
    meta_idx: int
    study_id: str
    point_ids: np.ndarray
    timestamps_ns: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray
    individual_ids: np.ndarray
    taxon_names: np.ndarray
    taxon_node_ids: torch.Tensor
    time_features: torch.Tensor
    burst_ids: np.ndarray
    individual_starts: np.ndarray
    burst_starts: np.ndarray
    burst_ends: np.ndarray
    support_horizons: np.ndarray
    support_meters: np.ndarray

    def support(self, horizon_hours):
        """Interpolate the training-fitted spatial extent in log-log space."""
        return math.exp(
            np.interp(
                math.log(float(horizon_hours)),
                np.log(self.support_horizons),
                np.log(self.support_meters),
            )
        )


def _group_bounds(changes):
    starts = np.flatnonzero(changes)
    ends = np.r_[starts[1:], len(changes)]
    lengths = ends - starts
    return np.repeat(starts, lengths), np.repeat(ends, lengths)


def _load_continuous_study(
    study_id,
    *,
    meta_idx,
    split,
    taxonomy,
    support_horizons,
):
    step_spec = resolve_movement_timescale("1h")
    trajectories = load_trajectories_csv(Study(study_id).trajectories_path)
    fit_trajectories = trajectories.loc[trajectories[SET_COL] == "train"]
    gap_cutoffs = fit_interval_gap_cutoffs(
        fit_trajectories,
        gap_q=step_spec.gap_q,
    )

    fitted_horizons = []
    support_meters = []
    for horizon in support_horizons:
        try:
            support = fit_interval_step_length_cutoff_m(
                fit_trajectories,
                step_time_s=round(float(horizon) * 3600),
                gap_q=step_spec.gap_q,
                gap_cutoffs=gap_cutoffs,
                step_q=step_spec.step_q,
                max_step_q=step_spec.max_step_q,
                step_multiplier=step_spec.step_multiplier,
            )
        except ValueError as exc:
            if "No valid interval step lengths computed" not in str(exc):
                raise
            continue
        fitted_horizons.append(float(horizon))
        support_meters.append(float(support))
    if not support_meters:
        return None

    prepared = prepare_interval_step_starts(
        trajectories.loc[trajectories[SET_COL] == split].copy(),
        step_time_s=3600,
        gap_q=step_spec.gap_q,
        gap_cutoffs=gap_cutoffs,
    )
    if len(prepared) == 0:
        return None
    prepared = prepared.sort_values(
        [INDIVIDUAL_COL, TIME_COL, POINT_ID_COL]
    ).reset_index(drop=True)

    taxon_names = (
        prepared[TAXON_COL].astype(str).str.strip().to_numpy(copy=True)
    )
    missing_taxa = sorted(set(taxon_names) - set(taxonomy.by_input))
    if missing_taxa:
        raise KeyError(
            f"taxonomy vocabulary missing taxa for {study_id}: {missing_taxa}"
        )
    taxon_node_ids = torch.stack(
        [taxonomy.encode(name)[0] for name in taxon_names]
    )
    individual_ids = prepared[INDIVIDUAL_COL].astype(str).to_numpy(copy=True)
    burst_ids = prepared["burst_id"].to_numpy(dtype=np.int64, copy=True)
    individual_changes = np.r_[
        True, individual_ids[1:] != individual_ids[:-1]
    ]
    burst_changes = individual_changes | np.r_[
        True, burst_ids[1:] != burst_ids[:-1]
    ]
    individual_starts, _ = _group_bounds(individual_changes)
    burst_starts, burst_ends = _group_bounds(burst_changes)

    return ContinuousStudyData(
        meta_idx=meta_idx,
        study_id=study_id,
        point_ids=prepared[POINT_ID_COL].to_numpy(dtype=np.int64, copy=True),
        timestamps_ns=(
            prepared[TIME_COL]
            .to_numpy(dtype="datetime64[ns]", copy=False)
            .astype(np.int64, copy=True)
        ),
        latitudes=prepared[LAT_COL].to_numpy(dtype=np.float64, copy=True),
        longitudes=prepared[LON_COL].to_numpy(dtype=np.float64, copy=True),
        individual_ids=individual_ids,
        taxon_names=taxon_names,
        taxon_node_ids=taxon_node_ids,
        time_features=time_features(
            prepared[TIME_COL], prepared[LON_COL]
        ),
        burst_ids=burst_ids,
        individual_starts=individual_starts,
        burst_starts=burst_starts,
        burst_ends=burst_ends,
        support_horizons=np.asarray(fitted_horizons, dtype=np.float64),
        support_meters=np.asarray(support_meters, dtype=np.float64),
    )


def _nearest_index(times, start, end, target, predicate=None):
    if start >= end:
        return -1
    values = times[start:end]
    insert = start + int(np.searchsorted(values, target, side="left"))
    candidates = [
        index
        for index in (insert - 1, insert)
        if start <= index < end
        and (predicate is None or predicate(index))
    ]
    if not candidates:
        return -1
    return min(
        candidates,
        key=lambda index: (
            abs(int(times[index]) - int(target)),
            -int(times[index]),
            -index,
        ),
    )


def _future_index(source, start, horizon_ns):
    return _nearest_index(
        source.timestamps_ns,
        start + 1,
        int(source.burst_ends[start]),
        int(source.timestamps_ns[start]) + int(horizon_ns),
    )


def _past_index(source, start, horizon_ns):
    start_time = int(source.timestamps_ns[start])
    return _nearest_index(
        source.timestamps_ns,
        int(source.individual_starts[start]),
        start,
        start_time - int(horizon_ns),
        lambda index: int(source.timestamps_ns[index]) < start_time,
    )


def _distance_m(source, start, end):
    return float(
        geodesic_distance_m(
            source.latitudes[[start]],
            source.longitudes[[start]],
            source.latitudes[[end]],
            source.longitudes[[end]],
        )[0]
    )


def _scalar_bearing(function, source, start, end):
    return float(
        function(
            source.latitudes[[start]],
            source.longitudes[[start]],
            source.latitudes[[end]],
            source.longitudes[[end]],
        )[0]
    )


def _continuous_record(source, start, horizon_ns, support_m):
    if start <= int(source.burst_starts[start]):
        return None
    end = _future_index(source, start, horizon_ns)
    if end < 0:
        return None
    duration_ns = int(source.timestamps_ns[end] - source.timestamps_ns[start])
    if 2 * abs(duration_ns - horizon_ns) > horizon_ns:
        return None
    distance_m = _distance_m(source, start, end)
    incoming_bearing = _scalar_bearing(
        arrival_bearing_rad, source, start - 1, start
    )
    outgoing_bearing = _scalar_bearing(bearing_rad, source, start, end)
    if not (
        np.isfinite(distance_m)
        and 0.0 < distance_m <= support_m
        and np.isfinite(incoming_bearing)
        and np.isfinite(outgoing_bearing)
    ):
        return None
    return StepRecord(
        meta_idx=source.meta_idx,
        row_idx=int(start),
        point_id_start=int(source.point_ids[start]),
        point_id_end=int(source.point_ids[end]),
        timestamp_ns=int(source.timestamps_ns[start]),
        timestamp_end_ns=int(source.timestamps_ns[end]),
        burst_id=int(source.burst_ids[start]),
    )


def _records_ending_at(source, end, horizon_ns, support_m):
    end_time = int(source.timestamps_ns[end])
    burst_start = int(source.burst_starts[end])
    times = source.timestamps_ns[burst_start:end]
    lower = end_time - (3 * horizon_ns) // 2 - 1
    upper = end_time - horizon_ns // 2 + 1
    start = burst_start + int(np.searchsorted(times, lower, side="left"))
    stop = burst_start + int(np.searchsorted(times, upper, side="right"))
    records = []
    for row_idx in range(start, stop):
        record = _continuous_record(
            source, row_idx, horizon_ns, support_m
        )
        if (
            record is not None
            and record.point_id_end == int(source.point_ids[end])
            and record.timestamp_end_ns == end_time
        ):
            records.append(record)
    return records


def _continuous_predecessor(source, record, horizon_ns, support_m):
    exact = _records_ending_at(
        source, record.row_idx, horizon_ns, support_m
    )
    if exact:
        return _choose_record(exact, horizon_ns)

    individual_start = int(source.individual_starts[record.row_idx])
    individual_times = source.timestamps_ns[
        individual_start : record.row_idx
    ]
    position = record.row_idx - 1
    while position >= individual_start:
        end_time = int(source.timestamps_ns[position])
        left = individual_start + int(
            np.searchsorted(individual_times, end_time, side="left")
        )
        right = individual_start + int(
            np.searchsorted(individual_times, end_time, side="right")
        )
        if end_time < record.timestamp_ns:
            candidates = {
                candidate
                for end in range(left, right)
                for candidate in _records_ending_at(
                    source, end, horizon_ns, support_m
                )
            }
            if candidates:
                return _choose_record(candidates, horizon_ns)
        position = left - 1
    return None


def _continuous_item(
    source,
    window,
    *,
    horizon_ns,
    support_m,
    output_hw,
    loss_boundary,
):
    n = len(window)
    pixel_size_m = 2.0 * support_m / (output_hw[1] - 1.0)
    target_loc_rowmajor = torch.empty(n, dtype=torch.long)
    movement_features = torch.zeros((n, 5), dtype=torch.float32)
    next_location_features = torch.zeros((n, 3), dtype=torch.float32)
    step_duration_features = torch.empty((n, 1), dtype=torch.float32)
    individual_id = []
    taxon_name = []
    target_xy_m = None

    for timestep, record in enumerate(window):
        start = record.row_idx
        end = _future_index(source, start, horizon_ns)
        target_x_m, target_y_m = local_xy_m_from_lonlat(
            source.longitudes[[start]],
            source.latitudes[[start]],
            source.longitudes[[end]],
            source.latitudes[[end]],
        )
        x_m = float(target_x_m[0])
        y_m = float(target_y_m[0])
        row = math.floor(output_hw[0] / 2.0 - y_m / pixel_size_m)
        col = math.floor(output_hw[1] / 2.0 + x_m / pixel_size_m)
        target_loc_rowmajor[timestep] = row * output_hw[1] + col
        target_xy_m = torch.tensor([x_m, y_m], dtype=torch.float64)

        past = _past_index(source, start, horizon_ns)
        incoming_valid = False
        incoming_bearing = 0.0
        if past >= 0:
            incoming_duration_ns = int(
                source.timestamps_ns[start] - source.timestamps_ns[past]
            )
            movement_features[timestep, 4] = math.log(
                incoming_duration_ns / horizon_ns
            )
            previous_length_m = _distance_m(source, past, start)
            incoming_bearing = _scalar_bearing(
                arrival_bearing_rad, source, past, start
            )
            incoming_valid = (
                source.burst_ids[past] == source.burst_ids[start]
                and 2
                * abs(incoming_duration_ns - horizon_ns)
                <= horizon_ns
                and np.isfinite(previous_length_m)
                and 0.0 < previous_length_m <= support_m
                and np.isfinite(incoming_bearing)
            )
            if incoming_valid:
                movement_features[timestep, :4] = torch.tensor(
                    [
                        math.sin(incoming_bearing),
                        math.cos(incoming_bearing),
                        math.log1p(previous_length_m),
                        1.0,
                    ]
                )

        distance_m = _distance_m(source, start, end)
        outgoing_bearing = _scalar_bearing(
            bearing_rad, source, start, end
        )
        turn_angle = (
            outgoing_bearing - incoming_bearing + math.pi
        ) % (2.0 * math.pi) - math.pi
        next_location_features[timestep] = torch.tensor(
            [
                math.log1p(distance_m),
                math.sin(turn_angle) if incoming_valid else 0.0,
                math.cos(turn_angle) if incoming_valid else 0.0,
            ]
        )
        step_duration_features[timestep, 0] = math.log(
            (record.timestamp_end_ns - record.timestamp_ns) / horizon_ns
        )
        individual_id.append(str(source.individual_ids[start]))
        taxon_name.append(str(source.taxon_names[start]))

    first = window[0].row_idx
    return {
        "target_loc_rowmajor": target_loc_rowmajor,
        "target_xy_m": target_xy_m,
        "real_mask": torch.ones(n, dtype=torch.bool),
        "loss_boundary_mask": loss_boundary_mask(
            window, loss_boundary
        ),
        "time_features": source.time_features[
            [record.row_idx for record in window]
        ],
        "next_location_features": next_location_features,
        "movement_features": movement_features,
        "step_duration_features": step_duration_features,
        "scale_features": torch.tensor(
            [math.log(pixel_size_m)], dtype=torch.float32
        ),
        "horizon_features": torch.tensor(
            [math.log(horizon_ns / HOUR_NS)], dtype=torch.float32
        ),
        "point_id_start": torch.tensor(
            window[-1].point_id_start, dtype=torch.long
        ),
        "taxon_node_ids": source.taxon_node_ids[first],
        "study_id": source.study_id,
        "individual_id": individual_id,
        "taxon_name": taxon_name,
    }


class LazyContinuousBatchDataset(Dataset):
    """Build deterministic batches lazily at one continuous horizon per step."""

    def __init__(
        self,
        *,
        studies,
        split,
        taxonomy,
        support_horizons,
        batch_size,
        sequence_len,
        horizon_min_hours,
        horizon_max_hours,
        horizon_power,
        max_steps,
        seed,
        loss_boundary,
    ):
        self.output_hw = resolve_movement_timescale("1h").output_hw
        self.sources = []
        self.skipped = []
        for study_id in resolve_study_selection(studies):
            source = _load_continuous_study(
                study_id,
                meta_idx=len(self.sources),
                split=split,
                taxonomy=taxonomy,
                support_horizons=support_horizons,
            )
            if source is None:
                self.skipped.append(study_id)
            else:
                self.sources.append(source)
        if not self.sources:
            raise ValueError(
                f"No continuous sequence sources found for studies={studies!r}"
            )
        self.study_ids = [source.study_id for source in self.sources]
        self.cumulative_candidates = np.cumsum(
            [len(source.point_ids) for source in self.sources]
        )
        self.num_candidates = int(self.cumulative_candidates[-1])
        self.pixel_sizes_m = [
            2.0 * support / (self.output_hw[1] - 1.0)
            for source in self.sources
            for support in source.support_meters
        ]
        self.configure(
            batch_size=batch_size,
            sequence_len=sequence_len,
            horizon_min_hours=horizon_min_hours,
            horizon_max_hours=horizon_max_hours,
            horizon_power=horizon_power,
            max_steps=max_steps,
            seed=seed,
            loss_boundary=loss_boundary,
        )

    def configure(
        self,
        *,
        batch_size,
        sequence_len,
        horizon_min_hours,
        horizon_max_hours,
        horizon_power,
        max_steps,
        seed,
        loss_boundary,
    ):
        self.batch_size = int(batch_size)
        self.sequence_len = int(sequence_len)
        self.horizon_min_hours = float(horizon_min_hours)
        self.horizon_max_hours = float(horizon_max_hours)
        self.horizon_power = float(horizon_power)
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.loss_boundary = str(loss_boundary)

    def __len__(self):
        return self.max_steps

    def __getitem__(self, global_step):
        rng = random.Random(f"{self.seed}:{int(global_step)}")
        horizon_hours = power_law_horizon(
            rng.random(),
            self.horizon_min_hours,
            self.horizon_max_hours,
            self.horizon_power,
        )
        horizon_ns = round(horizon_hours * HOUR_NS)
        horizon_hours = horizon_ns / HOUR_NS
        sequence_len = continuous_sequence_length(horizon_hours)

        items = []
        selected = set()
        while len(items) < self.batch_size:
            candidate = rng.randrange(self.num_candidates)
            source_index = bisect_right(
                self.cumulative_candidates, candidate
            )
            offset = (
                0
                if source_index == 0
                else int(self.cumulative_candidates[source_index - 1])
            )
            row_idx = candidate - offset
            key = (source_index, row_idx)
            if key in selected:
                continue
            source = self.sources[source_index]
            support_m = source.support(horizon_hours)
            record = _continuous_record(
                source, row_idx, horizon_ns, support_m
            )
            if record is None:
                continue
            selected.add(key)

            window = []
            while record is not None and len(window) < sequence_len:
                window.append(record)
                record = _continuous_predecessor(
                    source, record, horizon_ns, support_m
                )
            window.reverse()
            items.append(
                _continuous_item(
                    source,
                    window,
                    horizon_ns=horizon_ns,
                    support_m=support_m,
                    output_hw=self.output_hw,
                    loss_boundary=self.loss_boundary,
                )
            )

        batch = collate_step_sequences(items)
        batch["horizon_hours"] = horizon_hours
        batch["sequence_length"] = sequence_len
        return batch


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
        for study_id, required_keys in origins_by_study.items():
            trajectories = trajectories_by_study[study_id]
            support = dataset.study_supports.get(study_id)
            if support is None:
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
            max_step_length_m = support.max_step_length_m
            pixel_size_m = dataset.study_pixel_sizes_m[study_id]
            step_time_s = dataset.step_spec.step_time_s
            gap_q = dataset.step_spec.gap_q
            prepared = prepare_interval_step_starts(
                trajectories.loc[
                    trajectories[SET_COL].isin(dataset.context_splits)
                ].copy(),
                step_time_s=step_time_s,
                gap_q=gap_q,
                gap_cutoffs=support.gap_cutoffs,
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
        self.pixel_sizes_m = [
            pixel_size_m
            for dataset in self.datasets.values()
            for pixel_size_m in dataset.pixel_sizes_m
        ]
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
                    dataset.meta[first.meta_idx]["step_time_ns"]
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
        meta = dataset.meta[record.meta_idx]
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
        reference_meta = self.reference.meta[endpoint.meta_idx]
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


def load_continuous_dataset(args, taxonomy):
    support_horizons = [
        float(horizon) for horizon in args.continuous_support_horizons
    ]
    runtime = {
        "batch_size": args.batch_size,
        "sequence_len": args.sequence_len,
        "horizon_min_hours": args.continuous_horizon_min_hours,
        "horizon_max_hours": args.continuous_horizon_max_hours,
        "horizon_power": args.continuous_horizon_power,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "loss_boundary": args.loss_boundary,
    }
    cache_path = None
    if args.dataset_cache_dir is not None:
        payload = {
            "version": CONTINUOUS_DATASET_CACHE_VERSION,
            "studies": list(resolve_study_selection(args.studies)),
            "split": args.train_split,
            "support_horizons": support_horizons,
            "output_hw": list(resolve_movement_timescale("1h").output_hw),
            "geometry": LOCAL_GEOMETRY,
            "taxonomy_sha256": taxonomy.csv_sha256,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        cache_path = (
            Path(args.dataset_cache_dir) / f"continuous-{digest}.pt"
        )
        if cache_path.exists():
            print(f"loading continuous dataset cache: {cache_path}")
            dataset = torch.load(cache_path, weights_only=False)
            dataset.configure(**runtime)
            return dataset

    dataset = LazyContinuousBatchDataset(
        studies=args.studies,
        split=args.train_split,
        taxonomy=taxonomy,
        support_horizons=support_horizons,
        **runtime,
    )
    if cache_path is not None:
        atomic_torch_save(cache_path, dataset)
        print(f"saved continuous dataset cache: {cache_path}")
    return dataset


def load_dataset(args, taxonomy, split, context_splits, *, allow_empty=False):
    context_splits = list(context_splits)
    step_spec = resolve_movement_timescale(args.timescale)
    loss_boundary = args.loss_boundary
    cache_path = None
    if args.dataset_cache_dir is not None:
        payload = {
            "version": DATASET_CACHE_VERSION,
            "loss_boundary": loss_boundary,
            "allow_empty": allow_empty,
            "studies": list(resolve_study_selection(args.studies)),
            "timescale": args.timescale,
            "split": split,
            "context_splits": context_splits,
            "sequence_len": args.sequence_len,
            "output_hw": list(step_spec.output_hw),
            "geometry": LOCAL_GEOMETRY,
            "taxonomy_sha256": taxonomy.csv_sha256,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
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
