from bisect import bisect_left, bisect_right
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
    load_trajectories_csv,
    prepare_interval_step_starts,
)

from steppy.defaults import MOVEBENCH_DATA_ROOT
from steppy.timescales import (
    continuous_sequence_length,
    power_law_horizon,
    resolve_movement_timescale,
)
from steppy.training import atomic_torch_save

os.environ.setdefault("MOVEBENCH_DATA_ROOT", MOVEBENCH_DATA_ROOT)


TAXON_COL = "individual-taxon-canonical-name"

DATASET_CACHE_VERSION = 18
TRAINING_DATASET_CACHE_VERSION = 2
HOUR_NS = 3_600_000_000_000


def resolve_training_csvs(directory):
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError(f"training csv directory not found: {root}")
    csvs = sorted(root.glob("*.csv"))
    if not csvs:
        raise ValueError(f"no training csvs found in: {root}")
    return {csv.stem: csv.resolve() for csv in csvs}


def _source_study_ids(studies, trajectory_paths):
    return (
        list(trajectory_paths)
        if trajectory_paths is not None
        else resolve_study_selection(studies)
    )


def _load_trajectories_csv(study_id, *, split, trajectory_paths=None):
    if trajectory_paths is None:
        return load_trajectories_csv(Study(study_id).trajectories_path)

    path = trajectory_paths[study_id]
    required = (TIME_COL, LAT_COL, LON_COL, INDIVIDUAL_COL, TAXON_COL)
    columns = pd.read_csv(path, nrows=0).columns
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"training csv missing columns {missing}: {path}")
    trajectories = load_trajectories_csv(path)
    trajectories = trajectories.dropna(subset=required).copy()
    trajectories[SET_COL] = str(split)
    trajectories = trajectories.sort_values(
        [INDIVIDUAL_COL, TIME_COL], kind="stable"
    ).reset_index(drop=True)
    trajectories[POINT_ID_COL] = np.arange(
        len(trajectories), dtype=np.int64
    )
    return trajectories


def _trajectory_paths_identity(trajectory_paths):
    return [
        (
            study_id,
            str(path),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for study_id, path in sorted(trajectory_paths.items())
    ]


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
    target_rows: np.ndarray | None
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
    context_splits=None,
    trajectory_paths=None,
):
    step_spec = resolve_movement_timescale("1h")
    trajectories = _load_trajectories_csv(
        study_id,
        split=split,
        trajectory_paths=trajectory_paths,
    )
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

    enumerate_targets = context_splits is not None
    context_splits = tuple(
        dict.fromkeys(str(value) for value in (context_splits or [split]))
    )
    if str(split) not in context_splits:
        context_splits += (str(split),)
    prepared = prepare_interval_step_starts(
        trajectories.loc[trajectories[SET_COL].isin(context_splits)].copy(),
        step_time_s=3600,
        gap_q=step_spec.gap_q,
        gap_cutoffs=gap_cutoffs,
    )
    if len(prepared) == 0:
        return None
    prepared = prepared.sort_values(
        [INDIVIDUAL_COL, TIME_COL, POINT_ID_COL]
    ).reset_index(drop=True)
    target_rows = (
        np.flatnonzero(prepared[SET_COL].astype(str).to_numpy() == str(split))
        if enumerate_targets
        else None
    )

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
        target_rows=target_rows,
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
    rows = range(start, stop)

    def future_index(row_idx):
        return _future_index(source, row_idx, horizon_ns)

    first = bisect_left(rows, end, key=future_index)
    last = bisect_right(rows, end, key=future_index)
    records = []
    for row_idx in rows[first:last]:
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


class EvaluationSequenceDataset(Dataset):
    """Enumerate fixed-horizon targets over the shared sequence kernel."""

    def __init__(
        self,
        *,
        studies,
        timescale_key,
        split,
        sequence_len,
        taxonomy,
        loss_boundary="none",
        context_splits=None,
        allow_empty=False,
        trajectory_paths=None,
    ):
        self.sequence_len = int(sequence_len)
        self.loss_boundary = str(loss_boundary)
        self.step_spec = resolve_movement_timescale(timescale_key)
        self.output_hw = self.step_spec.output_hw
        self.horizon_ns = self.step_spec.step_time_s * 1_000_000_000
        self.horizon_hours = self.horizon_ns / HOUR_NS
        self.sources = []
        self.windows = []
        self.skipped = []
        self.pixel_sizes_m = []
        context_splits = context_splits or [split]

        for study_id in _source_study_ids(studies, trajectory_paths):
            source = _load_continuous_study(
                study_id,
                meta_idx=len(self.sources),
                split=split,
                context_splits=context_splits,
                taxonomy=taxonomy,
                support_horizons=(self.horizon_hours,),
                trajectory_paths=trajectory_paths,
            )
            if source is None:
                self.skipped.append(study_id)
                continue
            support_m = source.support(self.horizon_hours)
            windows = [
                record
                for row_idx in source.target_rows
                if (
                    record := _continuous_record(
                        source, row_idx, self.horizon_ns, support_m
                    )
                )
                is not None
            ]
            if not windows:
                self.skipped.append(study_id)
                continue
            self.sources.append(source)
            self.windows.extend(windows)
            self.pixel_sizes_m.append(
                2.0 * support_m / (self.output_hw[1] - 1.0)
            )

        if not self.windows and not allow_empty:
            raise ValueError(
                f"No {split!r} sequence windows found for studies={studies!r}"
            )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        record = self.windows[int(index)]
        source = self.sources[record.meta_idx]
        support_m = source.support(self.horizon_hours)
        window = []
        while record is not None and len(window) < self.sequence_len:
            window.append(record)
            record = _continuous_predecessor(
                source, record, self.horizon_ns, support_m
            )
        window.reverse()
        return _continuous_item(
            source,
            window,
            horizon_ns=self.horizon_ns,
            support_m=support_m,
            output_hw=self.output_hw,
            loss_boundary=self.loss_boundary,
        )


class LazyBatchDataset(Dataset):
    """Build deterministic training batches lazily."""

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
        study_sampling_alpha,
        max_steps,
        seed,
        loss_boundary,
        fixed_horizon_hours=None,
        trajectory_paths=None,
    ):
        self.output_hw = resolve_movement_timescale("1h").output_hw
        self.sources = []
        self.skipped = []
        for study_id in _source_study_ids(studies, trajectory_paths):
            source = _load_continuous_study(
                study_id,
                meta_idx=len(self.sources),
                split=split,
                taxonomy=taxonomy,
                support_horizons=support_horizons,
                trajectory_paths=trajectory_paths,
            )
            if source is None:
                self.skipped.append(study_id)
            else:
                self.sources.append(source)
        if not self.sources:
            raise ValueError(
                f"No sequence sources found for studies={studies!r}"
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
            study_sampling_alpha=study_sampling_alpha,
            max_steps=max_steps,
            seed=seed,
            loss_boundary=loss_boundary,
            fixed_horizon_hours=fixed_horizon_hours,
        )

    def configure(
        self,
        *,
        batch_size,
        sequence_len,
        horizon_min_hours,
        horizon_max_hours,
        horizon_power,
        study_sampling_alpha,
        max_steps,
        seed,
        loss_boundary,
        fixed_horizon_hours=None,
    ):
        self.batch_size = int(batch_size)
        self.sequence_len = int(sequence_len)
        self.horizon_min_hours = float(horizon_min_hours)
        self.horizon_max_hours = float(horizon_max_hours)
        self.horizon_power = float(horizon_power)
        self.study_sampling_alpha = float(study_sampling_alpha)
        self.study_candidate_counts = np.diff(
            np.r_[0, self.cumulative_candidates]
        )
        self.cumulative_study_weights = np.cumsum(
            self.study_candidate_counts.astype(np.float64)
            ** self.study_sampling_alpha
        )
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.loss_boundary = str(loss_boundary)
        self.fixed_horizon_hours = (
            None if fixed_horizon_hours is None else float(fixed_horizon_hours)
        )

    def __len__(self):
        return self.max_steps

    def __getitem__(self, global_step):
        rng = random.Random(f"{self.seed}:{int(global_step)}")
        if self.fixed_horizon_hours is None:
            horizon_hours = power_law_horizon(
                rng.random(),
                self.horizon_min_hours,
                self.horizon_max_hours,
                self.horizon_power,
            )
            sequence_len = continuous_sequence_length(horizon_hours)
        else:
            horizon_hours = self.fixed_horizon_hours
            sequence_len = self.sequence_len
        horizon_ns = round(horizon_hours * HOUR_NS)
        horizon_hours = horizon_ns / HOUR_NS

        items = []
        selected = set()
        while len(items) < self.batch_size:
            if self.study_sampling_alpha == 1.0:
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
            else:
                source_index = bisect_right(
                    self.cumulative_study_weights,
                    rng.random() * self.cumulative_study_weights[-1],
                )
                row_idx = rng.randrange(
                    int(self.study_candidate_counts[source_index])
                )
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


def load_training_dataset(args, taxonomy, *, trajectory_paths=None):
    if args.loss_boundary == "fanout":
        raise ValueError("fanout loss boundaries are unavailable with lazy batching")
    support_horizons = [
        float(horizon) for horizon in args.continuous_support_horizons
    ]
    runtime = {
        "batch_size": args.batch_size,
        "sequence_len": args.sequence_len,
        "horizon_min_hours": args.continuous_horizon_min_hours,
        "horizon_max_hours": args.continuous_horizon_max_hours,
        "horizon_power": args.continuous_horizon_power,
        "study_sampling_alpha": args.study_sampling_alpha,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "loss_boundary": args.loss_boundary,
        "fixed_horizon_hours": getattr(args, "fixed_horizon_hours", None),
    }
    cache_path = None
    if args.dataset_cache_dir is not None:
        payload = {
            "version": TRAINING_DATASET_CACHE_VERSION,
            "studies": _source_study_ids(args.studies, trajectory_paths),
            "split": args.train_split,
            "support_horizons": support_horizons,
            "output_hw": list(resolve_movement_timescale("1h").output_hw),
            "geometry": LOCAL_GEOMETRY,
            "taxonomy_sha256": taxonomy.csv_sha256,
        }
        if trajectory_paths is not None:
            payload["trajectory_paths"] = _trajectory_paths_identity(
                trajectory_paths
            )
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        cache_path = Path(args.dataset_cache_dir) / f"training-{digest}.pt"
        if cache_path.exists():
            print(f"loading training dataset cache: {cache_path}")
            dataset = torch.load(cache_path, weights_only=False)
            dataset.configure(**runtime)
            return dataset

    dataset = LazyBatchDataset(
        studies=args.studies,
        split=args.train_split,
        taxonomy=taxonomy,
        support_horizons=support_horizons,
        trajectory_paths=trajectory_paths,
        **runtime,
    )
    if cache_path is not None:
        atomic_torch_save(cache_path, dataset)
        print(f"saved training dataset cache: {cache_path}")
    return dataset


def load_evaluation_dataset(
    args,
    taxonomy,
    split,
    context_splits,
    *,
    allow_empty=False,
    trajectory_paths=None,
):
    context_splits = list(context_splits)
    step_spec = resolve_movement_timescale(args.timescale)
    loss_boundary = args.loss_boundary
    cache_path = None
    if args.dataset_cache_dir is not None:
        payload = {
            "version": DATASET_CACHE_VERSION,
            "loss_boundary": loss_boundary,
            "allow_empty": allow_empty,
            "studies": _source_study_ids(args.studies, trajectory_paths),
            "timescale": args.timescale,
            "split": split,
            "context_splits": context_splits,
            "sequence_len": args.sequence_len,
            "output_hw": list(step_spec.output_hw),
            "geometry": LOCAL_GEOMETRY,
            "taxonomy_sha256": taxonomy.csv_sha256,
        }
        if trajectory_paths is not None:
            payload["trajectory_paths"] = _trajectory_paths_identity(
                trajectory_paths
            )
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        cache_path = Path(args.dataset_cache_dir) / f"{digest}.pt"
        if cache_path.exists():
            print(f"loading dataset cache: {cache_path}")
            return torch.load(cache_path, weights_only=False)

    dataset = EvaluationSequenceDataset(
        studies=args.studies,
        timescale_key=args.timescale,
        split=split,
        context_splits=context_splits,
        sequence_len=args.sequence_len,
        taxonomy=taxonomy,
        loss_boundary=loss_boundary,
        allow_empty=allow_empty,
        trajectory_paths=trajectory_paths,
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
