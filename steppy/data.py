from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import math
import random

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from movebench.geometry import geodesic_distance_m, local_xy_m_from_lonlat
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    TIME_COL,
    arrival_bearing_rad,
    bearing_rad,
)

from steppy.compiled_data import CompiledDataset
from steppy.timescales import (
    continuous_sequence_length,
    power_law_horizon,
    resolve_movement_timescale,
)

TAXON_COL = "individual-taxon-canonical-name"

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
        burst_id=int(source.burst_starts[start]),
    )


def _best_record_ending_at(source, end, horizon_ns, support_m):
    """Return the best valid predecessor ending at this row."""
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
    start, stop = start + first, start + last
    target = end_time - horizon_ns
    times = source.timestamps_ns
    right = start + int(
        np.searchsorted(times[start:stop], target, side="left")
    )
    left_stop = right

    # Prefer closest duration, then later start, then smaller point ID.
    # Compiled rows are sorted by timestamp and point ID.
    while left_stop > start or right < stop:
        if right < stop and (
            left_stop == start
            or int(times[right]) - target
            <= target - int(times[left_stop - 1])
        ):
            candidates = range(right, right + 1)
            right += 1
        else:
            # Visit equal timestamps in ascending point-ID order.
            left = start + int(
                np.searchsorted(
                    times[start:left_stop],
                    times[left_stop - 1],
                    side="left",
                )
            )
            candidates = range(left, left_stop)
            left_stop = left

        for row_idx in candidates:
            record = _continuous_record(
                source, row_idx, horizon_ns, support_m
            )
            if record is not None:
                return record
    return None


def _continuous_predecessor(source, record, horizon_ns, support_m):
    exact = _best_record_ending_at(
        source, record.row_idx, horizon_ns, support_m
    )
    if exact is not None:
        return exact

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
                if (
                    candidate := _best_record_ending_at(
                        source, end, horizon_ns, support_m
                    )
                ) is not None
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
    spatial_positions=False,
):
    n = len(window)
    pixel_size_m = 2.0 * support_m / (output_hw[1] - 1.0)
    target_loc_rowmajor = torch.empty(n, dtype=torch.long)
    target_movement_features = torch.empty((n, 3), dtype=torch.float32)
    movement_features = torch.zeros((n, 5), dtype=torch.float32)
    next_location_features = torch.zeros((n, 3), dtype=torch.float32)
    step_duration_features = torch.empty((n, 1), dtype=torch.float32)
    individual_id = []
    taxon_name = []
    target_xy_m = None

    starts = np.fromiter(
        (record.row_idx for record in window), dtype=np.int64, count=n
    )
    ends = np.fromiter(
        (_future_index(source, int(start), horizon_ns) for start in starts),
        dtype=np.int64,
        count=n,
    )
    target_x_m, target_y_m = local_xy_m_from_lonlat(
        source.longitudes[starts],
        source.latitudes[starts],
        source.longitudes[ends],
        source.latitudes[ends],
    )
    distances_m = geodesic_distance_m(
        source.latitudes[starts],
        source.longitudes[starts],
        source.latitudes[ends],
        source.longitudes[ends],
    )
    outgoing_bearings = bearing_rad(
        source.latitudes[starts],
        source.longitudes[starts],
        source.latitudes[ends],
        source.longitudes[ends],
    )
    pasts = np.fromiter(
        (_past_index(source, int(start), horizon_ns) for start in starts),
        dtype=np.int64,
        count=n,
    )
    previous_lengths_m = np.zeros(n, dtype=np.float64)
    incoming_bearings = np.zeros(n, dtype=np.float64)
    has_past = pasts >= 0
    if has_past.any():
        past_rows = pasts[has_past]
        start_rows = starts[has_past]
        previous_lengths_m[has_past] = geodesic_distance_m(
            source.latitudes[past_rows],
            source.longitudes[past_rows],
            source.latitudes[start_rows],
            source.longitudes[start_rows],
        )
        incoming_bearings[has_past] = arrival_bearing_rad(
            source.latitudes[past_rows],
            source.longitudes[past_rows],
            source.latitudes[start_rows],
            source.longitudes[start_rows],
        )

    for timestep, record in enumerate(window):
        start = int(starts[timestep])
        x_m = float(target_x_m[timestep])
        y_m = float(target_y_m[timestep])
        row = math.floor(output_hw[0] / 2.0 - y_m / pixel_size_m)
        col = math.floor(output_hw[1] / 2.0 + x_m / pixel_size_m)
        target_loc_rowmajor[timestep] = row * output_hw[1] + col
        target_xy_m = torch.tensor([x_m, y_m], dtype=torch.float64)

        past = int(pasts[timestep])
        incoming_valid = False
        incoming_bearing = 0.0
        if past >= 0:
            incoming_duration_ns = int(
                source.timestamps_ns[start] - source.timestamps_ns[past]
            )
            movement_features[timestep, 4] = math.log(
                incoming_duration_ns / horizon_ns
            )
            previous_length_m = float(previous_lengths_m[timestep])
            incoming_bearing = float(incoming_bearings[timestep])
            incoming_valid = (
                source.burst_starts[past] == source.burst_starts[start]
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

        distance_m = float(distances_m[timestep])
        outgoing_bearing = float(outgoing_bearings[timestep])
        target_movement_features[timestep] = torch.tensor(
            [
                math.log1p(distance_m),
                math.sin(outgoing_bearing),
                math.cos(outgoing_bearing),
            ]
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
        individual_id.append(source.individual_id(start))
        taxon_name.append(source.taxon_name(start))

    first = window[0].row_idx
    item = {
        "target_loc_rowmajor": target_loc_rowmajor,
        "target_movement_features": target_movement_features,
        "target_xy_m": target_xy_m,
        "real_mask": torch.ones(n, dtype=torch.bool),
        "time_features": source.time_features_for(
            [record.row_idx for record in window]
        ),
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
        "taxon_node_ids": source.taxonomy_nodes(first),
        "study_id": source.study_id,
        "individual_id": individual_id,
        "taxon_name": taxon_name,
    }
    if spatial_positions:
        rows = np.stack((starts, ends), axis=-1)
        item["step_lonlat"] = np.stack(
            (source.longitudes[rows], source.latitudes[rows]), axis=-1
        )
    return item


class EvaluationSequenceDataset(Dataset):
    """Enumerate fixed-horizon targets over the shared sequence kernel."""

    def __init__(
        self,
        *,
        sequence_len,
        timescale_key,
        sources,
        target_rows,
        allow_empty=False,
        spatial_positions=False,
    ):
        self.spatial_positions = spatial_positions
        self.sequence_len = int(sequence_len)
        self.step_spec = resolve_movement_timescale(timescale_key)
        self.output_hw = self.step_spec.output_hw
        self.horizon_ns = self.step_spec.step_time_s * 1_000_000_000
        self.horizon_hours = self.horizon_ns / HOUR_NS
        self.sources = list(sources)
        self._record_cache = OrderedDict()
        self.target_rows = list(target_rows)
        self.study_ids = [source.study_id for source in self.sources]
        self.cumulative_target_rows = np.cumsum(
            [len(rows) for rows in self.target_rows], dtype=np.int64
        )
        self.pixel_sizes_m = [
            2.0 * source.support(self.horizon_hours) / (self.output_hw[1] - 1.0)
            for source in self.sources
        ]
        if not self.sources and not allow_empty:
            raise ValueError("No sequence windows found")

    def __len__(self):
        return int(self.cumulative_target_rows[-1]) if self.target_rows else 0

    def _source_and_row(self, index):
        index = int(index)
        source_idx = bisect_right(self.cumulative_target_rows, index)
        offset = (
            0
            if source_idx == 0
            else int(self.cumulative_target_rows[source_idx - 1])
        )
        row_idx = int(self.target_rows[source_idx][index - offset])
        return source_idx, row_idx

    def record(self, index):
        source_idx, row_idx = self._source_and_row(index)
        source = self.sources[source_idx]
        support_m = source.support(self.horizon_hours)
        record = _continuous_record(source, row_idx, self.horizon_ns, support_m)
        assert record is not None
        return record

    def identity(self, index):
        source_idx, row_idx = self._source_and_row(index)
        source = self.sources[source_idx]
        return source.study_id, int(source.point_ids[row_idx])

    def __getitem__(self, index):
        record = self.record(index)
        source = self.sources[record.meta_idx]
        support_m = source.support(self.horizon_hours)
        items = []
        while record is not None and len(items) < self.sequence_len:
            key = record.meta_idx, record.row_idx
            cached = self._record_cache.get(key)
            if cached is None:
                predecessor = _continuous_predecessor(
                    source, record, self.horizon_ns, support_m
                )
                item = _continuous_item(
                    source,
                    [record],
                    horizon_ns=self.horizon_ns,
                    support_m=support_m,
                    output_hw=self.output_hw,
                    spatial_positions=self.spatial_positions,
                )
                cached = predecessor, item
                self._record_cache[key] = cached
                if len(self._record_cache) > 1024:
                    self._record_cache.popitem(last=False)
            else:
                self._record_cache.move_to_end(key)
            predecessor, item = cached
            items.append(item)
            record = predecessor
        items.reverse()
        item = {
            "target_loc_rowmajor": torch.cat(
                [item["target_loc_rowmajor"] for item in items]
            ),
            "target_movement_features": torch.cat(
                [item["target_movement_features"] for item in items]
            ),
            "target_xy_m": items[-1]["target_xy_m"].clone(),
            "real_mask": torch.cat([item["real_mask"] for item in items]),
            "time_features": torch.cat([item["time_features"] for item in items]),
            "next_location_features": torch.cat(
                [item["next_location_features"] for item in items]
            ),
            "movement_features": torch.cat(
                [item["movement_features"] for item in items]
            ),
            "step_duration_features": torch.cat(
                [item["step_duration_features"] for item in items]
            ),
            "scale_features": items[-1]["scale_features"].clone(),
            "horizon_features": items[-1]["horizon_features"].clone(),
            "point_id_start": items[-1]["point_id_start"].clone(),
            "taxon_node_ids": items[0]["taxon_node_ids"],
            "study_id": source.study_id,
            "individual_id": [item["individual_id"][0] for item in items],
            "taxon_name": [item["taxon_name"][0] for item in items],
        }
        if self.spatial_positions:
            item["step_lonlat"] = np.concatenate(
                [entry["step_lonlat"] for entry in items]
            )
        return item


class LazyBatchDataset(Dataset):
    """Build deterministic training batches lazily."""

    def __init__(
        self,
        *,
        sources,
        batch_size,
        sequence_len,
        horizon_min_hours,
        horizon_max_hours,
        horizon_power,
        study_sampling_alpha,
        max_steps,
        seed,
        fixed_horizon_hours=None,
        spatial_positions=False,
    ):
        self.output_hw = resolve_movement_timescale("1h").output_hw
        self.sources = list(sources)
        self.skipped = []
        if not self.sources:
            raise ValueError("No sequence sources found")
        self.study_ids = [source.study_id for source in self.sources]
        self.cumulative_candidates = np.cumsum(
            [len(source.point_ids) for source in self.sources]
        )
        self.num_candidates = int(self.cumulative_candidates[-1])
        fixed_support = (
            None if fixed_horizon_hours is None else float(fixed_horizon_hours)
        )
        self.pixel_sizes_m = [
            2.0 * support / (self.output_hw[1] - 1.0)
            for source in self.sources
            for support in (
                source.support_meters
                if fixed_support is None
                else (source.support(fixed_support),)
            )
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
            fixed_horizon_hours=fixed_support,
            spatial_positions=spatial_positions,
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
        fixed_horizon_hours=None,
        spatial_positions=False,
    ):
        self.spatial_positions = spatial_positions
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
            source_index = bisect_right(
                self.cumulative_study_weights,
                rng.random() * self.cumulative_study_weights[-1],
            )
            row_idx = rng.randrange(int(self.study_candidate_counts[source_index]))
            key = (source_index, row_idx)
            if key in selected:
                continue
            source = self.sources[source_index]
            support_m = source.support(horizon_hours)
            record = _continuous_record(source, row_idx, horizon_ns, support_m)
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
                    spatial_positions=self.spatial_positions,
                )
            )

        batch = collate_step_sequences(items)
        batch["horizon_hours"] = horizon_hours
        batch["sequence_length"] = sequence_len
        return batch


def load_training_dataset(args, taxonomy):
    compiled = CompiledDataset(args.train_dataset, taxonomy)
    if compiled.manifest.kind != "training":
        raise ValueError("--train-dataset must reference a training artifact")
    expected = getattr(args, "train_dataset_sha256", None)
    if expected is not None and compiled.manifest.manifest_sha256 != expected:
        raise ValueError("train_dataset manifest hash changed")
    sources = []
    fixed_horizon_hours = getattr(args, "fixed_horizon_hours", None)
    if fixed_horizon_hours is not None:
        fixed_horizon_hours = float(fixed_horizon_hours)
    compiled_horizons = tuple(
        float(value)
        for value in compiled.manifest.compiler_config["support_horizons"]
    )
    requested_horizons = tuple(
        sorted(
            {
                float(value)
                for value in getattr(
                    args, "continuous_support_horizons", compiled_horizons
                )
            }
        )
    )
    if fixed_horizon_hours is not None:
        if fixed_horizon_hours not in compiled_horizons:
            raise ValueError("training dataset was not compiled for the fixed horizon")
    elif requested_horizons != compiled_horizons:
        raise ValueError("training dataset support horizons do not match the run")
    for study_id in compiled.manifest.select_studies(args.studies):
        source = compiled.study(study_id, meta_idx=len(sources))
        if not len(source.support_horizons) or (
            fixed_horizon_hours is not None
            and not source.has_support(fixed_horizon_hours)
        ):
            continue
        sources.append(source)
    if not sources:
        raise ValueError(f"No sequence sources found for studies={args.studies!r}")
    return LazyBatchDataset(
        sources=sources,
        batch_size=args.batch_size,
        sequence_len=args.sequence_len,
        horizon_min_hours=args.continuous_horizon_min_hours,
        horizon_max_hours=args.continuous_horizon_max_hours,
        horizon_power=args.continuous_horizon_power,
        study_sampling_alpha=args.study_sampling_alpha,
        max_steps=args.max_steps,
        seed=args.seed,
        fixed_horizon_hours=fixed_horizon_hours,
        spatial_positions=getattr(args, "spatial_position_encoding", "none") != "none",
    )


def load_evaluation_dataset(args, taxonomy, split, allow_empty=False):
    compiled = CompiledDataset(args.evaluation_dataset, taxonomy)
    if compiled.manifest.kind != "evaluation":
        raise ValueError("--evaluation-dataset must reference an evaluation artifact")
    expected = getattr(args, "evaluation_dataset_sha256", None)
    if expected is not None and compiled.manifest.manifest_sha256 != expected:
        raise ValueError("evaluation_dataset manifest hash changed")
    context_length = compiled.manifest.compiler_config[
        "context_sequence_lengths"
    ][args.timescale]
    if args.sequence_len > context_length:
        raise ValueError(
            f"evaluation dataset supports at most {context_length} "
            f"{args.timescale} context steps"
        )
    sources = []
    target_rows = []
    for study_id in compiled.manifest.select_studies(args.studies):
        source = compiled.study(study_id, meta_idx=len(sources))
        rows = source.evaluation_rows(split, args.timescale)
        if rows is None or len(rows) == 0:
            continue
        sources.append(source)
        target_rows.append(rows)
    if not sources and not allow_empty:
        raise ValueError(
            f"No {split!r} sequence windows found for studies={args.studies!r}"
        )
    return EvaluationSequenceDataset(
        sequence_len=args.sequence_len,
        timescale_key=args.timescale,
        sources=sources,
        target_rows=target_rows,
        allow_empty=allow_empty,
        spatial_positions=getattr(args, "spatial_position_encoding", "none") != "none",
    )


def collate_step_sequences(items):
    time_keys = [
        "target_loc_rowmajor",
        "target_movement_features",
        "real_mask",
        "time_features",
        "movement_features",
        "next_location_features",
        "step_duration_features",
    ]
    batch = {
        key: pad_sequence([item[key] for item in items], batch_first=True)
        for key in time_keys
    }
    if "step_lonlat" in items[0]:
        positions = []
        for item in items:
            lonlat = item["step_lonlat"]
            # A common WGS84 AEQD frame anchored at the first known starting point.
            # Construct after assembling the window, including across sampling gaps.
            east, north = local_xy_m_from_lonlat(
                *lonlat[0, 0], lonlat[..., 0], lonlat[..., 1]
            )
            positions.append(torch.from_numpy(np.stack((east, north), axis=-1)))
        batch["step_positions_m"] = pad_sequence(positions, batch_first=True)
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
