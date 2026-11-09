from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import torch
from movebench.geometry import geodesic_distance_m, local_xy_m_from_lonlat
from movebench.trajectories import arrival_bearing_rad, bearing_rad
HOUR_NS = 3_600_000_000_000
TAXON_COL = "individual-taxon-canonical-name"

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

def _continuous_predecessor(source, record, horizon_ns, support_m, *, contiguous=False):
    exact = _best_record_ending_at(
        source, record.row_idx, horizon_ns, support_m
    )
    if exact is not None or contiguous:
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
