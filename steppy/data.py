"""Stored-observation contexts and deterministic continuous-horizon batches."""

from bisect import bisect_right
from dataclasses import dataclass
import math
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from movebench.geometry import geodesic_distance_m, local_xy_m_from_lonlat
from movebench.trajectories import arrival_bearing_rad, bearing_rad

HOUR_NS = 3_600_000_000_000
HORIZONS = {"1h": 1.0, "12h": 12.0, "1d": 24.0, "7d": 168.0}
MODEL_FIELDS = (
    "calendar_features",
    "observation_positions_m",
    "observation_times_hours",
    "taxon_node_ids",
    "log_meters_per_pixel",
    "log_horizon_hours",
    "query_indices",
)


@dataclass(frozen=True)
class StepRecord:
    meta_idx: int
    row_idx: int
    point_id_start: int
    point_id_end: int
    timestamp_ns: int
    timestamp_end_ns: int
    burst_id: int


def _nearest_index(times, start, end, target, predicate=None):
    if start >= end:
        return -1
    values = times[start:end]
    insert = start + int(np.searchsorted(values, target, side="left"))
    candidates = [
        index
        for index in (insert - 1, insert)
        if start <= index < end and (predicate is None or predicate(index))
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


def _continuous_record(source, start, horizon_ns, support_m, factor=2.0):
    if start <= int(source.burst_starts[start]):
        return None
    end = _future_index(source, start, horizon_ns)
    if end < 0:
        return None
    duration_ns = int(source.timestamps_ns[end] - source.timestamps_ns[start])
    if factor * abs(duration_ns - horizon_ns) > horizon_ns:
        return None
    distance_m = _distance_m(source, start, end)
    incoming_bearing = _scalar_bearing(arrival_bearing_rad, source, start - 1, start)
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


def power_law_horizon(unit_sample, minimum, maximum, power):
    exponent = 1.0 - float(power)
    if exponent == 0.0:
        return minimum * (maximum / minimum) ** float(unit_sample)
    return (
        minimum**exponent + float(unit_sample) * (maximum**exponent - minimum**exponent)
    ) ** (1.0 / exponent)


def raw_item(source, queries, horizon_ns, support_m, context_length):
    starts = np.asarray([record.row_idx for record in queries], dtype=np.int64)
    ends = np.asarray(
        [_future_index(source, int(row), horizon_ns) for row in starts], dtype=np.int64
    )
    begin = max(
        int(source.individual_starts[starts[-1]]), int(starts[-1]) - context_length + 1
    )
    rows = np.arange(begin, starts[-1] + 1)
    x, y = local_xy_m_from_lonlat(
        source.longitudes[rows[0]],
        source.latitudes[rows[0]],
        source.longitudes[rows],
        source.latitudes[rows],
    )
    target_x, target_y = local_xy_m_from_lonlat(
        source.longitudes[starts],
        source.latitudes[starts],
        source.longitudes[ends],
        source.latitudes[ends],
    )
    pixel_size = 2.0 * support_m / 100.0
    # Preserve scalar floor and float64 geometry from the reference.
    cells = [
        math.floor(101 / 2 - float(y) / pixel_size) * 101
        + math.floor(101 / 2 + float(x) / pixel_size)
        for x, y in zip(target_x, target_y)
    ]
    return {
        "calendar_features": source.time_features_for(rows),
        "observation_positions_m": torch.from_numpy(np.stack((x, y), axis=-1)),
        "observation_times_hours": torch.from_numpy(
            source.timestamps_ns[rows] - source.timestamps_ns[rows[0]]
        ).double()
        / HOUR_NS,
        "taxon_node_ids": source.taxonomy_nodes(int(starts[0])),
        "log_meters_per_pixel": torch.tensor(
            [math.log(pixel_size)], dtype=torch.float32
        ),
        "log_horizon_hours": torch.tensor(
            [math.log(horizon_ns / HOUR_NS)], dtype=torch.float32
        ),
        "query_indices": torch.from_numpy(starts - begin),
        "query_mask": torch.ones(len(starts), dtype=torch.bool),
        "target_cells": torch.tensor(cells, dtype=torch.long),
        "target_xy_m": torch.tensor(
            [float(target_x[-1]), float(target_y[-1])], dtype=torch.float64
        ),
        "pixel_size_m": pixel_size,
        "study_id": source.study_id,
        "point_id_start": queries[-1].point_id_start,
        "context_rows": rows,
        "query_rows": starts,
        "target_rows": ends,
    }


def collate(items):
    variable = (
        "calendar_features",
        "observation_positions_m",
        "observation_times_hours",
        "query_indices",
        "query_mask",
        "target_cells",
    )
    stacked = (
        "taxon_node_ids",
        "log_meters_per_pixel",
        "log_horizon_hours",
        "target_xy_m",
    )
    result = {
        key: pad_sequence([item[key] for item in items], batch_first=True)
        for key in variable
    }
    result.update({key: torch.stack([item[key] for item in items]) for key in stacked})
    result["observation_lengths"] = torch.tensor(
        [len(item["calendar_features"]) for item in items]
    )
    result["pixel_size_m"] = torch.tensor(
        [item["pixel_size_m"] for item in items], dtype=torch.float64
    )
    for key in (
        "study_id",
        "point_id_start",
        "context_rows",
        "query_rows",
        "target_rows",
    ):
        result[key] = [item[key] for item in items]
    return result


class TrainingBatches(Dataset):
    def __init__(self, compiled, data, training):
        self.sources = [
            compiled.study(study_id, meta_idx=i)
            for i, study_id in enumerate(compiled.manifest.study_order)
        ]
        self.data, self.training = data, training
        factor = data["target_time_tolerance_factor"]
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("target_time_tolerance_factor must be finite and positive")
        counts = np.asarray(
            [source.row_count for source in self.sources], dtype=np.int64
        )
        self.weights = np.cumsum(
            counts.astype(np.float64) ** data["study_sampling_alpha"]
        )

    def __len__(self):
        return self.training["max_steps"]

    def __getitem__(self, sample_index):
        rng = random.Random(f'{self.training["seed"]}:{int(sample_index)}')
        d = self.data
        horizon_ns = round(
            power_law_horizon(
                rng.random(),
                d["horizon_min_hours"],
                d["horizon_max_hours"],
                d["horizon_power"],
            )
            * HOUR_NS
        )
        selected, items = set(), []
        while len(items) < self.training["batch_size"]:
            index = bisect_right(self.weights, rng.random() * self.weights[-1])
            source = self.sources[index]
            row = rng.randrange(source.row_count)
            if (index, row) in selected:
                continue
            support = source.support(horizon_ns / HOUR_NS)
            record = _continuous_record(
                source, row, horizon_ns, support, d["target_time_tolerance_factor"]
            )
            if record is None:
                continue
            selected.add((index, row))
            begin = max(
                int(source.individual_starts[row]), row - d["context_length"] + 1
            )
            queries = [
                q
                for r in range(begin, row)
                if (
                    q := _continuous_record(
                        source,
                        r,
                        horizon_ns,
                        support,
                        d["target_time_tolerance_factor"],
                    )
                )
                is not None
            ]
            queries.append(record)
            items.append(
                raw_item(source, queries, horizon_ns, support, d["context_length"])
            )
        batch = collate(items)
        batch["horizon_hours"] = horizon_ns / HOUR_NS
        batch["sample_index"] = int(sample_index)
        return batch


class EvaluationCases(Dataset):
    """Pinned terminal origins; training tolerance never filters this cohort."""

    def __init__(
        self, compiled, horizon, split, context_length, *, study_id=None, samples=None
    ):
        self.horizon_ns = round(HORIZONS[horizon] * HOUR_NS)
        self.context_length = context_length
        study_ids = [study_id] if study_id else compiled.manifest.study_order
        self.sources = {name: compiled.study(name) for name in study_ids}
        self.cases = []
        available = {}
        for name, source in self.sources.items():
            rows = source.evaluation_rows(split, horizon)
            if rows is None:
                rows = []
            if samples is None:
                self.cases.extend((name, int(row), None) for row in rows)
            else:
                requested = {
                    s["point_id_start"] for s in samples if s["study_id"] == name
                }
                for row in rows:
                    point = int(source.point_ids[row])
                    if point in requested:
                        if (name, point) in available:
                            raise ValueError("duplicate compiled evaluation identity")
                        available[name, point] = int(row)
        if samples is not None:
            for sample in samples:
                key = sample["study_id"], sample["point_id_start"]
                if key not in available:
                    raise ValueError(f"missing pinned validation case: {key}")
                self.cases.append((key[0], available[key], sample))

    def __len__(self):
        return len(self.cases)

    def identity(self, index):
        name, row, _ = self.cases[index]
        return name, int(self.sources[name].point_ids[row])

    def __getitem__(self, index):
        name, row, sample = self.cases[index]
        source = self.sources[name]
        support = source.support(self.horizon_ns / HOUR_NS)
        record = _continuous_record(source, row, self.horizon_ns, support, 2.0)
        if record is None:
            raise ValueError(
                f"pinned case is no longer eligible: {self.identity(index)}"
            )
        if sample is not None:
            for key in ("point_id_end", "timestamp_ns", "timestamp_end_ns"):
                if getattr(record, key) != sample[key]:
                    raise ValueError(f"pinned endpoint changed: {name} {row} {key}")
        return raw_item(source, [record], self.horizon_ns, support, self.context_length)
