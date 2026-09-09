from collections import OrderedDict
import math
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from movebench.geometry import centered_grid_coordinates_m
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    TIME_COL,
    arrival_bearing_rad,
    bearing_rad,
)

from steppy.data import (
    EvaluationSequenceDataset,
    HOUR_NS,
    _continuous_item,
    _continuous_predecessor,
    _continuous_record,
    _incoming_movement_metadata,
    collate_step_sequences,
    time_features,
)
from steppy.sequence import StepSequenceLayout


def make_sequence_source(count=4, horizon_hours=1.0):
    horizon_ns = round(horizon_hours * HOUR_NS)
    source = SimpleNamespace(
        meta_idx=0,
        study_id="study",
        point_ids=np.arange(count, dtype=np.int64),
        timestamps_ns=np.arange(count, dtype=np.int64) * horizon_ns,
        latitudes=np.zeros(count, dtype=np.float64),
        longitudes=np.arange(count, dtype=np.float64) * 0.008,
        individual_ids=np.asarray(["individual"] * count),
        taxon_names=np.asarray(["taxon"] * count),
        target_rows=None,
        taxon_node_ids=torch.zeros((count, 7), dtype=torch.long),
        time_features=torch.zeros((count, 4), dtype=torch.float32),
        burst_ids=np.ones(count, dtype=np.int64),
        individual_starts=np.zeros(count, dtype=np.int64),
        burst_starts=np.zeros(count, dtype=np.int64),
        burst_ends=np.full(count, count, dtype=np.int64),
        support_horizons=np.asarray([horizon_hours]),
        support_meters=np.asarray([5_000.0]),
    )

    def support(horizon_hours):
        horizon_hours = float(horizon_hours)
        if horizon_hours in source.support_horizons:
            index = int(np.flatnonzero(source.support_horizons == horizon_hours)[0])
            return float(source.support_meters[index])
        return float(
            np.exp(
                np.interp(
                    np.log(horizon_hours),
                    np.log(source.support_horizons),
                    np.log(source.support_meters),
                )
            )
        )

    def time_features_for(rows):
        return source.time_features[rows]

    def individual_id(row_idx):
        return str(source.individual_ids[row_idx])

    def taxon_name(row_idx):
        return str(source.taxon_names[row_idx])

    def taxonomy_nodes(row_idx):
        return source.taxon_node_ids[row_idx]

    source.support = support
    source.time_features_for = time_features_for
    source.individual_id = individual_id
    source.taxon_name = taxon_name
    source.taxonomy_nodes = taxonomy_nodes
    return source


class TimeFeaturesTest(unittest.TestCase):
    def test_uses_local_mean_solar_time(self):
        features = time_features(
            pd.Series([pd.Timestamp("2020-01-01 23:00:00")]),
            pd.Series([30.0]),
        )
        expected = torch.tensor(
            [
                np.sin(2.0 * np.pi / 24.0),
                np.cos(2.0 * np.pi / 24.0),
                np.sin(4.0 * np.pi / 365.25),
                np.cos(4.0 * np.pi / 365.25),
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(features[0], expected)


class AttentionMaskCacheTest(unittest.TestCase):
    def test_retains_all_production_sequence_lengths(self):
        layout = StepSequenceLayout(prefix_len=3)
        device = torch.device("cpu")
        masks = [layout.attention_mask(length, device) for length in range(5, 197)]

        for length, mask in zip(range(5, 197), masks):
            self.assertIs(layout.attention_mask(length, device), mask)


class TargetGridGeometryTest(unittest.TestCase):
    def test_final_grid_centers_map_to_row_major_indices(self):
        pixel_size_m = 10.0
        for size in (4, 5):
            x_m, y_m = centered_grid_coordinates_m(
                (size, size), pixel_size_m
            )
            x_grid = np.broadcast_to(x_m, (size, size))
            y_grid = np.broadcast_to(y_m[:, None], (size, size))
            rows = np.floor(size / 2.0 - y_grid / pixel_size_m).astype(
                np.int64
            )
            cols = np.floor(size / 2.0 + x_grid / pixel_size_m).astype(
                np.int64
            )

            np.testing.assert_array_equal(
                rows * size + cols,
                np.arange(size * size).reshape(size, size),
            )

    def test_final_grid_uses_half_open_pixel_edges(self):
        pixel_size_m = 10.0
        x_m = np.array(
            [-20.0, -10.0, 0.0, 10.0, np.nextafter(20.0, -np.inf)]
        )
        y_m = np.array(
            [20.0, 10.0, 0.0, -10.0, np.nextafter(-20.0, np.inf)]
        )

        np.testing.assert_array_equal(
            np.floor(2.0 + x_m / pixel_size_m).astype(np.int64),
            [0, 1, 2, 3, 3],
        )
        np.testing.assert_array_equal(
            np.floor(2.0 - y_m / pixel_size_m).astype(np.int64),
            [0, 1, 2, 3, 3],
        )
        self.assertEqual(math.floor(2.0 + 20.0 / pixel_size_m), 4)
        self.assertEqual(math.floor(2.0 - (-20.0) / pixel_size_m), 4)


def make_sequence_dataset(horizon_hours=1.0):
    source = make_sequence_source(horizon_hours=horizon_hours)
    horizon_ns = round(horizon_hours * HOUR_NS)
    record = _continuous_record(source, 2, horizon_ns, 5_000.0)
    dataset = object.__new__(EvaluationSequenceDataset)
    dataset.spatial_positions = False
    dataset.sequence_len = 1
    dataset.output_hw = (101, 101)
    dataset.horizon_ns = horizon_ns
    dataset.horizon_hours = horizon_hours
    dataset.sources = [source]
    dataset._record_cache = OrderedDict()
    dataset.target_rows = [np.asarray([2], dtype=np.uint32)]
    dataset.cumulative_target_rows = np.asarray([1], dtype=np.int64)
    return dataset


class IncomingMovementTest(unittest.TestCase):
    def test_batched_geometry_is_bitwise_equivalent_to_one_step_calls(self):
        source = make_sequence_source()
        support_m = 5_000.0
        records = [
            _continuous_record(source, row, HOUR_NS, support_m)
            for row in (1, 2)
        ]
        batched = _continuous_item(
            source,
            records,
            horizon_ns=HOUR_NS,
            support_m=support_m,
            output_hw=(101, 101),
        )
        singles = [
            _continuous_item(
                source,
                [record],
                horizon_ns=HOUR_NS,
                support_m=support_m,
                output_hw=(101, 101),
            )
            for record in records
        ]

        for key in (
            "target_loc_rowmajor",
            "target_movement_features",
            "real_mask",
            "time_features",
            "next_location_features",
            "movement_features",
            "step_duration_features",
        ):
            expected = torch.cat([item[key] for item in singles])
            self.assertTrue(torch.equal(batched[key], expected), key)
        self.assertTrue(
            torch.equal(batched["target_xy_m"], singles[-1]["target_xy_m"])
        )

    def test_evaluation_cache_is_bitwise_equivalent(self):
        dataset = make_sequence_dataset()
        dataset.sequence_len = 2
        record = dataset.record(0)
        source = dataset.sources[record.meta_idx]
        support_m = source.support(dataset.horizon_hours)
        window = []
        while record is not None and len(window) < dataset.sequence_len:
            window.append(record)
            record = _continuous_predecessor(
                source, record, dataset.horizon_ns, support_m
            )
        window.reverse()
        expected = _continuous_item(
            source,
            window,
            horizon_ns=dataset.horizon_ns,
            support_m=support_m,
            output_hw=dataset.output_hw,
        )

        actual = dataset[0]
        cached = dataset[0]

        self.assertEqual(expected.keys(), actual.keys())
        for key, value in expected.items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(actual[key], value), key)
                self.assertTrue(torch.equal(cached[key], value), key)
            else:
                self.assertEqual(actual[key], value)
                self.assertEqual(cached[key], value)

    def test_direct_backward_geometry_timing_and_validity(self):
        base = pd.Timestamp("2020-01-01")
        rows = [
            ("direct", 1, 0, 0.0, 0.0, 1),
            ("direct", 2, 50, -0.001, 0.001, 1),
            ("direct", 3, 60, 0.0, 0.001, 1),
            ("off", 10, 0, 0.0, 0.0, 1),
            ("off", 11, 70, 0.0, 0.001, 1),
            ("long", 20, 0, 0.0, 0.0, 1),
            ("long", 21, 780, 0.0, 0.001, 2),
            ("out", 30, 0, 0.0, 0.0, 1),
            ("out", 31, 120, 0.0, 0.001, 1),
            ("none", 40, 0, 0.0, 0.0, 1),
            ("far", 50, 0, 0.0, 0.0, 1),
            ("far", 51, 60, 0.0, 0.02, 1),
            ("tie", 60, 0, 0.0, -0.001, 1),
            ("tie", 61, 20, -0.001, 0.0, 1),
            ("tie", 62, 70, 0.0, 0.0, 1),
        ]
        prepared = pd.DataFrame(
            rows,
            columns=[
                INDIVIDUAL_COL,
                POINT_ID_COL,
                "minutes",
                LON_COL,
                LAT_COL,
                "burst_id",
            ],
        )
        prepared[TIME_COL] = base + pd.to_timedelta(
            prepared.pop("minutes"), unit="m"
        )
        start_ids = [3, 11, 21, 31, 40, 51, 62]
        starts = prepared.set_index(POINT_ID_COL).loc[start_ids]
        steps = pd.DataFrame(
            {
                INDIVIDUAL_COL: starts[INDIVIDUAL_COL].to_numpy(),
                "point_id_start": start_ids,
                "timestamp": starts[TIME_COL].to_numpy(),
                "start_lon": starts[LON_COL].to_numpy(),
                "start_lat": starts[LAT_COL].to_numpy(),
                "end_lon": starts[LON_COL].to_numpy() + 0.001,
                "end_lat": starts[LAT_COL].to_numpy(),
                "start_bearing": np.zeros(len(starts)),
                "step_length_m": np.full(len(starts), 100.0),
            }
        )
        steps["turn_angle_rad"] = bearing_rad(
            steps["start_lat"].to_numpy(),
            steps["start_lon"].to_numpy(),
            steps["end_lat"].to_numpy(),
            steps["end_lon"].to_numpy(),
        )

        metadata = _incoming_movement_metadata(
            prepared,
            steps,
            step_time_s=3600,
            max_step_length_m=1_000.0,
        )

        np.testing.assert_array_equal(
            metadata["incoming_valid"].numpy(),
            [True, True, False, False, False, False, True],
        )
        torch.testing.assert_close(
            metadata["incoming_interval_feature"],
            torch.tensor(
                [0.0, np.log(7 / 6), np.log(13), np.log(2), 0.0, 0.0, np.log(5 / 6)],
                dtype=torch.float32,
            ),
        )
        invalid = torch.tensor([2, 3, 4, 5])
        for key in (
            "previous_step_length_m",
            "start_bearing",
            "turn_angle_rad",
        ):
            self.assertTrue(
                torch.equal(metadata[key][invalid], torch.zeros(4))
            )

        self.assertAlmostEqual(float(metadata["start_bearing"][0]), 0.0, places=5)
        self.assertAlmostEqual(
            float(metadata["turn_angle_rad"][0]), np.pi / 2, places=4
        )
        self.assertAlmostEqual(
            float(metadata["start_bearing"][-1]), np.pi / 2, places=5
        )
        raw_immediate_bearing = float(
            arrival_bearing_rad(
                np.array([0.001]),
                np.array([-0.001]),
                np.array([0.001]),
                np.array([0.0]),
            )[0]
        )
        delta = (raw_immediate_bearing - metadata["start_bearing"][0] + np.pi) % (
            2 * np.pi
        ) - np.pi
        self.assertAlmostEqual(abs(float(delta)), np.pi / 2, places=5)
        self.assertNotIn(1, steps["point_id_start"].tolist())
        for value in metadata.values():
            if torch.is_floating_point(value):
                self.assertTrue(torch.isfinite(value).all())

    def test_incoming_bearing_uses_destination_tangent_plane(self):
        base = pd.Timestamp("2020-01-01")
        prepared = pd.DataFrame(
            {
                INDIVIDUAL_COL: ["animal", "animal"],
                POINT_ID_COL: [1, 2],
                TIME_COL: [base, base + pd.Timedelta(hours=1)],
                LON_COL: [0.0, 10.0],
                LAT_COL: [75.0, 75.0],
                "burst_id": [1, 1],
            }
        )
        steps = pd.DataFrame(
            {
                INDIVIDUAL_COL: ["animal"],
                "point_id_start": [2],
                "timestamp": [base + pd.Timedelta(hours=1)],
                "start_lon": [10.0],
                "start_lat": [75.0],
                "start_bearing": [0.0],
                "turn_angle_rad": [0.0],
            }
        )

        metadata = _incoming_movement_metadata(
            prepared,
            steps,
            step_time_s=3600,
            max_step_length_m=1_000_000.0,
        )

        expected = float(arrival_bearing_rad(75.0, 0.0, 75.0, 10.0))
        forward = float(bearing_rad(75.0, 0.0, 75.0, 10.0))
        self.assertTrue(metadata["incoming_valid"][0])
        self.assertAlmostEqual(
            float(metadata["start_bearing"][0]), expected, places=5
        )
        self.assertGreater(abs(expected - forward), 0.1)

    def test_record_features_do_not_depend_on_window_position(self):
        dataset = make_sequence_dataset()
        as_first = dataset[0]
        dataset.sequence_len = 2
        as_interior = dataset[0]

        for key in (
            "target_movement_features",
            "movement_features",
            "next_location_features",
            "time_features",
            "step_duration_features",
            "target_loc_rowmajor",
        ):
            torch.testing.assert_close(as_first[key][0], as_interior[key][-1])


class SequenceDatasetGeometryTest(unittest.TestCase):
    def test_movement_item_and_collator_geometry(self):
        item = make_sequence_dataset()[0]

        self.assertNotIn("x", item)
        self.assertNotIn("map_valid", item)
        torch.testing.assert_close(
            item["next_location_features"][0, 0],
            torch.tensor(math.log1p(torch.linalg.vector_norm(item["target_xy_m"]))),
        )
        target = item["target_movement_features"][0]
        torch.testing.assert_close(target[0], item["next_location_features"][0, 0])
        torch.testing.assert_close(
            target[1:],
            (
                item["target_xy_m"] / torch.linalg.vector_norm(item["target_xy_m"])
            ).float(),
        )
        torch.testing.assert_close(
            item["scale_features"], torch.tensor([math.log(100.0)])
        )

        batch = collate_step_sequences([item])
        self.assertEqual(batch["target_loc_rowmajor"].shape, (1, 1))
        self.assertEqual(batch["target_xy_m"].shape, (1, 2))
        self.assertEqual(batch["horizon_features"].shape, (1, 1))
        torch.testing.assert_close(batch["horizon_features"], torch.zeros(1, 1))

        twelve_hour = make_sequence_dataset(12.0)
        torch.testing.assert_close(
            twelve_hour[0]["horizon_features"], torch.tensor([math.log(12.0)])
        )
        self.assertEqual(batch["movement_features"].shape, (1, 1, 5))
        self.assertEqual(batch["next_location_features"].shape, (1, 1, 3))
        self.assertEqual(
            batch["target_movement_features"].shape, (1, 1, 3)
        )
        self.assertTrue(torch.isfinite(batch["movement_features"]).all())
        self.assertTrue(
            torch.isfinite(batch["next_location_features"]).all()
        )


if __name__ == "__main__":
    unittest.main()
