import math
import unittest
from unittest.mock import MagicMock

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

from step_lvm.data import (
    AllStudyStepSequenceDataset,
    StepRecord,
    collate_step_sequences,
    loss_boundary_mask,
    _incoming_movement_metadata,
    time_features,
)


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


class LossBoundaryMaskTest(unittest.TestCase):
    def test_masks_before_latest_fallback_or_shared_predecessor(self):
        records = [
            StepRecord(0, 0, 1, 2, 0, 10, 1),
            StepRecord(0, 1, 2, 3, 10, 20, 1),
            StepRecord(0, 2, 8, 9, 50, 60, 2),
            StepRecord(0, 3, 9, 10, 60, 70, 2),
        ]
        torch.testing.assert_close(
            loss_boundary_mask(records, "none"),
            torch.tensor([True, True, True, True]),
        )
        torch.testing.assert_close(
            loss_boundary_mask(records, "fallback"),
            torch.tensor([False, False, True, True]),
        )
        torch.testing.assert_close(
            loss_boundary_mask(records, "fanout", {records[0]}),
            torch.tensor([False, True, True, True]),
        )


def make_sequence_dataset(chip, include_environment):
    timestamp = pd.Timestamp("2020-01-01")
    step_time_ns = 3_600_000_000_000
    record = StepRecord(
        chip_idx=0,
        row_idx=0,
        point_id_start=1,
        point_id_end=2,
        timestamp_ns=int(timestamp.value),
        timestamp_end_ns=int(timestamp.value) + step_time_ns,
        burst_id=1,
    )
    dataset = object.__new__(AllStudyStepSequenceDataset)
    dataset.include_environment = include_environment
    dataset.alphaearth_gpu_cache = False
    dataset.loss_boundary = "none"
    dataset.shared_predecessors = set()
    dataset.sequence_len = 1
    dataset.windows = [record]
    dataset.prev_records = {record: None}
    dataset.chips = [chip]
    dataset.meta = [
        {
            "incoming_valid": torch.zeros(1, dtype=torch.bool),
            "incoming_interval_feature": torch.zeros(1),
            "previous_step_length_m": torch.zeros(1),
            "start_bearing": torch.zeros(1),
            "turn_angle_rad": torch.zeros(1),
            "study_id": "study",
            "step_time_ns": step_time_ns,
            "time_features": torch.zeros(1, 4),
            "taxon_node_ids": torch.zeros(1, 7, dtype=torch.long),
            "target_loc_rowmajor": torch.tensor([50 * 101 + 59]),
            "target_xy_m": torch.tensor([[900.0, 0.0]], dtype=torch.float64),
            "individual_id": ["individual"],
            "taxon_name": ["taxon"],
        }
    ]
    dataset.band_ids = ["alphaearth_embeddings.A00"]
    return dataset


class IncomingMovementTest(unittest.TestCase):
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
        base = pd.Timestamp("2020-01-01")
        step_time_ns = 3_600_000_000_000
        records = [
            StepRecord(
                chip_idx=0,
                row_idx=0,
                point_id_start=1,
                point_id_end=2,
                timestamp_ns=int(base.value),
                timestamp_end_ns=int(base.value) + step_time_ns,
                burst_id=1,
            ),
            StepRecord(
                chip_idx=0,
                row_idx=1,
                point_id_start=2,
                point_id_end=3,
                timestamp_ns=int(base.value) + step_time_ns,
                timestamp_end_ns=int(base.value) + 2 * step_time_ns,
                burst_id=1,
            ),
        ]
        chip = MagicMock()
        chip.step_starts_df = pd.DataFrame(
            {
                "start_bearing": [0.1, 0.2],
                "turn_angle_rad": [0.3, 0.4],
                "step_length_m": [10.0, 20.0],
            }
        )
        chip.pixel_size_m = 100.0
        chip.output_hw = (101, 101)
        dataset = object.__new__(AllStudyStepSequenceDataset)
        dataset.include_environment = False
        dataset.loss_boundary = "none"
        dataset.shared_predecessors = set()
        dataset.windows = [records[1]]
        dataset.prev_records = {
            records[0]: None,
            records[1]: records[0],
        }
        dataset.chips = [chip]
        dataset.meta = [
            {
                "incoming_valid": torch.tensor([True, True]),
                "incoming_interval_feature": torch.tensor([0.0, np.log(1.1)]),
                "previous_step_length_m": torch.tensor([5.0, 7.0]),
                "start_bearing": torch.tensor([0.1, 0.2]),
                "turn_angle_rad": torch.tensor([0.3, 0.4]),
                "study_id": "study",
                "step_time_ns": step_time_ns,
                "time_features": torch.arange(8, dtype=torch.float32).reshape(
                    2, 4
                ),
                "taxon_node_ids": torch.zeros(2, 7, dtype=torch.long),
                "target_loc_rowmajor": torch.tensor(
                    [50 * 101 + 50, 50 * 101 + 51]
                ),
                "target_xy_m": torch.tensor(
                    [[0.0, 0.0], [100.0, 0.0]], dtype=torch.float64
                ),
                "individual_id": ["individual", "individual"],
                "taxon_name": ["taxon", "taxon"],
            }
        ]
        dataset.band_ids = ["band"]

        dataset.sequence_len = 1
        as_first = dataset[0]
        dataset.sequence_len = 2
        as_interior = dataset[0]

        for key in (
            "movement_features",
            "next_location_features",
            "time_features",
            "step_duration_features",
            "target_loc_rowmajor",
        ):
            torch.testing.assert_close(
                as_first[key][0], as_interior[key][-1]
            )


class SequenceDatasetGeometryTest(unittest.TestCase):
    def test_trajectory_item_skips_raster_and_matches_spatial_metadata(self):
        chip = MagicMock()
        chip.step_starts_df = pd.DataFrame(
            {
                "start_bearing": [0.0],
                "turn_angle_rad": [0.0],
                "step_length_m": [900.0],
            }
        )
        chip.pixel_size_m = 100.0
        chip.__getitem__.return_value = (
            torch.ones(1, 101, 101),
            torch.ones(1, 101, 101, dtype=torch.bool),
        )

        spatial = make_sequence_dataset(chip, True)[0]
        chip.__getitem__.reset_mock()
        chip.__getitem__.side_effect = AssertionError(
            "trajectory item loaded a raster"
        )
        trajectory = make_sequence_dataset(chip, False)[0]

        chip.__getitem__.assert_not_called()
        self.assertEqual(set(spatial) - set(trajectory), {"x", "map_valid"})
        for key, value in trajectory.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, spatial[key])
            else:
                self.assertEqual(value, spatial[key])

        batch = collate_step_sequences([trajectory])
        self.assertNotIn("x", batch)
        self.assertNotIn("map_valid", batch)
        self.assertEqual(batch["target_loc_rowmajor"].shape, (1, 1))
        self.assertEqual(batch["target_xy_m"].shape, (1, 2))
        self.assertEqual(batch["horizon_features"].shape, (1, 1))
        torch.testing.assert_close(batch["horizon_features"], torch.zeros(1, 1))
        twelve_hour = make_sequence_dataset(chip, False)
        twelve_hour.meta[0]["step_time_ns"] *= 12
        torch.testing.assert_close(
            twelve_hour[0]["horizon_features"], torch.tensor([math.log(12.0)])
        )
        self.assertEqual(batch["movement_features"].shape, (1, 1, 5))
        self.assertEqual(batch["next_location_features"].shape, (1, 1, 3))
        self.assertTrue(torch.isfinite(batch["movement_features"]).all())
        self.assertTrue(
            torch.isfinite(batch["next_location_features"]).all()
        )


if __name__ == "__main__":
    unittest.main()
