import math
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import torch
from pyproj import Geod, Transformer
from rasterio.transform import from_bounds, xy

from movebench.geometry import geodesic_inverse
from movebench.rasters import Raster
from movebench.trajectories import (
    INDIVIDUAL_COL,
    LAT_COL,
    LON_COL,
    POINT_ID_COL,
    TIME_COL,
)

from step_lvm.data import (
    AllStudyStepSequenceDataset,
    ChipDataset,
    StepRecord,
    collate_step_sequences,
    loss_boundary_mask,
    _target_geometry,
    _incoming_movement_metadata,
    time_features,
)


EARTH_RADIUS_M = 6_371_000.0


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


def make_chip_dataset(start_lon, start_lat, end_lon, end_lat, load_layer):
    dataset = object.__new__(ChipDataset)
    dataset.mode = "steps"
    dataset.output_hw = (101, 101)
    dataset._step_buffer_m = 1_000.0
    dataset._step_starts_df = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2020-01-01")],
            "start_lon": [start_lon],
            "start_lat": [start_lat],
            "end_lon": [end_lon],
            "end_lat": [end_lat],
            "start_bearing": [0.5],
            "turn_angle_rad": [math.pi / 2.0 - 0.5],
            "step_length_m": [900.0],
        }
    )
    dataset.plan = MagicMock()
    dataset.plan.layers_in_order = ["alphaearth_embeddings"]
    dataset.io = MagicMock()
    dataset.io.load_layer.side_effect = load_layer
    return dataset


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
        _, steps["turn_angle_rad"] = geodesic_inverse(
            steps["start_lon"].to_numpy(),
            steps["start_lat"].to_numpy(),
            steps["end_lon"].to_numpy(),
            steps["end_lat"].to_numpy(),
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
            geodesic_inverse(
                np.array([-0.001]),
                np.array([0.001]),
                np.array([0.0]),
                np.array([0.001]),
            )[1][0]
        )
        delta = (raw_immediate_bearing - metadata["start_bearing"][0] + np.pi) % (
            2 * np.pi
        ) - np.pi
        self.assertAlmostEqual(abs(float(delta)), np.pi / 2, places=5)
        self.assertNotIn(1, steps["point_id_start"].tolist())
        for value in metadata.values():
            if torch.is_floating_point(value):
                self.assertTrue(torch.isfinite(value).all())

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


class ChipDatasetProjectionTest(unittest.TestCase):
    def test_high_latitude_target_uses_physical_distance(self):
        geod = Geod(a=EARTH_RADIUS_M, b=EARTH_RADIUS_M)
        end_lon, end_lat, _ = geod.fwd(0.0, 80.0, 90.0, 900.0)
        bounds = (-1.0, 79.0, 1.0, 81.0)
        raster = Raster(
            array=np.ones((1, 201, 201), dtype=np.float32),
            transform=from_bounds(*bounds, 201, 201),
            crs="EPSG:4326",
            nodata=np.nan,
            bounds=bounds,
            band_ids=["alphaearth_embeddings.A00"],
        )
        dataset = make_chip_dataset(
            0.0, 80.0, end_lon, end_lat, lambda *args, **kwargs: raster
        )

        _, crs, _, transform = dataset._environment_geometry(0)
        env, valid = dataset[0]

        exact_x_m, exact_y_m, target_rowmajor = _target_geometry(
            dataset.step_starts_df,
            0,
            dataset.pixel_size_m,
            dataset.output_hw,
        )
        row, col = divmod(target_rowmajor, 101)
        load_calls = dataset.io.load_layer.call_count
        self.assertEqual(dataset.target_xy_m(0), (exact_x_m, exact_y_m))
        self.assertEqual(dataset.io.load_layer.call_count, load_calls)
        x_m, y_m = xy(transform, row, col)
        self.assertEqual((row, col), (50, 95))
        self.assertAlmostEqual(x_m, 900.0, places=6)
        self.assertAlmostEqual(y_m, 0.0, places=6)
        self.assertAlmostEqual(exact_x_m, 900.0, places=6)
        self.assertAlmostEqual(exact_y_m, 0.0, places=6)
        self.assertTrue(valid.all())
        torch.testing.assert_close(env, torch.ones_like(env))
        self.assertIn("+proj=aeqd", crs)

        web_mercator = Transformer.from_crs(
            "EPSG:4326", "EPSG:3857", always_xy=True
        )
        start_x, _ = web_mercator.transform(0.0, 80.0)
        end_x, _ = web_mercator.transform(end_lon, end_lat)
        self.assertGreater(abs(end_x - start_x), dataset.step_buffer_m)

    def test_antimeridian_grid_reads_both_sides(self):
        geod = Geod(a=EARTH_RADIUS_M, b=EARTH_RADIUS_M)
        end_lon, end_lat, _ = geod.fwd(179.999, 0.0, 90.0, 900.0)
        requested_bounds = []

        def load_layer(_layer, *, bounds_latlon, timestamp):
            del timestamp
            requested_bounds.append(bounds_latlon)
            value = 1.0 if bounds_latlon[0] >= 0.0 else 2.0
            return Raster(
                array=np.full((1, 201, 201), value, dtype=np.float32),
                transform=from_bounds(*bounds_latlon, 201, 201),
                crs="EPSG:4326",
                nodata=np.nan,
                bounds=bounds_latlon,
                band_ids=["alphaearth_embeddings.A00"],
            )

        dataset = make_chip_dataset(
            179.999, 0.0, end_lon, end_lat, load_layer
        )

        env, valid = dataset[0]

        self.assertEqual(len(requested_bounds), 2)
        self.assertEqual(requested_bounds[0][2], 180.0)
        self.assertEqual(requested_bounds[1][0], -180.0)
        self.assertTrue(valid.all())
        load_calls = dataset.io.load_layer.call_count
        self.assertEqual(
            _target_geometry(
                dataset.step_starts_df,
                0,
                dataset.pixel_size_m,
                dataset.output_hw,
            )[2],
            50 * 101 + 95,
        )
        self.assertEqual(dataset.io.load_layer.call_count, load_calls)
        self.assertEqual(set(env.unique().tolist()), {1.0, 2.0})

    def test_trajectory_item_skips_raster_and_matches_spatial_metadata(self):
        geod = Geod(a=EARTH_RADIUS_M, b=EARTH_RADIUS_M)
        end_lon, end_lat, _ = geod.fwd(0.0, 80.0, 90.0, 900.0)
        bounds = (-1.0, 79.0, 1.0, 81.0)
        raster = Raster(
            array=np.ones((1, 201, 201), dtype=np.float32),
            transform=from_bounds(*bounds, 201, 201),
            crs="EPSG:4326",
            nodata=np.nan,
            bounds=bounds,
            band_ids=["alphaearth_embeddings.A00"],
        )
        chip = make_chip_dataset(
            0.0,
            80.0,
            end_lon,
            end_lat,
            lambda *args, **kwargs: raster,
        )

        spatial = make_sequence_dataset(chip, True)[0]
        chip.io.load_layer.reset_mock()
        chip.io.load_layer.side_effect = AssertionError(
            "trajectory item loaded a raster"
        )
        trajectory = make_sequence_dataset(chip, False)[0]

        chip.io.load_layer.assert_not_called()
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
        self.assertEqual(batch["movement_features"].shape, (1, 1, 5))
        self.assertEqual(batch["next_location_features"].shape, (1, 1, 3))
        self.assertTrue(torch.isfinite(batch["movement_features"]).all())
        self.assertTrue(
            torch.isfinite(batch["next_location_features"]).all()
        )


if __name__ == "__main__":
    unittest.main()
