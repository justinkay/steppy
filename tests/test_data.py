import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import torch
from pyproj import Geod, Transformer
from rasterio.transform import from_bounds, xy

from movebench.rasters import Raster

from step_lvm.data import (
    AllStudyStepSequenceDataset,
    ChipDataset,
    StepRecord,
    collate_step_sequences,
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
    dataset.sequence_len = 1
    dataset.windows = [record]
    dataset.prev_records = {record: None}
    dataset.chips = [chip]
    dataset.meta = [
        {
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

        env, valid, target, transform, crs = dataset[0]

        row, col = target.nonzero(as_tuple=False).squeeze(0).tolist()
        load_calls = dataset.io.load_layer.call_count
        self.assertEqual(dataset.target_rowmajor(0), row * 101 + col)
        self.assertEqual(dataset.io.load_layer.call_count, load_calls)
        x_m, y_m = xy(transform, row, col)
        self.assertEqual((row, col), (50, 95))
        self.assertAlmostEqual(x_m, 900.0, places=6)
        self.assertAlmostEqual(y_m, 0.0, places=6)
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

        env, valid, target, _transform, _crs = dataset[0]

        self.assertEqual(len(requested_bounds), 2)
        self.assertEqual(requested_bounds[0][2], 180.0)
        self.assertEqual(requested_bounds[1][0], -180.0)
        self.assertTrue(valid.all())
        self.assertEqual(target.nonzero(as_tuple=False).squeeze(0).tolist(), [50, 95])
        load_calls = dataset.io.load_layer.call_count
        self.assertEqual(dataset.target_rowmajor(0), 50 * 101 + 95)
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


if __name__ == "__main__":
    unittest.main()
