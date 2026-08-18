import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.transform import from_bounds
from movebench.datasets.chips import ChipDataset, _StepRow
from movebench.geometry import (
    local_bounds_to_wgs84_parts,
    local_xy_m_from_lonlat,
)
from movebench.layers import REGISTRY
from movebench.layers.io import LayerIO

from step_lvm.alphaearth import (
    AlphaEarthCatalog,
    AlphaEarthGPUCache,
    alphaearth_query_geometry,
)
from step_lvm.data import (
    AllStudyStepSequenceDataset,
    StepRecord,
    collate_step_sequences,
)


def write_index(tile_dir, year, tiles):
    payload = {
        "layer": "alphaearth_embeddings",
        "num_bands": 64,
        "temporal": "annual",
        "year": year,
        "tiles": [
            {
                "file": path.name,
                "tile_index": index,
                "bounds": {
                    "min_lon": bounds[0],
                    "min_lat": bounds[1],
                    "max_lon": bounds[2],
                    "max_lat": bounds[3],
                },
            }
            for index, (path, bounds) in enumerate(tiles)
        ],
    }
    name = f"index_{year}.json" if year is not None else "index.json"
    (tile_dir / name).write_text(json.dumps(payload))


def write_tile(
    path, bounds, value, *, shape=(41, 41), invalid=(), gradient=True
):
    height, width = shape
    rows, cols = np.indices(shape, dtype=np.float32)
    base = np.full(shape, value, dtype=np.float32)
    if gradient:
        base += rows * 1e-4 + cols * 2e-4
    values = base[None] + np.arange(64, dtype=np.float32)[:, None, None] * 1e-3
    for row_slice, col_slice in invalid:
        values[:, row_slice, col_slice] = -9999.0
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=64,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_bounds(*bounds, width, height),
    ) as target:
        target.write(values)


class AlphaEarthPlan:
    rasters_hash = "hash"
    chip_groups = {}
    layers_in_order = ["alphaearth_embeddings"]

    def chip_group_for_layer(self, _layer):
        return None

    def layer_slice(self, _layer):
        return 0, 64

    def num_channels(self):
        return 64


def make_chip(study_dir, center, pixel_size_m):
    chip = object.__new__(ChipDataset)
    chip.mode = "steps"
    chip.output_hw = (101, 101)
    chip._step_buffer_m = 50 * pixel_size_m
    chip._rows = [
        _StepRow(
            point_id=1,
            timestamp=pd.Timestamp("2020-06-01"),
            lon=center[0],
            lat=center[1],
            end_lon=center[0],
            end_lat=center[1],
        )
    ]
    chip.plan = AlphaEarthPlan()
    chip.registry = REGISTRY
    chip.io = LayerIO(study_dir, chip.plan)
    chip._ref_layer = "alphaearth_embeddings"
    chip._chip_group_layer_slices = {}
    chip._warned_fixed_grid_coverage = False
    chip._warned_oob = False
    chip.normalize = False
    chip._mean = None
    chip._std = None
    return chip


def add_query_geometry(batch, centers, pixel_size_m):
    centers = np.asarray(centers, dtype=np.float64)
    scales = np.broadcast_to(
        np.asarray(pixel_size_m, dtype=np.float64), (len(centers),)
    )
    longitude, latitude, bounds = alphaearth_query_geometry(
        centers, scales, (101, 101)
    )
    batch["alphaearth_longitude_deg"] = torch.from_numpy(longitude)
    batch["alphaearth_latitude_deg"] = torch.from_numpy(latitude)
    batch["alphaearth_bounds_deg"] = torch.from_numpy(bounds)
    return batch


def make_cache_case(directory, specs):
    study_dir = Path(directory) / "study"
    tile_dir = (
        study_dir
        / "rasters"
        / "hash"
        / "tiles"
        / "alphaearth_embeddings"
    )
    tile_dir.mkdir(parents=True)
    tiles = []
    for index, spec in enumerate(specs):
        path = tile_dir / f"tile_{index:03d}_2020.tif"
        write_tile(path, **spec)
        tiles.append((path, spec["bounds"]))
    write_index(tile_dir, 2020, tiles)
    catalog = AlphaEarthCatalog.from_tile_directories([("study", tile_dir)])
    return study_dir, catalog


class AlphaEarthQueryGeometryTest(unittest.TestCase):
    def test_exact_wgs84_grid_at_high_latitude_and_antimeridian(self):
        centers = np.array([[179.99, 80.0], [-179.99, -75.0]])
        scales = np.array([1_000.0, 500.0])

        longitude, latitude, bounds = alphaearth_query_geometry(
            centers, scales, (7, 7)
        )
        x_m, y_m = local_xy_m_from_lonlat(
            centers[:, 0, None, None],
            centers[:, 1, None, None],
            longitude,
            latitude,
        )
        expected_x = scales[:, None, None] * (
            np.arange(7, dtype=np.float64)[None, None, :] - 3
        )
        expected_y = scales[:, None, None] * (
            3 - np.arange(7, dtype=np.float64)[None, :, None]
        )

        np.testing.assert_allclose(
            x_m, np.broadcast_to(expected_x, x_m.shape), atol=1e-6
        )
        np.testing.assert_allclose(
            y_m, np.broadcast_to(expected_y, y_m.shape), atol=1e-6
        )
        np.testing.assert_allclose(longitude[:, 3, 3], centers[:, 0], atol=1e-12)
        np.testing.assert_allclose(latitude[:, 3, 3], centers[:, 1], atol=1e-12)
        self.assertGreater(longitude[0].max(), 180.0)
        for index, (center, scale) in enumerate(zip(centers, scales)):
            self.assertGreaterEqual(longitude[index].min(), bounds[index, 0])
            self.assertLessEqual(longitude[index].max(), bounds[index, 2])
            self.assertGreaterEqual(latitude[index].min(), bounds[index, 1])
            self.assertLessEqual(latitude[index].max(), bounds[index, 3])
            edge_m = 7 * scale / 2.0
            parts = local_bounds_to_wgs84_parts(
                center[0],
                center[1],
                (-edge_m, -edge_m, edge_m, edge_m),
                samples_per_edge=257,
            )
            if center[0] > 0:
                expected_bounds = (
                    parts[0][0],
                    parts[0][1],
                    parts[-1][2] + 360.0,
                    parts[0][3],
                )
            else:
                expected_bounds = (
                    parts[0][0] - 360.0,
                    parts[0][1],
                    parts[-1][2],
                    parts[0][3],
                )
            np.testing.assert_allclose(bounds[index], expected_bounds, atol=1e-10)


class AlphaEarthCatalogTest(unittest.TestCase):
    def test_discovers_numeric_indexes_in_year_and_tile_order(self):
        with tempfile.TemporaryDirectory() as directory:
            tile_dir = Path(directory)
            bounds = (-1.0, -1.0, 1.0, 1.0)
            write_index(
                tile_dir,
                2020,
                [(tile_dir / "late_b.tif", bounds), (tile_dir / "late_a.tif", bounds)],
            )
            write_index(tile_dir, 2018, [(tile_dir / "early.tif", bounds)])
            write_index(tile_dir, None, [(tile_dir / "ignored.tif", bounds)])

            catalog = AlphaEarthCatalog.from_tile_directories(
                [("study", tile_dir)]
            )

            self.assertEqual([group.year for group in catalog.groups], [2018, 2020])
            self.assertEqual(
                [Path(tile.path).name for tile in catalog.groups[1].tiles],
                ["late_b.tif", "late_a.tif"],
            )
            self.assertEqual(catalog.resolve_group_id("study", 2019), 0)
            self.assertEqual(catalog.resolve_group_id("study", 2020), 1)
            self.assertEqual(catalog.tile_count, 3)

    def test_falls_back_to_index_json(self):
        with tempfile.TemporaryDirectory() as directory:
            tile_dir = Path(directory)
            bounds = (-1.0, -1.0, 1.0, 1.0)
            write_index(tile_dir, None, [(tile_dir / "tile.tif", bounds)])
            catalog = AlphaEarthCatalog.from_tile_directories(
                [("study", tile_dir)]
            )
            self.assertIsNone(catalog.groups[0].year)
            self.assertEqual(catalog.resolve_group_id("study", 1900), 0)


class DeferredDatasetTest(unittest.TestCase):
    def test_returns_and_pads_descriptors_without_raster_reads(self):
        base = pd.Timestamp("2020-01-01")
        step_ns = 3_600_000_000_000
        records = [
            StepRecord(
                0,
                index,
                index + 1,
                index + 2,
                int(base.value) + index * step_ns,
                int(base.value) + (index + 1) * step_ns,
                1,
            )
            for index in range(2)
        ]

        class Chip:
            pixel_size_m = 100.0
            output_hw = (101, 101)
            step_starts_df = pd.DataFrame(
                {
                    "step_length_m": [100.0, 100.0],
                    "start_bearing": [0.0, 0.0],
                    "turn_angle_rad": [0.0, 0.0],
                }
            )

            def __getitem__(self, _index):
                raise AssertionError("deferred dataset read a raster")

        dataset = object.__new__(AllStudyStepSequenceDataset)
        dataset.include_environment = True
        dataset.alphaearth_gpu_cache = True
        dataset.sequence_len = 2
        dataset.output_hw = (101, 101)
        dataset.loss_boundary = "none"
        dataset.shared_predecessors = set()
        dataset.windows = [records[1]]
        dataset.prev_records = {records[0]: None, records[1]: records[0]}
        dataset.chips = [Chip()]
        dataset.meta = [
            {
                "incoming_valid": torch.zeros(2, dtype=torch.bool),
                "incoming_interval_feature": torch.zeros(2),
                "previous_step_length_m": torch.zeros(2),
                "start_bearing": torch.zeros(2),
                "turn_angle_rad": torch.zeros(2),
                "study_id": "study",
                "step_time_ns": step_ns,
                "time_features": torch.zeros(2, 4),
                "taxon_node_ids": torch.zeros(2, 7, dtype=torch.long),
                "target_loc_rowmajor": torch.tensor([5050, 5050]),
                "target_xy_m": torch.zeros(2, 2, dtype=torch.float64),
                "individual_id": ["animal", "animal"],
                "taxon_name": ["taxon", "taxon"],
                "alphaearth_group_id": torch.tensor([3, 4]),
                "alphaearth_center_deg": torch.tensor(
                    [[10.0, 20.0], [11.0, 21.0]], dtype=torch.float64
                ),
            }
        ]
        dataset.band_ids = ["alphaearth_embeddings.A00"]

        long_item = dataset[0]
        dataset.sequence_len = 1
        short_item = dataset[0]
        batch = collate_step_sequences([short_item, long_item])

        self.assertNotIn("x", long_item)
        self.assertEqual(batch["alphaearth_group_id"].dtype, torch.int64)
        self.assertEqual(batch["alphaearth_group_id"].shape, (2, 2))
        self.assertNotIn("alphaearth_center_deg", batch)
        self.assertEqual(batch["alphaearth_longitude_deg"].shape, (3, 101, 101))
        self.assertEqual(batch["alphaearth_bounds_deg"].shape, (3, 4))
        self.assertFalse(batch["real_mask"][0, 1])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class AlphaEarthGPUCacheTest(unittest.TestCase):
    def tearDown(self):
        torch.cuda.empty_cache()

    def assert_matches_reference(self, specs, center, pixel_size_m):
        with tempfile.TemporaryDirectory() as directory:
            study_dir, catalog = make_cache_case(directory, specs)
            cache = AlphaEarthGPUCache(catalog, "cuda", load_workers=2)
            batch = {
                "alphaearth_group_id": torch.tensor([[0]]),
                "alphaearth_center_deg": torch.tensor(
                    [[center]], dtype=torch.float64
                ),
                "real_mask": torch.tensor([[True]]),
                "scale_features": torch.tensor(
                    [[math.log(pixel_size_m)]], dtype=torch.float32
                ),
            }
            add_query_geometry(batch, [center], pixel_size_m)
            cache.materialize(batch)
            expected, expected_valid = make_chip(
                study_dir, center, pixel_size_m
            )[0]
            expected_valid = expected_valid.all(dim=0, keepdim=True)
            actual = batch["x"][0, 0].float().cpu()
            actual_valid = batch["map_valid"][0, 0].cpu()
            torch.testing.assert_close(actual_valid, expected_valid)
            torch.testing.assert_close(
                actual[:, actual_valid[0]],
                expected[:, expected_valid[0]],
                atol=2e-3,
                rtol=2e-3,
            )
            return batch, expected_valid

    def test_interior_and_nodata(self):
        batch, valid = self.assert_matches_reference(
            [
                {
                    "bounds": (-0.15, -0.15, 0.15, 0.15),
                    "value": 0.2,
                    "shape": (101, 101),
                    "invalid": (
                        (slice(48, 53), slice(48, 53)),
                        (slice(0, 8), slice(0, 8)),
                        (slice(30, 70), slice(0, 3)),
                    ),
                }
            ],
            (0.0, 0.0),
            300.0,
        )
        self.assertTrue(valid.any())
        self.assertTrue((~valid).any())
        self.assertEqual(batch["x"].dtype, torch.float16)

    def test_adjacent_tile_boundary(self):
        self.assert_matches_reference(
            [
                {
                    "bounds": (-0.2, -0.2, 0.0, 0.2),
                    "value": 0.1,
                    "gradient": False,
                },
                {
                    "bounds": (0.0, -0.2, 0.2, 0.2),
                    "value": 0.1,
                    "gradient": False,
                },
            ],
            (0.0, 0.0),
            300.0,
        )

    def test_positive_overlap_and_later_fill(self):
        invalid = ((slice(12, 28), slice(28, 41)),)
        self.assert_matches_reference(
            [
                {
                    "bounds": (-0.2, -0.2, 0.1, 0.2),
                    "value": 0.1,
                    "shape": (40, 30),
                    "invalid": invalid,
                    "gradient": False,
                },
                {
                    "bounds": (0.0, -0.2, 0.2, 0.2),
                    "value": 0.1,
                    "shape": (40, 20),
                    "gradient": False,
                },
            ],
            (0.05, 0.0),
            250.0,
        )

    def test_antimeridian(self):
        self.assert_matches_reference(
            [
                {
                    "bounds": (179.7, -0.2, 180.0, 0.2),
                    "value": 0.1,
                    "shape": (40, 30),
                    "gradient": False,
                },
                {
                    "bounds": (-180.0, -0.2, -179.7, 0.2),
                    "value": 0.1,
                    "shape": (40, 30),
                    "gradient": False,
                },
            ],
            (179.99, 0.0),
            300.0,
        )

    def test_high_latitude_and_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            study_dir, catalog = make_cache_case(
                directory,
                [
                    {
                        "bounds": (-2.0, 79.0, 2.0, 81.0),
                        "value": 0.3,
                        "shape": (80, 80),
                    }
                ],
            )
            cache = AlphaEarthGPUCache(catalog, "cuda", load_workers=1)
            batch = {
                "alphaearth_group_id": torch.tensor([[0, 0]]),
                "alphaearth_center_deg": torch.tensor(
                    [[[0.0, 80.0], [0.0, 0.0]]], dtype=torch.float64
                ),
                "real_mask": torch.tensor([[True, False]]),
                "scale_features": torch.tensor(
                    [[math.log(500.0)]], dtype=torch.float32
                ),
            }
            add_query_geometry(batch, [(0.0, 80.0)], 500.0)
            cache.materialize(batch)
            expected, expected_valid = make_chip(
                study_dir, (0.0, 80.0), 500.0
            )[0]
            expected_valid = expected_valid.all(dim=0, keepdim=True)
            torch.testing.assert_close(batch["map_valid"][0, 0].cpu(), expected_valid)
            torch.testing.assert_close(
                batch["x"][0, 0].float().cpu()[:, expected_valid[0]],
                expected[:, expected_valid[0]],
                atol=2e-3,
                rtol=2e-3,
            )
            self.assertFalse(batch["map_valid"][0, 1].any())
            self.assertFalse(batch["x"][0, 1].any())

    def test_three_way_first_valid_ownership(self):
        bounds = (-1.0, -1.0, 1.0, 1.0)
        self.assert_matches_reference(
            [
                {
                    "bounds": bounds,
                    "value": 0.1,
                    "shape": (4, 4),
                    "invalid": ((slice(0, 1), slice(1, 3)),),
                },
                {
                    "bounds": bounds,
                    "value": 0.2,
                    "shape": (4, 4),
                    "invalid": ((slice(0, 1), slice(2, 3)),),
                },
                {"bounds": bounds, "value": 0.3, "shape": (4, 4)},
            ],
            (0.0, 0.5),
            1000.0,
        )


if __name__ == "__main__":
    unittest.main()
