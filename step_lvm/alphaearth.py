"""
This is a GPU reimplementation of the entire rasterio/GDAL pipeline used for assembling batches of alphaearth layers -
 windowing, mosaicking, inverse projection, nodata handling, and bilinear resampling - so that we can preload all alphaearth
 data on the GPU and keep it there throughout training, assembling batches directly on the GPU. Thanks Codex..
"""


from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import rasterio
import torch
from movebench.geometry import lonlat_from_local_xy_m
from movebench.layers.constants import GEE_NODATA_SENTINEL


NUM_BANDS = 64


def alphaearth_query_geometry(centers_deg, pixel_size_m, output_hw):
    centers = np.asarray(centers_deg, dtype=np.float64)
    scales = np.asarray(pixel_size_m, dtype=np.float64)
    height, width = (int(value) for value in output_hw)
    rows = (height - 1) / 2.0 - np.arange(height, dtype=np.float64)
    cols = np.arange(width, dtype=np.float64) - (width - 1) / 2.0
    edge = np.linspace(-1.0, 1.0, 257)
    longitude = np.empty((len(centers), height, width), dtype=np.float64)
    latitude = np.empty_like(longitude)
    bounds = np.empty((len(centers), 4), dtype=np.float64)

    for start in range(0, len(centers), 32):
        stop = start + 32
        chunk_centers = centers[start:stop]
        chunk_scales = scales[start:stop]
        chunk_longitude, chunk_latitude = lonlat_from_local_xy_m(
            chunk_centers[:, 0, None, None],
            chunk_centers[:, 1, None, None],
            chunk_scales[:, None, None] * cols[None, None, :],
            chunk_scales[:, None, None] * rows[None, :, None],
        )

        edge_x = width * chunk_scales / 2.0
        edge_y = height * chunk_scales / 2.0
        ones = np.ones((len(chunk_scales), len(edge)))
        boundary_x = np.concatenate(
            (
                edge_x[:, None] * edge,
                edge_x[:, None] * edge,
                -edge_x[:, None] * ones,
                edge_x[:, None] * ones,
            ),
            axis=1,
        )
        boundary_y = np.concatenate(
            (
                edge_y[:, None] * ones,
                -edge_y[:, None] * ones,
                edge_y[:, None] * edge,
                edge_y[:, None] * edge,
            ),
            axis=1,
        )
        bound_longitude, bound_latitude = lonlat_from_local_xy_m(
            chunk_centers[:, 0, None],
            chunk_centers[:, 1, None],
            boundary_x,
            boundary_y,
        )
        center_lon = chunk_centers[:, 0]
        chunk_longitude = center_lon[:, None, None] + (
            chunk_longitude - center_lon[:, None, None] + 180.0
        ) % 360.0 - 180.0
        bound_longitude = center_lon[:, None] + (
            bound_longitude - center_lon[:, None] + 180.0
        ) % 360.0 - 180.0
        longitude[start:stop] = chunk_longitude
        latitude[start:stop] = chunk_latitude
        epsilon = 1e-10
        bounds[start:stop] = np.column_stack(
            (
                bound_longitude.min(axis=1) - epsilon,
                np.maximum(-90.0, bound_latitude.min(axis=1) - epsilon),
                bound_longitude.max(axis=1) + epsilon,
                np.minimum(90.0, bound_latitude.max(axis=1) + epsilon),
            )
        )
    return longitude, latitude, bounds


@dataclass(frozen=True)
class AlphaEarthTile:
    path: str
    bounds: tuple[float, float, float, float]
    order: int


@dataclass(frozen=True)
class AlphaEarthGroup:
    group_id: int
    study_id: str
    year: int | None
    tiles: tuple[AlphaEarthTile, ...]


@dataclass(frozen=True)
class AlphaEarthCatalog:
    groups: tuple[AlphaEarthGroup, ...]

    @classmethod
    def from_tile_directories(cls, tile_directories):
        groups = []
        for study_id, tile_dir in tile_directories:
            tile_dir = Path(tile_dir)
            annual = []
            for path in tile_dir.glob("index_*.json"):
                match = re.fullmatch(r"index_(\d+)\.json", path.name)
                if match:
                    annual.append((int(match.group(1)), path))
            indexes = sorted(annual) or (
                [(None, tile_dir / "index.json")]
                if (tile_dir / "index.json").exists()
                else []
            )
            for year, index_path in indexes:
                index = json.loads(index_path.read_text())
                tiles = []
                for order, tile in enumerate(index["tiles"]):
                    bounds = tile["bounds"]
                    tiles.append(
                        AlphaEarthTile(
                            path=str((tile_dir / tile["file"]).resolve()),
                            bounds=(
                                float(bounds["min_lon"]),
                                float(bounds["min_lat"]),
                                float(bounds["max_lon"]),
                                float(bounds["max_lat"]),
                            ),
                            order=order,
                        )
                    )
                groups.append(
                    AlphaEarthGroup(
                        group_id=len(groups),
                        study_id=str(study_id),
                        year=year,
                        tiles=tuple(tiles),
                    )
                )
        return cls(tuple(groups))

    def resolve_group_id(self, study_id, year):
        groups = [group for group in self.groups if group.study_id == study_id]
        if groups[0].year is None:
            return groups[0].group_id
        return min(
            groups,
            key=lambda group: (abs(group.year - int(year)), group.year),
        ).group_id

    @property
    def tile_count(self):
        return sum(len(group.tiles) for group in self.groups)


@dataclass(frozen=True)
class _TileRuntime:
    group_id: int
    tile: AlphaEarthTile
    value_offset: int
    mask_offset: int
    height: int
    width: int
    left: float
    bottom: float
    right: float
    top: float
    xres: float
    yres: float
    nodata: float | None

    @property
    def pixels(self):
        return self.height * self.width


def _read_header(entry):
    group_id, tile = entry
    with rasterio.open(tile.path) as source:
        return (
            group_id,
            tile,
            source.count,
            source.height,
            source.width,
            float(source.bounds.left),
            float(source.bounds.bottom),
            float(source.bounds.right),
            float(source.bounds.top),
            float(source.transform.a),
            float(-source.transform.e),
            source.nodata,
        )


def _decode_tile(runtime):
    with rasterio.open(runtime.tile.path) as source:
        values = source.read()
    valid = np.isfinite(values) & (values != GEE_NODATA_SENTINEL)
    if runtime.nodata is not None and math.isfinite(runtime.nodata):
        valid &= values != runtime.nodata
    if not np.array_equal(valid, np.broadcast_to(valid[:1], valid.shape)):
        raise ValueError(
            f"AlphaEarth bands have different validity: {runtime.tile.path}"
        )
    validity = valid[0]
    values[:, ~validity] = 0.0
    return values.astype(np.float16), validity


@torch.compile(dynamic=True)
def _route_tile(
    source_validity,
    source_x,
    source_y,
    xscale,
    yscale,
    merged,
    crop,
    mosaic_shape,
    source_window,
    region,
    coverage,
    nearest_coverage,
    row_offsets,
    col_offsets,
):
    base_x = torch.floor(source_x - 0.5).long()
    base_y = torch.floor(source_y - 0.5).long()
    delta_x = source_x - 0.5 - base_x
    delta_y = source_y - 0.5 - base_y

    def map_indices(col, row):
        merged_col = torch.floor(
            source_window[None, :, 0, None, None]
            + (col - region[None, :, 0, None, None] + 0.5)
            * source_window[None, :, 2, None, None]
        ).long()
        merged_row = torch.floor(
            source_window[None, :, 1, None, None]
            + (row - region[None, :, 1, None, None] + 0.5)
            * source_window[None, :, 3, None, None]
        ).long()
        tile_col = torch.where(
            merged[None, :, None, None], merged_col, col
        )
        tile_row = torch.where(
            merged[None, :, None, None], merged_row, row
        )
        direct_inside = (
            (tile_col >= crop[None, :, 0, None, None])
            & (tile_col < crop[None, :, 2, None, None])
            & (tile_row >= crop[None, :, 1, None, None])
            & (tile_row < crop[None, :, 3, None, None])
        )
        merged_inside = (
            (col >= region[None, :, 0, None, None])
            & (
                col
                < region[None, :, 0, None, None]
                + region[None, :, 2, None, None]
            )
            & (row >= region[None, :, 1, None, None])
            & (
                row
                < region[None, :, 1, None, None]
                + region[None, :, 3, None, None]
            )
            & (col >= 0)
            & (col < mosaic_shape[None, :, 0, None, None])
            & (row >= 0)
            & (row < mosaic_shape[None, :, 1, None, None])
        )
        inside = torch.where(
            merged[None, :, None, None], merged_inside, direct_inside
        )
        inside &= (
            (tile_col >= 0)
            & (tile_col < source_validity.shape[1])
            & (tile_row >= 0)
            & (tile_row < source_validity.shape[0])
        )
        return tile_col, tile_row, inside

    source_col = base_x[None] + col_offsets[:, None, None, None]
    source_row = base_y[None] + row_offsets[:, None, None, None]
    col, row, inside = map_indices(source_col, source_row)
    col.clamp_(0, source_validity.shape[1] - 1)
    row.clamp_(0, source_validity.shape[0] - 1)
    owned = inside & source_validity[row, col]
    available = owned & ~coverage
    weight = (
        (
            1.0
            - (
                (col_offsets[:, None, None, None] - delta_x[None])
                * xscale[None, :, None, None]
            ).abs()
        ).clamp_min(0.0)
        * (
            1.0
            - (
                (row_offsets[:, None, None, None] - delta_y[None])
                * yscale[None, :, None, None]
            ).abs()
        ).clamp_min(0.0)
        * available
    ).float()
    local_pixel = row * source_validity.shape[1] + col

    nearest_col, nearest_row, nearest_inside = map_indices(
        torch.floor(source_x).long()[None],
        torch.floor(source_y).long()[None],
    )
    nearest_col = nearest_col.squeeze(0).clamp_(
        0, source_validity.shape[1] - 1
    )
    nearest_row = nearest_row.squeeze(0).clamp_(
        0, source_validity.shape[0] - 1
    )
    nearest_inside = nearest_inside.squeeze(0)
    nearest = nearest_inside & source_validity[nearest_row, nearest_col]
    return (
        local_pixel,
        weight,
        coverage | owned,
        nearest_coverage | nearest,
    )


@torch.compile(dynamic=True)
def _gather_samples(values, pixels, weights):
    numerator = (
        values.view(-1, NUM_BANDS)[pixels].float() * weights[..., None]
    ).sum(dim=0).permute(0, 3, 1, 2)
    return numerator, weights.sum(dim=0)[:, None]


class AlphaEarthGPUCache:
    def __init__(self, catalog, device, load_workers=16):
        started = time.perf_counter()
        self.catalog = catalog
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("AlphaEarthGPUCache requires CUDA")

        entries = [
            (group.group_id, tile)
            for group in catalog.groups
            for tile in group.tiles
        ]
        with ThreadPoolExecutor(max_workers=load_workers) as executor:
            raw_headers = list(executor.map(_read_header, entries))
            runtimes = []
            value_offset = 0
            mask_offset = 0
            for (
                group_id,
                tile,
                count,
                height,
                width,
                left,
                bottom,
                right,
                top,
                xres,
                yres,
                nodata,
            ) in raw_headers:
                if count != NUM_BANDS:
                    raise ValueError(
                        f"expected {NUM_BANDS} AlphaEarth bands: {tile.path}"
                    )
                runtime = _TileRuntime(
                    group_id=group_id,
                    tile=tile,
                    value_offset=value_offset,
                    mask_offset=mask_offset,
                    height=height,
                    width=width,
                    left=left,
                    bottom=bottom,
                    right=right,
                    top=top,
                    xres=xres,
                    yres=yres,
                    nodata=nodata,
                )
                runtimes.append(runtime)
                value_offset += NUM_BANDS * runtime.pixels
                mask_offset += runtime.pixels

            self.values = torch.empty(
                value_offset, dtype=torch.float16, device=self.device
            )
            self.validity = torch.empty(
                mask_offset, dtype=torch.bool, device=self.device
            )
            decode_started = time.perf_counter()
            loaded = 0
            try:
                for start in range(0, len(runtimes), 32):
                    chunk = runtimes[start : start + 32]
                    for runtime, (values, validity) in zip(
                        chunk, executor.map(_decode_tile, chunk)
                    ):
                        self._value_view(runtime).copy_(
                            torch.from_numpy(values).permute(1, 2, 0).to(self.device)
                        )
                        self._mask_view(runtime).copy_(
                            torch.from_numpy(validity).to(self.device)
                        )
                        loaded += 1
            except Exception as exc:
                raise RuntimeError(
                    f"AlphaEarth cache load failed after {loaded}/{len(runtimes)} tiles"
                ) from exc

        self.decode_s = time.perf_counter() - decode_started
        self.runtimes = tuple(runtimes)
        self.group_tiles = tuple(
            tuple(
                index
                for index, runtime in enumerate(self.runtimes)
                if runtime.group_id == group.group_id
            )
            for group in catalog.groups
        )
        self.tile_count = len(self.runtimes)
        self.source_pixels = mask_offset
        self.compressed_bytes = sum(
            Path(runtime.tile.path).stat().st_size for runtime in self.runtimes
        )
        self.value_bytes = self.values.numel() * self.values.element_size()
        self.mask_bytes = self.validity.numel() * self.validity.element_size()
        self.total_s = time.perf_counter() - started
        print(
            {
                "alphaearth_gpu_cache": "ready",
                "tiles": self.tile_count,
                "source_pixels": self.source_pixels,
                "compressed_bytes": self.compressed_bytes,
                "value_bytes": self.value_bytes,
                "mask_bytes": self.mask_bytes,
                "decode_s": self.decode_s,
                "total_s": self.total_s,
            }
        )

    def _value_view(self, runtime):
        return self.values[
            runtime.value_offset : runtime.value_offset
            + NUM_BANDS * runtime.pixels
        ].view(runtime.height, runtime.width, NUM_BANDS)

    def _mask_view(self, runtime):
        return self.validity[
            runtime.mask_offset : runtime.mask_offset + runtime.pixels
        ].view(runtime.height, runtime.width)

    @staticmethod
    def _approximate_scanlines(longitude, latitude, xres, yres):
        exact = torch.stack(
            (
                longitude / xres[:, None, None],
                -latitude / yres[:, None, None],
            ),
            dim=0,
        )
        output = exact.clone()
        active = torch.ones_like(longitude[:, :, 0], dtype=torch.bool)

        def interpolate(start, count, rows):
            if count <= 5:
                return
            middle = start + (count - 1) // 2
            end = start + count - 1
            fraction = (middle - start) / (end - start)
            estimate = (
                exact[..., start]
                + fraction * (exact[..., end] - exact[..., start])
            )
            accepted = rows & (
                (estimate - exact[..., middle]).abs().sum(dim=0) <= 0.125
            )
            offsets = torch.linspace(
                0.0,
                1.0,
                count,
                dtype=torch.float64,
                device=exact.device,
            )
            line = (
                exact[..., start, None]
                + offsets
                * (exact[..., end] - exact[..., start])[..., None]
            )
            output[..., start : end + 1] = torch.where(
                accepted[None, :, :, None],
                line,
                output[..., start : end + 1],
            )
            rejected = rows & ~accepted
            first_count = middle - start
            interpolate(start, first_count, rejected)
            interpolate(middle, count - first_count, rejected)

        interpolate(0, longitude.shape[-1], active)
        return (
            output[0] * xres[:, None, None],
            -output[1] * yres[:, None, None],
        )

    def materialize(self, batch):
        group_ids = batch["alphaearth_group_id"].to(
            self.device, non_blocking=True
        )
        real_mask = batch["real_mask"].to(self.device, non_blocking=True).bool()
        batch_indices, timestep_indices = real_mask.nonzero(as_tuple=True)
        record_groups = group_ids[batch_indices, timestep_indices]
        longitude = batch.pop("alphaearth_longitude_deg").to(
            self.device, non_blocking=True
        )
        latitude = batch.pop("alphaearth_latitude_deg").to(
            self.device, non_blocking=True
        )
        bounds_gpu = batch.pop("alphaearth_bounds_deg").to(
            self.device, non_blocking=True
        )
        resolutions = torch.tensor(
            [
                (
                    self.runtimes[self.group_tiles[group_id][0]].xres,
                    self.runtimes[self.group_tiles[group_id][0]].yres,
                )
                for group_id in record_groups.tolist()
            ],
            dtype=torch.float64,
            device=self.device,
        )
        longitude, latitude = self._approximate_scanlines(
            longitude,
            latitude,
            resolutions[:, 0],
            resolutions[:, 1],
        )

        bounds = bounds_gpu.cpu()
        candidates = {}
        for record_index, (group_id, query_bounds) in enumerate(
            zip(record_groups.tolist(), bounds.tolist())
        ):
            matches = []
            for tile_index in self.group_tiles[group_id]:
                runtime = self.runtimes[tile_index]
                qleft, qbottom, qright, qtop = query_bounds
                left, bottom, right, top = runtime.tile.bounds
                for shift in (-360.0, 0.0, 360.0):
                    if (
                        left + shift <= qright
                        and right + shift >= qleft
                        and bottom <= qtop
                        and top >= qbottom
                    ):
                        matches.append((tile_index, shift))
                        break
            for tile_index, shift in matches:
                candidates.setdefault(tile_index, []).append(
                    (
                        record_index,
                        shift,
                        qleft,
                        qbottom,
                        qright,
                        qtop,
                        len(matches) > 1
                        and qleft >= -180.0
                        and qright <= 180.0,
                    )
                )

        count = len(batch_indices)
        height, width = longitude.shape[-2:]
        max_xradius = max(
            1,
            math.ceil(
                (
                    (bounds_gpu[:, 2] - bounds_gpu[:, 0])
                    / resolutions[:, 0]
                    / width
                ).max().item()
            ),
        )
        max_yradius = max(
            1,
            math.ceil(
                (
                    (bounds_gpu[:, 3] - bounds_gpu[:, 1])
                    / resolutions[:, 1]
                    / height
                ).max().item()
            ),
        )
        offsets = [
            (row_offset, col_offset)
            for row_offset in range(-max_yradius, max_yradius + 1)
            for col_offset in range(-max_xradius, max_xradius + 1)
        ]
        offset_index = {offset: index for index, offset in enumerate(offsets)}
        shape = (len(offsets), count, height, width)
        kernel_pixels = torch.zeros(
            shape, dtype=torch.int32, device=self.device
        )
        kernel_weights = torch.zeros(
            shape, dtype=torch.float32, device=self.device
        )
        kernel_coverage = torch.zeros(
            shape, dtype=torch.bool, device=self.device
        )
        nearest_coverage = torch.zeros(
            count, height, width, dtype=torch.bool, device=self.device
        )

        for tile_index in sorted(candidates):
            records = candidates[tile_index]
            runtime = self.runtimes[tile_index]
            record_indices = torch.tensor(
                [record[0] for record in records],
                dtype=torch.long,
                device=self.device,
            )
            metadata = torch.tensor(
                [record[1:] for record in records],
                dtype=torch.float64,
                device=self.device,
            )
            shifts = metadata[:, 0, None, None]
            query_bounds = metadata[:, 1:5]
            merged = metadata[:, 5].bool()
            direct_x = (
                longitude[record_indices] - shifts - runtime.left
            ) / runtime.xres
            direct_y = (
                runtime.top - latitude[record_indices]
            ) / runtime.yres
            source_x = torch.where(
                merged[:, None, None],
                (
                    longitude[record_indices]
                    - query_bounds[:, 0, None, None]
                )
                / runtime.xres,
                direct_x,
            )
            source_y = torch.where(
                merged[:, None, None],
                (
                    query_bounds[:, 3, None, None]
                    - latitude[record_indices]
                )
                / runtime.yres,
                direct_y,
            )
            source_width = (
                query_bounds[:, 2] - query_bounds[:, 0]
            ) / runtime.xres
            source_height = (
                query_bounds[:, 3] - query_bounds[:, 1]
            ) / runtime.yres
            mosaic_width = torch.round(source_width).long()
            mosaic_height = torch.round(source_height).long()
            xscale = width / torch.where(
                merged,
                torch.minimum(source_width, mosaic_width.double()),
                source_width,
            )
            yscale = height / torch.where(
                merged,
                torch.minimum(source_height, mosaic_height.double()),
                source_height,
            )
            for scales in (xscale, yscale):
                reciprocal = 1.0 / scales
                rounded = torch.floor(reciprocal + 0.5)
                scales.copy_(
                    torch.where(
                        (scales < 1.0)
                        & ((reciprocal - rounded).abs() < 0.05),
                        1.0 / rounded,
                        scales,
                    ).clamp_max(1.0)
                )
            four_samples = (xscale >= 0.95) & (yscale >= 0.95)
            xscale = torch.where(four_samples, 1.0, xscale)
            yscale = torch.where(four_samples, 1.0, yscale)
            xradius = math.ceil(1.0 / xscale.min().item())
            yradius = math.ceil(1.0 / yscale.min().item())
            crop = torch.stack(
                (
                    torch.floor(
                        (
                            query_bounds[:, 0]
                            - metadata[:, 0]
                            - runtime.left
                        )
                        / runtime.xres
                    ),
                    torch.floor(
                        (runtime.top - query_bounds[:, 3])
                        / runtime.yres
                    ),
                    torch.ceil(
                        (
                            query_bounds[:, 2]
                            - metadata[:, 0]
                            - runtime.left
                        )
                        / runtime.xres
                    ),
                    torch.ceil(
                        (runtime.top - query_bounds[:, 1])
                        / runtime.yres
                    ),
                ),
                dim=1,
            ).long()
            crop[:, 2] = torch.maximum(crop[:, 2], crop[:, 0] + 2)
            crop[:, 3] = torch.maximum(crop[:, 3], crop[:, 1] + 2)
            tile_left = runtime.left + metadata[:, 0]
            intersection_left = torch.maximum(
                tile_left, query_bounds[:, 0]
            )
            intersection_right = torch.minimum(
                runtime.right + metadata[:, 0],
                query_bounds[:, 0] + mosaic_width * runtime.xres,
            )
            intersection_top = torch.minimum(
                torch.full_like(tile_left, runtime.top),
                query_bounds[:, 3],
            )
            intersection_bottom = torch.maximum(
                torch.full_like(tile_left, runtime.bottom),
                query_bounds[:, 3] - mosaic_height * runtime.yres,
            )
            source_window_left = (
                intersection_left - tile_left
            ) / runtime.xres
            source_window_top = (
                runtime.top - intersection_top
            ) / runtime.yres
            region = torch.stack(
                (
                    torch.floor(
                        (intersection_left - query_bounds[:, 0])
                        / runtime.xres
                        + 0.1
                    ),
                    torch.floor(
                        (query_bounds[:, 3] - intersection_top)
                        / runtime.yres
                        + 0.1
                    ),
                    torch.floor(
                        (intersection_right - intersection_left)
                        / runtime.xres
                        + 0.5
                    ),
                    torch.floor(
                        (intersection_top - intersection_bottom)
                        / runtime.yres
                        + 0.5
                    ),
                ),
                dim=1,
            ).long()
            source_window = torch.stack(
                (
                    source_window_left,
                    source_window_top,
                    (intersection_right - intersection_left)
                    / runtime.xres
                    / region[:, 2].clamp_min(1),
                    (intersection_top - intersection_bottom)
                    / runtime.yres
                    / region[:, 3].clamp_min(1),
                ),
                dim=1,
            )
            mosaic_shape = torch.stack(
                (mosaic_width, mosaic_height), dim=1
            )

            tile_offsets = [
                (row_offset, col_offset)
                for row_offset in range(-yradius, yradius + 1)
                for col_offset in range(-xradius, xradius + 1)
            ]
            offset_indices = torch.tensor(
                [offset_index[offset] for offset in tile_offsets],
                dtype=torch.long,
                device=self.device,
            )
            offset_tensor = torch.tensor(
                tile_offsets, dtype=torch.long, device=self.device
            )
            route_index = (
                offset_indices[:, None],
                record_indices[None, :],
            )
            (
                local_pixels,
                tile_weights,
                tile_coverage,
                tile_nearest_coverage,
            ) = _route_tile(
                self._mask_view(runtime),
                source_x,
                source_y,
                xscale,
                yscale,
                merged,
                crop,
                mosaic_shape,
                source_window,
                region,
                kernel_coverage[route_index],
                nearest_coverage[record_indices],
                offset_tensor[:, 0],
                offset_tensor[:, 1],
            )
            selected = tile_weights > 0
            kernel_pixels[route_index] = torch.where(
                selected,
                (local_pixels + runtime.mask_offset).int(),
                kernel_pixels[route_index],
            )
            kernel_weights[route_index] = torch.where(
                selected,
                tile_weights,
                kernel_weights[route_index],
            )
            kernel_coverage[route_index] = tile_coverage
            nearest_coverage.index_copy_(
                0, record_indices, tile_nearest_coverage
            )

        numerator, denominator = _gather_samples(
            self.values, kernel_pixels, kernel_weights
        )
        valid = (denominator > 0) & nearest_coverage[:, None]
        values = torch.where(
            valid,
            numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny),
            0.0,
        ).half()
        batch_size, timesteps = real_mask.shape
        output = torch.zeros(
            batch_size,
            timesteps,
            NUM_BANDS,
            height,
            width,
            dtype=torch.float16,
            device=self.device,
        )
        output_valid = torch.zeros(
            batch_size,
            timesteps,
            1,
            height,
            width,
            dtype=torch.bool,
            device=self.device,
        )
        output[batch_indices, timestep_indices] = values
        output_valid[batch_indices, timestep_indices] = valid
        batch["x"] = output.contiguous()
        batch["map_valid"] = output_valid.contiguous()
        return batch
