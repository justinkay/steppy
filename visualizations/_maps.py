"""Local terrain backgrounds and probability transparency shared by the figures."""

import json
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource, ListedColormap
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from movebench.geometry import local_aeqd_crs, local_bounds_to_wgs84_parts
from movebench.layers.config import FixedStepSpec
from movebench.layers.constants import GEE_NODATA_SENTINEL
from movebench.layers.io import LayerIO
from movebench.layers.plan import Channel, LayerPlan
from movebench.rasters import reproject_to_meters


# PDF image compositing otherwise applies the basemap's scalar alpha twice.
plt.rcParams["image.composite_image"] = False


class RasterSources:
    """Explicit study locations and layer plans recorded with the figure inputs."""

    def __init__(self, filename):
        sources = json.loads(Path(filename).read_text())
        self.studies = sources["studies"]
        self.plans = {}
        for name, plan in sources["plans"].items():
            plan["channels"] = [Channel(**channel) for channel in plan["channels"]]
            if plan.get("step") is not None:
                plan["step"] = FixedStepSpec(**plan["step"])
            self.plans[name] = LayerPlan(**plan)

    @lru_cache(maxsize=256)
    def layers(self, timescale, study):
        return LayerIO(Path(self.studies[study]), self.plans[timescale])


def local_basemap(row, key, bounds, *, sources, color=False):
    """Use cached DEM and Landsat, as in MoveBench's prediction_examples notebook."""
    layer_io = sources.layers(key[0], key[2])
    geographic_bounds = local_bounds_to_wgs84_parts(row.longitude, row.latitude, bounds)[0]
    dem = layer_io.load_layer("dem", bounds_latlon=geographic_bounds)
    landsat = layer_io.load_layer("landsat", point_id=key[3])
    arrays, _, _ = reproject_to_meters(
        [dem, landsat],
        local_aeqd_crs(row.longitude, row.latitude),
        dst_width=400,
        dst_height=400,
        dst_transform=from_bounds(*bounds, 400, 400),
        resampling=Resampling.bilinear,
    )
    elevation = arrays[0][0]
    valid = np.isfinite(elevation) & (elevation > -9000)
    gray = np.ones_like(elevation)
    if valid.any():
        lo, hi = np.quantile(elevation[valid], [0.02, 0.98])
        filled = np.where(valid, elevation, np.median(elevation[valid]))
        shade = LightSource(azdeg=315, altdeg=45).hillshade(
            filled, dx=(bounds[2] - bounds[0]) / 400, dy=(bounds[3] - bounds[1]) / 400,
        )
        gray = 0.10 + 0.65 * shade + 0.25 * np.clip((filled - lo) / max(hi - lo, 1e-6), 0, 1)
        gray[~valid] = 1
    background = np.repeat(gray[..., None], 3, axis=-1) if color else gray
    rgb_indexes = [landsat.band_ids.index(f"landsat.{b}") for b in ["red", "green", "blue"]]
    rgb = np.moveaxis(arrays[1][rgb_indexes], 0, -1)
    valid_rgb = (np.isfinite(rgb) & (rgb > -1000)).all(axis=-1)
    if valid_rgb.any():
        lo, hi = np.quantile(rgb[valid_rgb], [0.02, 0.98])
        stretched = np.clip((rgb[valid_rgb] - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.85
        overlay = stretched if color else stretched @ [0.2126, 0.7152, 0.0722]
        background[valid_rgb] = 0.5 * background[valid_rgb] + 0.5 * overlay
    return background, dict(
        source=str(layer_io.study_dir / "rasters" / layer_io.plan.rasters_hash),
        layers=["dem", "landsat"], opacity=1.0 if color else 0.3,
        projection="observation-centered WGS84 AEQD",
        dem_coverage=float(valid.mean()), landsat_coverage=float(valid_rgb.mean()),
    )


def map_probability_cmap():
    colors = plt.get_cmap("Blues")(np.linspace(0, 1, 256))
    colors[:, 3] = np.minimum(1, 2 * np.linspace(0, 1, 256))
    cmap = ListedColormap(colors)
    cmap.set_under((1, 1, 1, 0))
    return cmap


def local_water_distance(row, key, bounds, *, sources, timescale="1h"):
    """Read cached water tiles, preferring the finer 1h tiles by default."""
    layer_io = sources.layers(timescale, key[2])
    root = layer_io.study_dir / "rasters" / layer_io.plan.rasters_hash
    if timescale == "1h" and key[0] != "1h" and not (root / "tiles/dist_water/index.json").exists():
        layer_io = sources.layers(key[0], key[2])
        root = layer_io.study_dir / "rasters" / layer_io.plan.rasters_hash
    metadata = json.loads((root / "tiles/dist_water/index.json").read_text())
    west, south, east, north = local_bounds_to_wgs84_parts(row.longitude, row.latitude, bounds)[0]
    distance = np.full((400, 400), np.nan, dtype=np.float32)
    # Warp directly into the panel; full-resolution continental mosaics can
    # exceed memory even though the displayed result is only 400 pixels wide.
    try:
        for tile in metadata["tiles"]:
            b = tile["bounds"]
            if b["min_lon"] > east or b["max_lon"] < west or b["min_lat"] > north or b["max_lat"] < south:
                continue
            with rasterio.open(root / "tiles/dist_water" / tile["file"]) as source:
                warped = np.full_like(distance, np.nan)
                reproject(
                    rasterio.band(source, 1), warped,
                    src_nodata=GEE_NODATA_SENTINEL, dst_nodata=np.nan,
                    dst_transform=from_bounds(*bounds, 400, 400),
                    dst_crs=local_aeqd_crs(row.longitude, row.latitude),
                    resampling=Resampling.nearest,
                )
                np.copyto(distance, warped, where=~np.isfinite(distance))
    except RasterioIOError:
        warnings.warn("Missing cached water tile; leaving the water overlay transparent.", RuntimeWarning)
        distance.fill(np.nan)
    return distance, dict(
        source=str(root / "tiles/dist_water"), raster_scale_m=metadata["scale"],
        layer="JRC historical maximum water extent (distance == 0)",
    )
