"""Measured land cover from ESA WorldCover 2021 (10 m), for sites and grid cells alike.

Why this exists
---------------
The vegetation feeding root cohesion was not measured. The 491 sites carry an
elevation/slope treeline model (labelled MODELLED_PROXY), and a script written on
2026-10-30 put a different formula on all 590,611 grid cells and labelled it satellite
data. Scored against WorldCover, that formula called forest (canopy >= 10 m) where the
ground is grass, crop or built-up at 32% of the sites and ~12.5% of the grid cells,
and almost never missed real forest - an error that only ever adds root strength.

WorldCover is the measured replacement for "what covers this ground": a 10 m land-cover
classification from Sentinel-1 and Sentinel-2, published by ESA as public
Cloud-Optimised GeoTIFFs. Reads are windowed (/vsicurl/), so no tile is downloaded whole.

Footprint
---------
A site and a grid cell are sampled the same way: a 9 x 9 lattice of WorldCover pixels,
30 m apart, inside the 240 m square centred on the coordinate. 81 samples give each
class fraction to about +/-1%, and using the cell size for sites too means a site and
the grid cell containing it see the same ground.

Classes (WorldCover v200 legend): 10 tree, 20 shrub, 30 grass, 40 crop, 50 built-up,
60 bare/sparse, 70 snow/ice, 80 water, 90 wetland, 95 mangrove, 100 moss/lichen;
0 is nodata. Fractions are over valid (non-zero) samples; a footprint with no valid
sample is absent (NaN), never filled.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SOURCE_NAME = "ESA WorldCover 2021 v200 (10 m)"
SOURCE_DOI = "doi:10.5281/zenodo.7254221"
LICENCE = "CC-BY-4.0"
TILE_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
            "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
PIXEL_DEG = 1.0 / 12000.0

FOOTPRINT_M = 240.0
LATTICE_N = 9                      # 9 x 9 = 81 samples, 30 m apart

#: Output field -> WorldCover class codes it counts.
CLASS_GROUPS: Dict[str, Tuple[int, ...]] = {
    "worldcover_tree_fraction": (10,),
    "worldcover_shrub_fraction": (20,),
    "worldcover_grass_fraction": (30,),
    "worldcover_crop_fraction": (40,),
    "worldcover_built_fraction": (50,),
    "worldcover_bare_fraction": (60,),
    "worldcover_snow_ice_fraction": (70,),
    "worldcover_water_fraction": (80,),
    "worldcover_other_fraction": (90, 95, 100),
}

METHOD = (f"fraction of a {LATTICE_N}x{LATTICE_N} lattice of 10 m pixels, "
          f"{FOOTPRINT_M / (LATTICE_N - 1):.0f} m apart, inside the {FOOTPRINT_M:.0f} m "
          f"square centred on the coordinate; nodata excluded")


def tile_for(lat: float, lon: float) -> str:
    """WorldCover tile name: 3-degree tiles named by their south-west corner."""
    la = int(math.floor(lat / 3.0) * 3)
    lo = int(math.floor(lon / 3.0) * 3)
    ns = "N" if la >= 0 else "S"
    ew = "E" if lo >= 0 else "W"
    return f"{ns}{abs(la):02d}{ew}{abs(lo):03d}"


def lattice_offsets_deg(lat: float) -> Tuple[np.ndarray, np.ndarray]:
    """Degree offsets (dlat, dlon) of the sampling lattice around a centre at ``lat``."""
    half = FOOTPRINT_M / 2.0
    steps = np.linspace(-half, half, LATTICE_N)
    dlat = steps / 111_320.0
    dlon = steps / (111_320.0 * max(0.15, math.cos(math.radians(lat))))
    gy, gx = np.meshgrid(dlat, dlon, indexing="ij")
    return gy.ravel(), gx.ravel()


def class_fractions(samples: np.ndarray) -> Dict[str, np.ndarray]:
    """Fractions per class group from an (n_points, n_samples) array of class codes."""
    valid = samples > 0
    n_valid = valid.sum(axis=1).astype(np.float64)
    out: Dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for field, codes in CLASS_GROUPS.items():
            hits = np.isin(samples, codes).sum(axis=1).astype(np.float64)
            frac = np.where(n_valid > 0, hits / n_valid, np.nan)
            out[field] = frac.astype(np.float32)
    out["worldcover_valid_fraction"] = (n_valid / samples.shape[1]).astype(np.float32)
    return out


def _open(tile: str):
    import rasterio
    return rasterio.open("/vsicurl/" + TILE_URL.format(tile=tile))


def sample_points(lats: Sequence[float], lons: Sequence[float],
                  strip_rows: int = 4096, sparse: bool = False) -> Dict[str, np.ndarray]:
    """Class fractions for many coordinates, reading each tile in row strips.

    Coordinates are grouped by tile; within a tile the bounding window of all their
    lattices is read in strips of ``strip_rows`` pixel rows, so memory stays bounded and
    neighbouring coordinates share the same reads.
    """
    from rasterio.windows import Window

    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    n = lats.size
    samples = np.zeros((n, LATTICE_N * LATTICE_N), dtype=np.uint8)

    # Lattice coordinates for every point (n, 81).
    half_lat = (FOOTPRINT_M / 2.0) / 111_320.0
    steps = np.linspace(-1.0, 1.0, LATTICE_N)
    coslat = np.maximum(0.15, np.cos(np.radians(lats)))
    half_lon = (FOOTPRINT_M / 2.0) / (111_320.0 * coslat)
    gy, gx = np.meshgrid(steps, steps, indexing="ij")
    plat = lats[:, None] + gy.ravel()[None, :] * half_lat
    plon = lons[:, None] + gx.ravel()[None, :] * half_lon[:, None]

    tiles = np.array([tile_for(a, b) for a, b in zip(lats, lons)])
    for tile in sorted(set(tiles.tolist())):
        idx = np.where(tiles == tile)[0]
        with _open(tile) as src:
            # pixel row/col of every lattice sample
            rows = np.floor((src.bounds.top - plat[idx]) / PIXEL_DEG).astype(np.int64)
            cols = np.floor((plon[idx] - src.bounds.left) / PIXEL_DEG).astype(np.int64)
            inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
            if not inside.any():
                continue
            if sparse:
                # Scattered sites: one small window per footprint. The strip path below
                # reads the bounding window of every site in the tile - most of the tile.
                sub = samples[idx]
                for j in range(len(idx)):
                    m = inside[j]
                    if not m.any():
                        continue
                    r0, r1 = int(rows[j][m].min()), int(rows[j][m].max()) + 1
                    c0, c1 = int(cols[j][m].min()), int(cols[j][m].max()) + 1
                    block = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
                    sub[j][m] = block[rows[j][m] - r0, cols[j][m] - c0]
                samples[idx] = sub
                continue
            c0, c1 = int(cols[inside].min()), int(cols[inside].max()) + 1
            r_lo, r_hi = int(rows[inside].min()), int(rows[inside].max()) + 1
            for s0 in range(r_lo, r_hi, strip_rows):
                s1 = min(s0 + strip_rows, r_hi)
                in_strip = inside & (rows >= s0) & (rows < s1)
                if not in_strip.any():
                    continue
                block = src.read(1, window=Window(c0, s0, c1 - c0, s1 - s0))
                sub = samples[idx]
                sub[in_strip] = block[rows[in_strip] - s0, cols[in_strip] - c0]
                samples[idx] = sub
    return class_fractions(samples)


def provenance(fetched_utc: float, tile: Optional[str] = None) -> Dict[str, object]:
    return {
        "source": SOURCE_NAME,
        "url": TILE_URL.format(tile=tile) if tile else TILE_URL,
        "doi": SOURCE_DOI,
        "licence": LICENCE,
        "method": METHOD,
        "fetched_utc": fetched_utc,
    }
