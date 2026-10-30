"""Measured canopy height and NDVI for sites and grid cells, from public remote sensing.

Replaces the vegetation that fed root cohesion, which was never measured: the 491 sites
carried an elevation/slope treeline model, and a 2026-10-30 script put another formula on
all 590,611 grid cells labelled as satellite data. Scored against ESA WorldCover, the
formula called forest where the ground is grass, crop or built-up at 32% of sites, and
almost never missed real forest - an error that only ever adds root strength.

Root cohesion keeps its existing, calibrated form - c_root = 12 * NDVI^1.4 * clip(H/15,
0.1, 1.5) below 4,300 m - and only its two inputs change, from formulas to measurements.

Canopy height - Meta / WRI High Resolution Canopy Height 2024 (1 m)
--------------------------------------------------------------------
Tolan et al. 2024 (Remote Sensing of Environment), CC-BY-4.0, public on AWS. A canopy
height model derived from Maxar imagery with a network trained on airborne lidar and
GEDI. Tiles are 65,536^2 pixels at 1.19 m in EPSG:3857, stored as single-row strips with
no overview pyramid, so a window costs every row it spans. The sampler therefore reads
only the rows of its sampling lattice. (ETH Global Canopy Height 2020 was the first
choice; its direct tile links now redirect to the ETH Research Collection landing page,
which rate-limits and cannot be range-read.)

NDVI - Copernicus Sentinel-2 L2A, dry season, via Element84 Earth Search
------------------------------------------------------------------------
Public COGs with a 2/4/8/16 overview pyramid. NDVI = (B08 - B04)/(B08 + B04), clouds,
cloud shadow, snow and saturated pixels masked with the scene classification layer.

The offset trap, measured on scene S2C_44RNT_20251108: Element84 has already removed the
L2A +1000 BOA offset (``earthsearch:boa_offset_applied: true``) but the asset metadata
still advertises ``offset: -0.1``. Applying it subtracts the offset twice, red goes
negative, and NDVI comes out at 1.39 - impossible. Taken correctly, that grass slope
(glc_379) is 0.44. This module never applies an offset Element84 has already removed.

Footprint and provenance
------------------------
Sites and cells share the 240 m footprint of the valley grid, so a site and the cell
containing it see the same ground. A footprint with no valid sample is absent (NaN),
never filled.
"""

from __future__ import annotations

import json
import math
import threading
import time
import warnings
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
FOOTPRINT_M = 240.0

# ---------------------------------------------------------------------------
# Canopy height
# ---------------------------------------------------------------------------

CANOPY_SOURCE = "Meta/WRI High Resolution Canopy Height 2024 (1 m), Tolan et al. 2024"
CANOPY_LICENCE = "CC-BY-4.0"
CANOPY_TILE_URL = ("https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/"
                   "alsgedi_global_v6_float/chm/{quadkey}.tif")
CANOPY_INDEX_URL = ("https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/"
                    "alsgedi_global_v6_float/tiles.geojson")
CANOPY_INDEX_PATH = DATA_DIR / "processed" / "meta_chm_tiles_nepal.geojson"
#: Pixels taller than this count toward canopy cover.
CANOPY_COVER_THRESHOLD_M = 5.0


def lattice(lats: np.ndarray, lons: np.ndarray, n: int,
            footprint_m: float = FOOTPRINT_M) -> Tuple[np.ndarray, np.ndarray]:
    """(len, n*n) arrays of lattice lat/lon inside each 240 m footprint."""
    steps = np.linspace(-1.0, 1.0, n)
    gy, gx = np.meshgrid(steps, steps, indexing="ij")
    half_lat = (footprint_m / 2.0) / 111_320.0
    half_lon = (footprint_m / 2.0) / (111_320.0 * np.maximum(0.15, np.cos(np.radians(lats))))
    return (lats[:, None] + gy.ravel()[None, :] * half_lat,
            lons[:, None] + gx.ravel()[None, :] * half_lon[:, None])


_TRANSFORMERS: Dict[str, Any] = {}


def _to_crs(crs, lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised EPSG:4326 -> crs (pyproj, cached per CRS)."""
    from pyproj import Transformer
    key = str(crs)
    if key not in _TRANSFORMERS:
        _TRANSFORMERS[key] = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = _TRANSFORMERS[key].transform(np.asarray(lon), np.asarray(lat))
    return np.asarray(x), np.asarray(y)


def load_canopy_index(window=(79.0, 26.0, 89.5, 31.0)) -> List[Dict[str, Any]]:
    """Meta CHM tiles intersecting Nepal (fetched once from the public index, cached)."""
    from shapely.geometry import box, shape

    if CANOPY_INDEX_PATH.exists():
        feats = json.loads(CANOPY_INDEX_PATH.read_text(encoding="utf-8"))["features"]
    else:
        with urllib.request.urlopen(CANOPY_INDEX_URL, timeout=180) as resp:  # noqa: S310
            allf = json.loads(resp.read().decode("utf-8"))["features"]
        aoi = box(*window)
        feats = [f for f in allf if shape(f["geometry"]).intersects(aoi)]
        CANOPY_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        CANOPY_INDEX_PATH.write_text(json.dumps({"type": "FeatureCollection",
                                                 "features": feats}), encoding="utf-8")
    return feats


def _assign_tiles(lats: np.ndarray, lons: np.ndarray, index) -> np.ndarray:
    from shapely import STRtree, points

    geoms = [__import__("shapely.geometry", fromlist=["shape"]).shape(f["geometry"]) for f in index]
    names = [f["properties"]["tile"] for f in index]
    tree = STRtree(geoms)
    pts = points(lons, lats)
    out = np.full(lats.size, "", dtype=object)
    pi, gi = tree.query(pts, predicate="within")
    out[pi] = np.asarray(names, dtype=object)[gi]
    return out


def sample_canopy(lats: Sequence[float], lons: Sequence[float], lattice_n: int = 9,
                  threads: int = 4) -> Dict[str, np.ndarray]:
    """Mean canopy height (m) and canopy cover (>5 m) over each 240 m footprint.

    Reads only the image rows the lattice needs; each row is one strip of the file.
    """
    import rasterio
    from rasterio.windows import Window

    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    plat, plon = lattice(lats, lons, lattice_n)
    samples = np.full(plat.shape, np.nan, dtype=np.float32)
    tiles = _assign_tiles(lats, lons, load_canopy_index())

    for tile in sorted(set(t for t in tiles.tolist() if t)):
        idx = np.where(tiles == tile)[0]
        url = "/vsicurl/" + CANOPY_TILE_URL.format(quadkey=tile)
        with rasterio.open(url) as src:
            crs, tr, W, H = src.crs, src.transform, src.width, src.height
        x, y = _to_crs(crs, plon[idx].ravel(), plat[idx].ravel())
        cols, rows = (~tr) * (x, y)
        rows = np.floor(rows).astype(np.int64)
        cols = np.floor(cols).astype(np.int64)
        flat = np.where((rows >= 0) & (rows < H) & (cols >= 0) & (cols < W))[0]
        order = flat[np.argsort(rows[flat], kind="stable")]
        srows = rows[order]
        uniq, starts = np.unique(srows, return_index=True)
        ends = np.append(starts[1:], srows.size)
        out_flat = np.full(rows.size, np.nan, dtype=np.float32)

        def read_rows(job):
            with rasterio.open(url) as s2:          # one handle per thread
                for k in job:
                    r = int(uniq[k])
                    line = s2.read(1, window=Window(0, r, W, 1))[0]
                    sel = order[starts[k]:ends[k]]
                    out_flat[sel] = line[cols[sel]]   # disjoint slices: no lock needed

        jobs = [range(i, uniq.size, threads) for i in range(threads)]
        with ThreadPoolExecutor(max_workers=threads) as ex:
            list(ex.map(read_rows, jobs))
        samples[idx] = out_flat.reshape(len(idx), -1)

    valid = np.isfinite(samples)
    n_valid = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_h = np.where(n_valid > 0, np.nansum(samples, axis=1) / n_valid, np.nan)
        cover = np.where(n_valid > 0,
                         np.nansum(samples > CANOPY_COVER_THRESHOLD_M, axis=1) / n_valid, np.nan)
    return {"canopy_height_m": mean_h.astype(np.float32),
            "canopy_cover_fraction": cover.astype(np.float32),
            "canopy_valid_fraction": (n_valid / samples.shape[1]).astype(np.float32),
            "canopy_tile": tiles}


# ---------------------------------------------------------------------------
# NDVI
# ---------------------------------------------------------------------------

NDVI_SOURCE = "Copernicus Sentinel-2 L2A via Element84 Earth Search"
NDVI_LICENCE = "Copernicus open licence"
STAC_URL = "https://earth-search.aws.element84.com/v1/search"
def dry_season_window(today=None) -> Tuple[str, str]:
    """The most recent COMPLETED post-monsoon window: 15 Oct (year-1) to 31 Jan (year).

    Post-monsoon to mid-winter has the clearest skies of the year and comes before deep
    snow at mid elevations. Rolling it means an annual re-run measures the latest season
    instead of re-reading 2025-26 forever.
    """
    from datetime import date, datetime, timezone
    d = today or datetime.now(timezone.utc).date()
    y = d.year if d >= date(d.year, 2, 1) else d.year - 1
    return (f"{y - 1}-10-15T00:00:00Z", f"{y}-01-31T23:59:59Z")


#: Evaluated at import, so a long-lived process uses one consistent window.
NDVI_WINDOW = dry_season_window()
NDVI_MAX_CLOUD = 10.0
NDVI_SCENES_PER_TILE = 3
#: Scene-classification classes kept: dark area, vegetation, bare, water, unclassified.
SCL_VALID = (2, 4, 5, 6, 7)


def search_scenes(bbox: Tuple[float, float, float, float], window=NDVI_WINDOW,
                  max_cloud: float = NDVI_MAX_CLOUD) -> List[Dict[str, Any]]:
    """All low-cloud L2A scenes over a bbox, paged."""
    body = {"collections": ["sentinel-2-l2a"], "bbox": list(bbox),
            "datetime": f"{window[0]}/{window[1]}",
            "query": {"eo:cloud_cover": {"lt": max_cloud}}, "limit": 100}
    items, url, payload = [], STAC_URL, json.dumps(body).encode()
    for _ in range(50):
        req = urllib.request.Request(url, data=payload, method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
            page = json.loads(resp.read().decode("utf-8"))
        items.extend(page.get("features", []))
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        url = nxt["href"]
        payload = json.dumps(nxt.get("body", body)).encode() if nxt.get("method", "POST") == "POST" else None
        time.sleep(0.5)                      # polite paging
    return items


def best_scenes_by_tile(items: Iterable[Dict[str, Any]],
                        per_tile: int = NDVI_SCENES_PER_TILE) -> Dict[str, List[Dict[str, Any]]]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        p = it["properties"]
        tile = p.get("s2:mgrs_tile") or (str(p.get("mgrs:utm_zone", "")) +
                                          str(p.get("mgrs:latitude_band", "")) +
                                          str(p.get("mgrs:grid_square", "")))
        by.setdefault(tile, []).append(it)
    def rank(i):
        # Coverage first: a cloud-free scene from the edge of a swath can be mostly nodata
        # over its tile, and ranking it first left forest sites with no NDVI at all.
        p = i["properties"]
        return (round(p.get("s2:nodata_pixel_percentage", 100.0) / 5.0),
                p.get("eo:cloud_cover", 100.0))
    return {t: sorted(v, key=rank)[:per_tile] for t, v in by.items()}


def ndvi_from_dn(red: np.ndarray, nir: np.ndarray, offset_applied: bool,
                 baseline: Optional[str]) -> np.ndarray:
    """NDVI from L2A digital numbers, removing the BOA offset at most once.

    NDVI is a ratio, so the 1e-4 scale cancels; only the additive offset matters. When
    Element84 has already removed it, the DNs are used as they are.
    """
    r = red.astype(np.float64)
    n = nir.astype(np.float64)
    if not offset_applied:
        try:
            if baseline is not None and float(baseline) >= 4.0:
                r, n = r - 1000.0, n - 1000.0
        except ValueError:
            pass
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (n - r) / (n + r)
    out[(r <= 0) | (n <= 0) | ~np.isfinite(out) | (np.abs(out) > 1.0)] = np.nan
    return out


def _scene_ndvi_at(item: Dict[str, Any], plat: np.ndarray, plon: np.ndarray,
                   decimate: int, sparse: bool) -> np.ndarray:
    """NDVI at lattice points from one scene; NaN where masked or outside the scene.

    ``sparse`` (scattered sites): one small window per footprint. Otherwise (grid cells):
    one window over every footprint the scene covers, read from the overview pyramid.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    p = item["properties"]
    out = np.full(plat.shape, np.nan, dtype=np.float64)
    hrefs = {k: item["assets"][k]["href"] for k in ("red", "nir", "scl")}
    with rasterio.open("/vsicurl/" + hrefs["red"]) as s:
        crs, tr, W, H = s.crs, s.transform, s.width, s.height
    x, y = _to_crs(crs, plon.ravel(), plat.ravel())
    cols, rows = (~tr) * (x, y)
    rows = np.floor(rows).astype(np.int64).reshape(plat.shape)
    cols = np.floor(cols).astype(np.int64).reshape(plat.shape)
    inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    hit = np.where(inside.any(axis=1))[0]
    if hit.size == 0:
        return out
    offset_applied = bool(p.get("earthsearch:boa_offset_applied", False))
    baseline = p.get("s2:processing_baseline")
    handles = {k: rasterio.open("/vsicurl/" + h) for k, h in hrefs.items()}
    try:
        groups = [hit[i:i + 1] for i in range(hit.size)] if sparse else [hit]
        for g in groups:
            m = inside[g]
            r0, r1 = int(rows[g][m].min()), int(rows[g][m].max()) + 1
            c0, c1 = int(cols[g][m].min()), int(cols[g][m].max()) + 1
            shape = (max(1, -(-(r1 - r0) // decimate)), max(1, -(-(c1 - c0) // decimate)))
            bands = {}
            for k, s in handles.items():
                fy, fx = s.height / H, s.width / W          # SCL is 20 m natively
                win = Window(c0 * fx, r0 * fy, (c1 - c0) * fx, (r1 - r0) * fy)
                bands[k] = s.read(1, window=win, out_shape=shape, resampling=Resampling.nearest)
            ry = np.clip(((rows[g] - r0) * shape[0]) // max(1, r1 - r0), 0, shape[0] - 1)
            cx = np.clip(((cols[g] - c0) * shape[1]) // max(1, c1 - c0), 0, shape[1] - 1)
            red, nir, scl = (bands[k][ry, cx] for k in ("red", "nir", "scl"))
            nd = ndvi_from_dn(red, nir, offset_applied, baseline)
            nd[~np.isin(scl, SCL_VALID) | ~m] = np.nan
            out[g] = nd
    finally:
        for s in handles.values():
            s.close()
    return out


def sample_ndvi(lats: Sequence[float], lons: Sequence[float], scenes_by_tile,
                lattice_n: int = 9, decimate: int = 2, sparse: bool = True) -> Dict[str, Any]:
    """Dry-season NDVI per 240 m footprint: footprint mean per scene, median over scenes.

    ``decimate`` reads the scene's overview (2 -> 20 m, 4 -> 40 m). Every scene that
    covers a footprint contributes; clouds, shadow and snow are masked per pixel.
    """
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    plat, plon = lattice(lats, lons, lattice_n)
    per_scene: List[np.ndarray] = []
    used: List[str] = []
    for tile, scenes in sorted(scenes_by_tile.items()):
        for it in scenes:
            nd = _scene_ndvi_at(it, plat, plon, decimate, sparse)
            if not np.isfinite(nd).any():
                continue
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # footprints outside this scene
                fp = np.nanmean(nd, axis=1)
            if np.isfinite(fp).any():
                per_scene.append(fp)
                used.append(it["id"])
    if not per_scene:
        return {"ndvi": np.full(lats.size, np.nan, dtype=np.float32), "n_scenes": np.zeros(lats.size, np.int16), "scenes": []}
    stack = np.vstack(per_scene)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # footprints no scene covered
        med = np.nanmedian(stack, axis=0)
    return {"ndvi": med.astype(np.float32),
            "n_scenes": np.isfinite(stack).sum(axis=0).astype(np.int16),
            "scenes": used}
