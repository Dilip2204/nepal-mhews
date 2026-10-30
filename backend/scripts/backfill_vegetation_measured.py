#!/usr/bin/env python3
"""Backfill MEASURED vegetation - land cover, canopy height, NDVI - for sites and grid.

Replaces the vegetation that fed root cohesion, which was never measured (see
app/ingestion/vegetation_remote_sensing.py). Three public products, the same 240 m
footprint for sites and cells:

  land cover     ESA WorldCover 2021 v200, 10 m        app/ingestion/landcover_worldcover.py
  canopy height  Meta/WRI High Res. Canopy Height, 1 m app/ingestion/vegetation_remote_sensing.py
  NDVI           Sentinel-2 L2A, dry season 2025-26   app/ingestion/vegetation_remote_sensing.py

Stage first, apply second - both caches are live:

  * data/real_site_features.json is read by the orchestrator on EVERY cycle without a
    restart (environmental_features' cache-first branch), so writing it changes alerting
    immediately.
  * data/valley_grid_terrain/*.npz feed the valley-grid physics the API serves.

  --points-stage FILE      sample every coordinate in real_site_features.json -> FILE
  --grid-stage DIR         sample every grid cell -> DIR/<corridor>.npz (copies)
  --apply-points FILE      merge a staged points file into real_site_features.json
  --apply-grid DIR         write the staged vegetation columns into the live corridor files

A value that cannot be measured is never invented. For sites it is simply not written
(the existing MODELLED_PROXY stays, labelled as such). For cells, which the physics needs
dense, the previous value is kept and that cell's vegetation_provenance says
MODELLED_PROXY; measured cells say MEASURED_REMOTE_SENSING.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
for _k, _d in (("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"), ("GDAL_HTTP_TIMEOUT", "60"),
               ("VSI_CACHE", "TRUE"), ("GDAL_CACHEMAX", "512"), ("GDAL_HTTP_MAX_RETRY", "4"),
               ("GDAL_HTTP_RETRY_DELAY", "2")):
    os.environ.setdefault(_k, _d)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.ingestion import landcover_worldcover as wc  # noqa: E402
from app.ingestion import vegetation_remote_sensing as vrs  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
FEATURES = DATA / "real_site_features.json"
GRID_DIR = DATA / "valley_grid_terrain"
NEPAL_BBOX = (79.9, 26.3, 88.3, 30.5)

MEASURED = "MEASURED_REMOTE_SENSING"
PROXY = "MODELLED_PROXY"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scene_catalogue():
    """Low-cloud dry-season scenes over Nepal, best 3 per MGRS tile (coverage first)."""
    items = []
    # The STAC API pages poorly over one huge bbox; query in 2-degree longitude bands.
    for lo in np.arange(NEPAL_BBOX[0], NEPAL_BBOX[2], 2.0):
        items += vrs.search_scenes((float(lo), NEPAL_BBOX[1], float(min(lo + 2.0, NEPAL_BBOX[2])),
                                    NEPAL_BBOX[3]))
    uniq = {it["id"]: it for it in items}
    best = vrs.best_scenes_by_tile(uniq.values())
    log(f"scene catalogue: {len(uniq)} scenes, {len(best)} MGRS tiles, "
        f"{sum(len(v) for v in best.values())} selected")
    return best


def provenance_points(n_scenes: int, scene_ids, fetched: float):
    return {
        "ndvi": {"source": vrs.NDVI_SOURCE, "licence": vrs.NDVI_LICENCE,
                 "url": vrs.STAC_URL, "scenes": list(scene_ids),
                 "method": (f"dry-season ({vrs.NDVI_WINDOW[0][:10]} to {vrs.NDVI_WINDOW[1][:10]}) "
                            f"NDVI=(B08-B04)/(B08+B04) on a 9x9 lattice in the 240 m footprint, "
                            f"clouds/shadow/snow masked by SCL; median over {n_scenes} scene(s); "
                            f"BOA offset removed at most once"),
                 "fetched_utc": fetched},
        "canopy": {"source": vrs.CANOPY_SOURCE, "licence": vrs.CANOPY_LICENCE,
                   "url": vrs.CANOPY_TILE_URL,
                   "method": "mean canopy height over a 9x9 lattice of 1 m pixels in the 240 m footprint",
                   "fetched_utc": fetched},
    }


def stage_points(out: Path) -> int:
    cache = json.loads(FEATURES.read_text(encoding="utf-8"))
    keys = sorted(cache)
    lats = np.array([float(cache[k]["latitude"]) for k in keys])
    lons = np.array([float(cache[k]["longitude"]) for k in keys])
    log(f"points: {len(keys)} coordinates")
    w = wc.sample_points(lats, lons, sparse=True)
    log("  worldcover done")
    c = vrs.sample_canopy(lats, lons, lattice_n=9, threads=8)
    log("  canopy done")
    n = vrs.sample_ndvi(lats, lons, scene_catalogue(), lattice_n=9, decimate=2, sparse=True)
    log(f"  ndvi done over {len(n['scenes'])} scenes")
    fetched = time.time()
    staged = {}
    for i, k in enumerate(keys):
        rec = {"latitude": float(lats[i]), "longitude": float(lons[i])}
        for f in wc.CLASS_GROUPS:
            if np.isfinite(w[f][i]):
                rec[f] = float(w[f][i])
        for f in ("canopy_height_m", "canopy_cover_fraction"):
            if np.isfinite(c[f][i]) and c["canopy_valid_fraction"][i] >= 0.5:
                rec[f] = float(c[f][i])
        if np.isfinite(n["ndvi"][i]):
            rec["ndvi"] = float(n["ndvi"][i])
            rec["ndvi_n_scenes"] = int(n["n_scenes"][i])
        staged[k] = rec
    out.write_text(json.dumps({"fetched_utc": fetched, "scenes": n["scenes"],
                               "worldcover": wc.provenance(fetched), "points": staged}),
                   encoding="utf-8")
    got = lambda f: sum(1 for r in staged.values() if f in r)
    log(f"staged {len(staged)} points -> {out}: ndvi {got('ndvi')}, canopy {got('canopy_height_m')}, "
        f"worldcover {got('worldcover_tree_fraction')}")
    return 0


def apply_points(staged_path: Path) -> int:
    st = json.loads(staged_path.read_text(encoding="utf-8"))
    fetched, prov_wc = st["fetched_utc"], st["worldcover"]
    with open(FEATURES.with_suffix(".lock"), "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cache = json.loads(FEATURES.read_text(encoding="utf-8"))   # re-read under the lock
        n_ndvi = n_can = n_wc = 0
        for k, rec in st["points"].items():
            if k not in cache:
                continue
            feats = cache[k].setdefault("features", {})
            pv = provenance_points(rec.get("ndvi_n_scenes", 0), st["scenes"], fetched)
            if "ndvi" in rec:
                feats["sentinel2_ndvi"] = {"value": round(rec["ndvi"], 4), **pv["ndvi"],
                                           "n_scenes": rec.get("ndvi_n_scenes")}
                n_ndvi += 1
            if "canopy_height_m" in rec:
                # Key name kept for the readers that use it; the source is Meta/WRI, not GEDI.
                feats["gedi_canopy_height_m"] = {"value": round(rec["canopy_height_m"], 2), **pv["canopy"]}
                feats["canopy_cover_fraction"] = {"value": round(rec["canopy_cover_fraction"], 4),
                                                  **pv["canopy"],
                                                  "method": f"share of lattice pixels taller than {vrs.CANOPY_COVER_THRESHOLD_M:.0f} m"}
                n_can += 1
            if "worldcover_tree_fraction" in rec:
                for f in wc.CLASS_GROUPS:
                    if f in rec:
                        feats[f] = {"value": round(rec[f], 4), **prov_wc}
                n_wc += 1
        tmp = FEATURES.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(FEATURES)
        fcntl.flock(lk, fcntl.LOCK_UN)
    log(f"applied to {FEATURES.name}: ndvi {n_ndvi}, canopy {n_can}, worldcover {n_wc}")
    return 0


def stage_grid(out_dir: Path, only=None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = scene_catalogue()
    for f in sorted(glob.glob(str(GRID_DIR / "*.npz"))):
        cid = Path(f).stem
        if only and cid not in only:
            continue
        with np.load(f, allow_pickle=True) as z:
            cols = {k: z[k] for k in z.files}
        lats, lons = cols["lat"].astype(np.float64), cols["lon"].astype(np.float64)
        n = lats.size
        log(f"grid {cid}: {n} cells")
        t0 = time.time()
        w = wc.sample_points(lats, lons)
        log(f"  worldcover {time.time() - t0:.0f}s")
        t0 = time.time()
        c = vrs.sample_canopy(lats, lons, lattice_n=5, threads=8)
        log(f"  canopy {time.time() - t0:.0f}s")
        t0 = time.time()
        bb = (float(lons.min()) - 0.01, float(lats.min()) - 0.01, float(lons.max()) + 0.01, float(lats.max()) + 0.01)
        sub = {t: [i for i in v if _intersects(i, bb)] for t, v in scenes.items()}
        sub = {t: v for t, v in sub.items() if v}
        nd = np.full(n, np.nan, dtype=np.float32); nsc = np.zeros(n, dtype=np.int16)
        for s0 in range(0, n, 60000):                       # bounded memory
            r = vrs.sample_ndvi(lats[s0:s0 + 60000], lons[s0:s0 + 60000], sub,
                                lattice_n=5, decimate=4, sparse=False)
            nd[s0:s0 + 60000] = r["ndvi"]; nsc[s0:s0 + 60000] = r["n_scenes"]
        log(f"  ndvi {time.time() - t0:.0f}s")

        ok_c = np.isfinite(c["canopy_height_m"]) & (c["canopy_valid_fraction"] >= 0.5)
        ok_n = np.isfinite(nd)
        old_c = cols["canopy_height_m"].astype(np.float32)
        old_n = cols["baseline_ndvi"].astype(np.float32)
        cols["canopy_height_m"] = np.where(ok_c, c["canopy_height_m"], old_c).astype(np.float32)
        cols["baseline_ndvi"] = np.where(ok_n, nd, old_n).astype(np.float32)
        cols["canopy_cover_fraction"] = np.where(ok_c, c["canopy_cover_fraction"], np.nan).astype(np.float32)
        cols["ndvi_n_scenes"] = nsc
        cols["canopy_provenance"] = np.where(ok_c, MEASURED, PROXY).astype(object)
        cols["ndvi_provenance"] = np.where(ok_n, MEASURED, PROXY).astype(object)
        cols["vegetation_provenance"] = np.where(ok_c & ok_n, MEASURED, PROXY).astype(object)
        for k in wc.CLASS_GROUPS:
            cols[k] = w[k]
        cols["vegetation_sources"] = np.array(json.dumps({
            "canopy": vrs.CANOPY_SOURCE, "ndvi": vrs.NDVI_SOURCE, "landcover": wc.SOURCE_NAME,
            "ndvi_window": list(vrs.NDVI_WINDOW), "built_utc": time.time()}))
        tmp = out_dir / f".{cid}.partial.npz"
        np.savez_compressed(tmp, **cols)
        tmp.replace(out_dir / f"{cid}.npz")
        log(f"  staged: canopy measured {ok_c.mean()*100:.1f}%, ndvi measured {ok_n.mean()*100:.1f}%, "
            f"both {np.mean(ok_c & ok_n)*100:.1f}%")
    return 0


def _intersects(item, bb) -> bool:
    b = item.get("bbox")
    return not b or not (b[2] < bb[0] or b[0] > bb[2] or b[3] < bb[1] or b[1] > bb[3])


#: What a grid stage measures. --apply-grid writes these columns and nothing else.
GRID_VEG_COLUMNS = ("canopy_height_m", "baseline_ndvi", "canopy_cover_fraction", "ndvi_n_scenes",
                    "canopy_provenance", "ndvi_provenance", "vegetation_provenance",
                    *wc.CLASS_GROUPS, "vegetation_sources")


def apply_grid(staged_dir: Path) -> int:
    """Write each staged corridor's vegetation columns into its live file.

    Every other column comes from the live file as it stands at apply time. Copying the
    staged file over the live one instead would put back whatever the grid held when the
    stage began, undoing a fault-distance or NISAR update that landed in between.
    """
    for f in sorted(glob.glob(str(staged_dir / "*.npz"))):
        cid = Path(f).stem
        live = GRID_DIR / f"{cid}.npz"
        with np.load(f, allow_pickle=True) as s, np.load(live, allow_pickle=True) as l:
            for k in ("lat", "lon", "elevation_m", "slope_deg"):
                assert np.array_equal(s[k], l[k], equal_nan=True), f"{cid}: {k} changed"
            missing = [k for k in GRID_VEG_COLUMNS if k not in s.files]
            assert not missing, f"{cid}: staged file lacks {missing}"
            cols = {k: l[k] for k in l.files}
            cols.update({k: s[k] for k in GRID_VEG_COLUMNS})
        tmp = GRID_DIR / f".{cid}.apply.npz"
        np.savez_compressed(tmp, **cols)
        tmp.replace(live)
        log(f"applied {cid}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points-stage", type=Path)
    ap.add_argument("--grid-stage", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--apply-points", type=Path)
    ap.add_argument("--apply-grid", type=Path)
    a = ap.parse_args()
    if a.points_stage:
        return stage_points(a.points_stage)
    if a.grid_stage:
        return stage_grid(a.grid_stage, a.only)
    if a.apply_points:
        return apply_points(a.apply_points)
    if a.apply_grid:
        return apply_grid(a.apply_grid)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
