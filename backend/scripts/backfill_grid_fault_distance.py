#!/usr/bin/env python3
"""Recompute every valley-grid cell's distance to the nearest mapped fault trace.

The 491 sites were moved to the merged fault layer on 2026-10-28 (commit 64744c05):
GEM/HimaTibetMap plus the Main Boundary and Main Central Thrusts from Whipple et al.
(2024), PANGAEA doi:10.1594/PANGAEA.969013. The grid was not, so it still measured
distance to the old layer, in which the nearest "active fault" for whole corridors was a
Tibetan rift (Langtang: 100% of cells) or a fold hinge (Bagmati-Narayani: 87%), and the
median distance sat past the 15 km saturation of the fault-damage term in every corridor.
Applied to all 590,611 cells on 2026-10-30:

    corridor                    cells   median (old -> new)   inside 15 km (old -> new)
    bagmati_narayani           46,236     31.0 ->  8.6 km          17% -> 81%
    budhi_gandaki              57,326     52.5 ->  7.9 km           0% -> 88%
    kali_gandaki               68,998     20.7 ->  8.0 km          37% -> 71%
    karnali                   198,554     30.3 ->  7.3 km          20% -> 82%
    langtang                   36,279     40.5 -> 13.0 km           0% -> 58%
    sapta_koshi_kanchenjunga  106,923     50.4 ->  9.5 km           2% -> 72%
    sun_koshi                  76,295     61.3 -> 12.5 km           0% -> 58%

Distances come from ``fault_traces.nearest_trace``, the function the site backfill uses,
so sites and cells are measured the same way. They are not measured at the same point:
of the 135 sites that fall inside a grid cell, site and cell differ by a median 56 m and
at most 164 m, which is the site's offset from the cell centre (at most 169 m).

Adding traces shortens a distance only where a new trace becomes the nearest. Where the
nearest trace is unchanged, the value moves by the difference in how it is measured: the
old grid scaled degrees by 111,320 m, which is -0.09% to +0.16% off the ellipsoid, and
this measures on the ellipsoid. Against the original values, 3,505 of the 590,611 cells
came out longer by more than the 1 m the values are stored to, by at most 15 m, nearly
all of them in Kali Gandaki and Karnali. On 25 lengthened Karnali cells checked by brute
force against densified trace vertices on the WGS84 ellipsoid, the new values match and
the old ones ran about 0.08% short, so the lengthening corrects an under-measurement
rather than dropping a trace. The run prints, per corridor, how many cells lengthened and
the largest lengthening; a trace lost from the layer would show there as kilometres, not
metres.

    python scripts/backfill_grid_fault_distance.py --dir <directory of corridor .npz>

It rewrites fault_distance_km and adds fault_nearest_name / fault_nearest_class per cell,
replacing each file atomically after checking every other column survived the rewrite.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

WRITTEN = ("fault_distance_km", "fault_nearest_name", "fault_nearest_class", "fault_distance_source")


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return all(x == y or (x != x and y != y) for x, y in zip(a.ravel(), b.ravel()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()

    from app.ingestion import fault_traces as ft

    props = json.loads(ft.MERGED_PATH.read_text(encoding="utf-8"))["properties"]
    expected = props.get("expected_faults", {})
    print(f"fault layer: {props.get('feature_count')} features; expected faults {expected}", flush=True)

    for f in sorted(glob.glob(str(a.dir / "*.npz"))):
        cid = Path(f).stem
        with np.load(f, allow_pickle=True) as z:
            cols = {k: z[k] for k in z.files}
        kept = {k: v for k, v in cols.items() if k not in WRITTEN}
        old = cols["fault_distance_km"].astype(np.float64)
        near = ft.nearest_trace(cols["lon"], cols["lat"])
        d_km = near["distance_km"]
        cols["fault_distance_km"] = d_km.astype(cols["fault_distance_km"].dtype)
        cols["fault_nearest_name"] = near["name"]
        cols["fault_nearest_class"] = near["structure_class"]
        cols["fault_distance_source"] = np.array(json.dumps({
            "layer": "backend/data/processed/nepal_fault_traces.geojson",
            "built_by": "app/ingestion/fault_traces.py", "expected_faults": expected,
            "method": ft.DISTANCE_METHOD, "computed_utc": time.time()}))
        tmp = Path(f).with_name(f".{cid}.fault.partial.npz")
        np.savez_compressed(tmp, **cols)
        with np.load(tmp, allow_pickle=True) as chk:      # verify before replacing
            assert set(chk.files) == set(kept) | set(WRITTEN), f"{cid}: columns lost"
            for k, v in kept.items():
                assert _same(chk[k], v), f"{cid}: {k} changed"
        tmp.replace(f)
        longer = d_km - old
        print(f"  {cid:26s} {old.size:7d} cells  median {np.nanmedian(old):5.1f} -> {np.nanmedian(d_km):5.1f} km;"
              f"  inside 15 km {np.mean(old < 15)*100:4.0f}% -> {np.mean(d_km < 15)*100:4.0f}%;"
              f"  lengthened {int((longer > 0.001).sum())} cells, by at most {max(0.0, np.nanmax(longer))*1000:.0f} m",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
