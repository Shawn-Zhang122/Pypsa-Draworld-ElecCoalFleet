#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download ERA5 (0.25°, hourly) for the summer evening peak window over China
from Google's public ARCO-ERA5 Zarr store (anonymous, no CDS key needed).

Window : July–August, 09..13 UTC  (= 17..21 Beijing time, UTC+8)
Years  : 1992–2021 (30 summers) by default
Box    : 15–54 N, 73–136 E (mainland + near-shore offshore)
Vars   : u100, v100, t2m (instantaneous at HH:00 UTC)
         ssrd, fdir    (1-hour accumulations ending at HH:00 UTC, J m-2)

ARCO chunks are one global field per time step, so each field is fetched
whole, decoded, cropped to the box and discarded. Output: one NetCDF per
year in data/era5/, int16-packed, ~40 MB each.
"""

from __future__ import annotations
import argparse
import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
import requests
import xarray as xr


# ============================================================
# 1. Store layout
# ============================================================

BASE = ("https://storage.googleapis.com/gcp-public-data-arco-era5/"
        "ar/full_37-1h-0p25deg-chunk-1.zarr-v3")
T0 = dt.datetime(1900, 1, 1)          # time index = hours since T0

VARS = {
    "u100": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind",
    "t2m":  "2m_temperature",
    "ssrd": "surface_solar_radiation_downwards",
    "fdir": "total_sky_direct_solar_radiation_at_surface",
}

# packing: value = int16 * scale + offset
PACK = {
    "u100": (0.002, 0.0),
    "v100": (0.002, 0.0),
    "t2m":  (0.005, 273.15),
    "ssrd": (150.0, 0.0),
    "fdir": (150.0, 0.0),
}

LAT_N, LAT_S, LON_W, LON_E = 54.0, 15.0, 73.0, 136.0
I0, I1 = int((90 - LAT_N) / 0.25), int((90 - LAT_S) / 0.25) + 1
J0, J1 = int(LON_W / 0.25), int(LON_E / 0.25) + 1
LATS = 90 - 0.25 * np.arange(I0, I1)
LONS = 0.25 * np.arange(J0, J1)

UTC_HOURS = [9, 10, 11, 12, 13]

_blosc = numcodecs.Blosc()
_session = requests.Session()
_session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))


# ============================================================
# 2. Fetch one field
# ============================================================

def fetch(var: str, tidx: int, retries: int = 6) -> np.ndarray:
    url = f"{BASE}/{VARS[var]}/{tidx}.0.0"
    for k in range(retries):
        try:
            r = _session.get(url, timeout=60)
            r.raise_for_status()
            a = np.frombuffer(_blosc.decode(r.content), "<f4").reshape(721, 1440)
            return a[I0:I1, J0:J1].copy()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)


def times_for_year(year: int) -> list[dt.datetime]:
    out = []
    d = dt.date(year, 7, 1)
    while d <= dt.date(year, 8, 31):
        for h in UTC_HOURS:
            out.append(dt.datetime(d.year, d.month, d.day, h))
        d += dt.timedelta(days=1)
    return out


# ============================================================
# 3. One year
# ============================================================

def download_year(year: int, out_dir: Path, workers: int) -> Path:
    out = out_dir / f"era5_china_jul_aug_{year}.nc"
    if out.exists():
        print(f"[skip] {out.name}")
        return out

    times = times_for_year(year)
    tidx = [int((t - T0).total_seconds() // 3600) for t in times]
    jobs = [(v, k, ti) for v in VARS for k, ti in enumerate(tidx)]

    shape = (len(times), I1 - I0, J1 - J0)
    data = {v: np.empty(shape, np.float32) for v in VARS}

    t_start = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for (v, k, _), arr in zip(jobs, ex.map(lambda j: fetch(j[0], j[2]), jobs)):
            data[v][k] = arr

    ds = xr.Dataset(
        {v: (("time", "latitude", "longitude"), data[v]) for v in VARS},
        coords={"time": np.array(times, dtype="datetime64[ns]"),
                "latitude": LATS, "longitude": LONS},
        attrs={"source": BASE, "note": "times are UTC; ssrd/fdir are 1h "
               "accumulations ending at the timestamp (J m-2)"},
    )
    enc = {v: {"dtype": "int16", "scale_factor": PACK[v][0],
               "add_offset": PACK[v][1], "_FillValue": -32768,
               "zlib": True, "complevel": 4} for v in VARS}
    tmp = out.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding=enc)
    tmp.rename(out)
    print(f"[ok] {out.name}  {len(jobs)} fields  {time.time() - t_start:.0f}s")
    return out


def download_static(out_dir: Path) -> Path:
    """Surface height (m) and land-sea mask; time-invariant, taken from 2000-01-01."""
    out = out_dir / "era5_china_static.nc"
    if out.exists():
        return out
    tidx = int((dt.datetime(2000, 1, 1) - T0).total_seconds() // 3600)
    VARS.update(z="geopotential_at_surface", lsm="land_sea_mask")
    ds = xr.Dataset(
        {"height": (("latitude", "longitude"), fetch("z", tidx) / 9.80665),
         "lsm": (("latitude", "longitude"), fetch("lsm", tidx))},
        coords={"latitude": LATS, "longitude": LONS},
    )
    for k in ("z", "lsm"):
        VARS.pop(k)
    ds.to_netcdf(out)
    return out


# ============================================================
# 4. CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1992)
    ap.add_argument("--end", type=int, default=2021)
    ap.add_argument("--out_dir", default="data/era5")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    download_static(out_dir)

    for y in range(args.start, args.end + 1):
        download_year(y, out_dir, args.workers)


if __name__ == "__main__":
    main()
