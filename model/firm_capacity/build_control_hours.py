#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract the 保供控制时段 sample for every China grid cell.

Control period : Jul–Aug, 17:00–21:00 Beijing time  -> four hourly intervals
                 17-18, 18-19, 19-20, 20-21 (= ERA5 hour-ending 10..13 UTC)
Sample         : all control intervals of the 1992–2021 summers
                 (30 x 62 days x 4 = 7,440 per cell)

Stored per cell (uncalibrated):
  pv_fixed, pv_tracker, pv_rooftop  hourly CF, (day, hour, cell)
  veq                               density-equivalent 100 m wind speed at the
                                    five instants 17..21 BJT, (day, inst, cell)
Wind CF is formed downstream as the mean of the two bounding instants,
after the provincial speed calibration factor is applied.
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import conversion as cv


HOUR_ENDING_UTC = [10, 11, 12, 13]
HOUR_LABELS = ["17-18", "18-19", "19-20", "20-21"]
PV_MODES = ("fixed", "tracker", "rooftop")


def process_year(nc: Path, cells: pd.DataFrame, height: np.ndarray):
    ds = xr.open_dataset(nc)
    iy = xr.DataArray(cells["iy"].values, dims="cell")
    ix = xr.DataArray(cells["ix"].values, dims="cell")
    sub = ds.isel(latitude=iy, longitude=ix).load()

    t = sub["time"].values
    hrs = t.astype("datetime64[h]").astype(int) % 24
    n_day = len(t) // 5
    lat, lon = cells["lat"].values, cells["lon"].values

    # wind: instants 09..13 UTC
    ws = np.hypot(sub["u100"].values, sub["v100"].values)
    rho = cv.air_density(height[None, :], sub["t2m"].values)
    veq = (ws * (rho / cv.RHO0) ** (1 / 3)).reshape(n_day, 5, -1)

    # PV: hour-ending 10..13 UTC; temperature = mean of bounding instants
    m = np.isin(hrs, HOUR_ENDING_UTC)
    t2m = sub["t2m"].values.reshape(n_day, 5, -1)
    t2m_h = ((t2m[:, :-1] + t2m[:, 1:]) / 2).reshape(n_day * 4, -1)
    pv = {}
    for mode in PV_MODES:
        pv[mode] = cv.pv_cf(t[m], lat, lon, sub["ssrd"].values[m],
                            sub["fdir"].values[m], t2m_h, mode).reshape(n_day, 4, -1)

    days = t.astype("datetime64[D]")[::5]
    return days, veq.astype(np.float32), pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5_dir", default="data/era5")
    ap.add_argument("--start", type=int, default=1992)
    ap.add_argument("--end", type=int, default=2021)
    ap.add_argument("--cells", default="data/firm_capacity/grid_cells.csv")
    ap.add_argument("--out", default="data/firm_capacity/control_hours_cells.nc")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    cells = pd.read_csv(root / args.cells)
    height = cells["height"].values

    D, V, P = [], [], {k: [] for k in PV_MODES}
    for y in range(args.start, args.end + 1):
        nc = root / args.era5_dir / f"era5_china_jul_aug_{y}.nc"
        if not nc.exists():
            raise FileNotFoundError(nc)
        d, v, p = process_year(nc, cells, height)
        D.append(d); V.append(v)
        for k in PV_MODES:
            P[k].append(p[k])
        print(f"[ok] {y}")

    ds = xr.Dataset(
        {"veq": (("day", "instant", "cell"), np.concatenate(V)),
         **{f"pv_{k}": (("day", "hour", "cell"), np.concatenate(P[k])) for k in PV_MODES}},
        coords={"day": np.concatenate(D), "hour": HOUR_LABELS,
                "instant": ["17:00", "18:00", "19:00", "20:00", "21:00"],
                "cell": cells["cell_id"].values},
        attrs={"control_period": "Jul-Aug 17:00-21:00 Beijing time",
               "years": f"{args.start}-{args.end}",
               "note": "PV CF uncalibrated (DC nameplate); veq = ws100*(rho/1.225)^(1/3)"},
    )
    out = root / args.out
    enc = {v: {"dtype": "int16", "scale_factor": 0.002 if v == "veq" else 1e-4,
               "_FillValue": -32768, "zlib": True, "complevel": 3} for v in ds.data_vars}
    ds.to_netcdf(out, encoding=enc)
    print(f"[ok] {out}  {dict(ds.sizes)}")


if __name__ == "__main__":
    main()
