#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Provincial calibration of the ERA5 conversion against observed statistics.

For every province, the full-year (2020 weather, local China cutout) mean CF
of its fleet -- GEM wind/solar phases as spatial weights -- is matched to the
observed *potential* capacity factor:

    CF_obs = utilisation hours / 8760 / utilisation rate   (curtailment removed)

  wind : a speed multiplier alpha  (nonlinear, solved by bisection)
  PV   : an output multiplier kappa (linear)

Both are clipped to plausible ranges; clipped provinces are flagged.
The weather year (2020) differs from the statistics year; this is a level
correction only and the control-period sample keeps its own 30-year weather.
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import conversion as cv


ALPHA_RANGE = (0.70, 1.45)
KAPPA_RANGE = (0.65, 1.35)
CENTRAL_TRACKER_SHARE = 0.15     # share of utility PV on single-axis trackers


def cutout_index(cells: pd.DataFrame, cut: xr.Dataset):
    y0, x0 = float(cut.y[0]), float(cut.x[0])
    iy = np.rint((cells["lat"].values - y0) / 0.25).astype(int)
    ix = np.rint((cells["lon"].values - x0) / 0.25).astype(int)
    ok = (iy >= 0) & (iy < cut.sizes["y"]) & (ix >= 0) & (ix < cut.sizes["x"])
    return iy, ix, ok


def annual_fields(cut: xr.Dataset, iy, ix, read_h: int = 1757, chunk_h: int = 744):
    """
    Yield (times, ws, t2m, ghi_J, dir_J) per time chunk for the given cells.
    Reads plain time blocks aligned to the file chunking, then picks cells in
    numpy (point-wise xarray indexing on the netCDF backend is very slow).
    """
    n = cut.sizes["time"]
    names = ["wnd100m", "temperature", "influx_direct", "influx_diffuse"]
    for r in range(0, n, read_h):
        blk = {v: cut[v].isel(time=slice(r, r + read_h)).values[:, iy, ix] for v in names}
        tt = cut["time"].values[r:r + read_h]
        for s in range(0, len(tt), chunk_h):
            sl = slice(s, s + chunk_h)
            d = blk["influx_direct"][sl]
            yield (tt[sl], blk["wnd100m"][sl], blk["temperature"][sl],
                   (d + blk["influx_diffuse"][sl]) * 3600.0, d * 3600.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutout", default="/Users/zhang/Resource/China-MultiEnergy_NDC/resources/cutouts/China-2020c.nc")
    ap.add_argument("--cells", default="data/firm_capacity/grid_cells.csv")
    ap.add_argument("--projects", default="data/firm_capacity/projects.csv")
    ap.add_argument("--hours", default="data/firm_capacity/inputs/prov_util_hours_2025.csv")
    ap.add_argument("--capacity", default="data/firm_capacity/inputs/prov_capacity_2025.csv")
    ap.add_argument("--out", default="data/firm_capacity/calibration.csv")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    cells = pd.read_csv(root / args.cells).set_index("cell_id")
    proj = pd.read_csv(root / args.projects)
    obs = pd.read_csv(root / args.hours).set_index("province_en")
    cap = pd.read_csv(root / args.capacity).set_index("province_en")
    cut = xr.open_dataset(args.cutout)

    # weights per (province, cell, tech)
    proj = proj[proj["cell_id"].isin(cells.index)]
    w = proj.groupby(["province", "tech", "cell_id"])["capacity_mw"].sum().reset_index()

    # distributed PV: provincial population weights
    land = cells[~cells["offshore"]].reset_index()
    pop = land.groupby(["province", "cell_id"])["pop"].sum().reset_index()

    use = pd.Index(sorted(set(w["cell_id"]) | set(pop.loc[pop["pop"] > 0, "cell_id"])))
    sub = cells.loc[use].rename_axis("cell_id").reset_index()
    iy, ix, ok = cutout_index(sub, cut)
    sub = sub[ok].reset_index(drop=True)
    iy, ix = iy[ok], ix[ok]
    col = pd.Series(np.arange(len(sub)), index=sub["cell_id"])

    lat, lon, h = sub["lat"].values, sub["lon"].values, sub["height"].values
    offshore = sub["offshore"].values

    # accumulate annual sums: PV per mode, and wind CF on an alpha grid
    alphas = np.round(np.arange(ALPHA_RANGE[0], ALPHA_RANGE[1] + 1e-9, 0.01), 2)
    wcols = np.where(sub["cell_id"].isin(w.loc[w["tech"] != "solar", "cell_id"]))[0]
    wind_sum = np.zeros((len(alphas), len(sub)))
    pv_sum = {m: np.zeros(len(sub)) for m in ("fixed", "tracker", "rooftop")}
    n_h = 0
    for t, ws, t2m, ghi, bh in annual_fields(cut, iy, ix):
        rho = cv.air_density(h[None, wcols], t2m[:, wcols])
        veq = ws[:, wcols] * (rho / cv.RHO0) ** (1 / 3)
        off_w = offshore[None, wcols]
        for k, a in enumerate(alphas):
            on = cv.wind_cf(veq, cv.RHO0, "onwind", a)
            off = cv.wind_cf(veq, cv.RHO0, "offwind", a)
            wind_sum[k, wcols] += np.where(off_w, off, on).sum(0)
        for m in pv_sum:
            pv_sum[m] += cv.pv_cf(t, lat, lon, ghi, bh, t2m, m).sum(0)
        n_h += len(t)
        print(f"  {str(t[-1])[:10]}")
    wind_mean = wind_sum / n_h
    pv_mean = {m: v / n_h for m, v in pv_sum.items()}

    def util_of(prov, col_name, default):
        u = obs.at[prov, col_name] if prov in obs.index else np.nan
        u = default if pd.isna(u) else u
        return u / 100 if u > 1 else u

    def prov_models(prov):
        """Raw fleet-mean annual CF of a province: wind on the alpha grid, PV central & distributed."""
        m = {}
        ww = w[(w["province"] == prov) & w["tech"].isin(["onwind", "offwind"]) & w["cell_id"].isin(col.index)]
        if len(ww):
            wt = ww["capacity_mw"].values / ww["capacity_mw"].sum()
            m["wind"] = wind_mean[:, col[ww["cell_id"]].values] @ wt
        pw = w[(w["province"] == prov) & (w["tech"] == "solar") & w["cell_id"].isin(col.index)]
        if len(pw):
            wt = pw["capacity_mw"].values / pw["capacity_mw"].sum()
            ci = col[pw["cell_id"]].values
            m["pv_central"] = ((1 - CENTRAL_TRACKER_SHARE) * pv_mean["fixed"][ci]
                               + CENTRAL_TRACKER_SHARE * pv_mean["tracker"][ci]) @ wt
        pp = pop[(pop["province"] == prov) & pop["cell_id"].isin(col.index) & (pop["pop"] > 0)]
        if len(pp):
            wt = pp["pop"].values / pp["pop"].sum()
            m["pv_dist"] = pv_mean["rooftop"][col[pp["cell_id"]].values] @ wt
        m.setdefault("pv_central", m.get("pv_dist"))
        m.setdefault("pv_dist", m.get("pv_central"))
        return m

    def capv(prov, c):
        v = cap.at[prov, c] if prov in cap.index else np.nan
        return 0.0 if pd.isna(v) else float(v)

    provs = sorted(set(w["province"]) | (set(obs.index) - {"National"}))
    models = {p: prov_models(p) for p in provs}
    a1 = list(alphas).index(1.0)

    def fit_wind(model, hours, util):
        target = hours / 8760 / util
        k = int(np.argmin(np.abs(model - target)))
        return dict(wind_target_cf=target, wind_model_cf_raw=model[a1], alpha=alphas[k],
                    alpha_clipped=k in (0, len(alphas) - 1))

    def fit_pv(model, hours, util):
        target = hours / 8760 / util
        kappa = target / model
        return dict(pv_target_cf=target, pv_model_cf_raw=model,
                    kappa=float(np.clip(kappa, *KAPPA_RANGE)),
                    kappa_clipped=not (KAPPA_RANGE[0] <= kappa <= KAPPA_RANGE[1]))

    # ---- national fit: provincial models weighted by NEA end-2025 capacity
    nat = {"province": "National"}
    wcap = {p: capv(p, "wind_total_GW") for p in provs if "wind" in models[p]}
    if "National" in obs.index and sum(wcap.values()) > 0:
        mw = sum(wcap[p] * models[p]["wind"] for p in wcap) / sum(wcap.values())
        nat.update(fit_wind(mw, obs.at["National", "wind_hours"], util_of("National", "wind_util_rate", 0.95)))
    pv_parts = [(capv(p, "solar_central_GW"), models[p]["pv_central"]) for p in provs if models[p].get("pv_central") is not None] + \
               [(capv(p, "solar_distributed_GW"), models[p]["pv_dist"]) for p in provs if models[p].get("pv_dist") is not None]
    if "National" in obs.index and sum(c for c, _ in pv_parts) > 0:
        mp = sum(c * m for c, m in pv_parts) / sum(c for c, _ in pv_parts)
        nat.update(fit_pv(mp, obs.at["National", "pv_hours"], util_of("National", "pv_util_rate", 0.97)))

    # ---- provincial fits where provincial hours exist, else national factor
    rows = []
    for prov in provs:
        r = {"province": prov}
        m = models[prov]
        if "wind" in m:
            r["wind_model_cf_raw"] = m["wind"][a1]
            if prov in obs.index and pd.notna(obs.at[prov, "wind_hours"]):
                r.update(fit_wind(m["wind"], obs.at[prov, "wind_hours"], util_of(prov, "wind_util_rate", 0.95)))
        if m.get("pv_central") is not None:
            cen, dis = capv(prov, "solar_central_GW"), capv(prov, "solar_distributed_GW")
            sd = dis / (cen + dis) if cen + dis > 0 else 0.4
            r["pv_model_cf_raw"] = (1 - sd) * m["pv_central"] + sd * m["pv_dist"]
            if prov in obs.index and pd.notna(obs.at[prov, "pv_hours"]):
                r.update(fit_pv(r["pv_model_cf_raw"], obs.at[prov, "pv_hours"], util_of(prov, "pv_util_rate", 0.97)))
        rows.append(r)

    out = pd.DataFrame(rows)
    for c in ("alpha", "kappa"):
        if c not in out:
            out[c] = np.nan
        out[f"{c}_source"] = np.where(out[c].isna(), "national statistics", "provincial statistics")
        out[c] = out[c].fillna(nat.get(c, np.nan))
    out = pd.concat([out, pd.DataFrame([nat])], ignore_index=True)
    out.to_csv(root / args.out, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
