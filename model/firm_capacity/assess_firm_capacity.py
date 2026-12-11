#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
置信出力 (firm-capacity credit) of wind & PV at project, node/province and
national level, after the definition in the 可再生能源发展"十五五"规划:

    guaranteed power within the 保供控制时段 at 95 % confidence
    (incl. source-side co-located storage), divided by installed capacity.

Implementation
--------------
- Control period: Jul–Aug, 17:00–21:00 BJT, hourly intervals, 1992–2021
  (7,440 control intervals per site).
- Guaranteed power = 5th percentile of the pooled control-interval output.
- Source-side storage (power r x RE capacity, duration d h) is dispatched
  each evening by water-filling over the four control hours to lift the
  lowest hours first; it starts the window full (charged from midday PV or
  the grid) with usable energy ETA_USABLE x r x d.
- Fleet weights: GEM phases for utility wind/PV location, scaled to NEA
  end-2025 provincial totals; distributed PV by county population.
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import conversion as cv


Q = 0.05                          # 95 % confidence -> 5th percentile
ETA_USABLE = 0.90                 # usable share of nameplate energy per discharge
CENTRAL_TRACKER_SHARE = 0.15
TARGET_NEW_CENTRAL = 0.10         # 规划: new centralised projects >= 10 %
N_BOOT = 500
DEFAULT_POLICY = dict(wind_ratio=0.10, pv_ratio=0.10, duration=2.0)


# ============================================================
# 1. Calibrated capacity-factor cube
# ============================================================

def load_cf(ctrl_nc: Path, cells: pd.DataFrame, calib: pd.DataFrame) -> dict:
    ds = xr.open_dataset(ctrl_nc)
    assert (ds["cell"].values == cells["cell_id"].values).all()
    prov = cells["province"].values
    alpha = calib.set_index("province")["alpha"].reindex(prov).fillna(calib["alpha"].median()).values
    kappa = calib.set_index("province")["kappa"].reindex(prov).fillna(calib["kappa"].median()).values

    veq = ds["veq"].values.astype(np.float32)                  # (day, 5, cell)
    cf = {}
    for tech in ("onwind", "offwind"):
        inst = cv.wind_cf(veq, cv.RHO0, tech, alpha[None, None, :])
        cf[tech] = (inst[:, :-1] + inst[:, 1:]) / 2            # (day, 4, cell)
    for mode in ("fixed", "tracker", "rooftop"):
        x = ds[f"pv_{mode}"].values.astype(np.float32) * kappa[None, None, :]
        cf[f"pv_{mode}"] = np.minimum(x, 1 / cv.PV_DC_AC)
    cf["pv_central"] = ((1 - CENTRAL_TRACKER_SHARE) * cf["pv_fixed"]
                        + CENTRAL_TRACKER_SHARE * cf["pv_tracker"])
    years = pd.DatetimeIndex(ds["day"].values).year.values
    return cf, years


# ============================================================
# 2. Statistics
# ============================================================

def p5(x: np.ndarray) -> np.ndarray:
    """x: (day, hour, ...) -> 5th percentile over pooled control intervals."""
    return np.quantile(x.reshape(-1, *x.shape[2:]), Q, axis=0)


def p5_by_year(x: np.ndarray, years: np.ndarray) -> np.ndarray:
    uy = np.unique(years)
    return np.stack([p5(x[years == y]) for y in uy])


def p5_boot(x: np.ndarray, years: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Year-block bootstrap 90 % interval of the pooled P5."""
    uy = np.unique(years)
    idx = [np.where(years == y)[0] for y in uy]
    draws = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(uy), len(uy))])
        draws.append(p5(x[pick]))
    draws = np.stack(draws)
    return np.quantile(draws, 0.05, axis=0), np.quantile(draws, 0.95, axis=0)


def storage_dispatch(g: np.ndarray, p: np.ndarray, e: np.ndarray, iters: int = 40) -> np.ndarray:
    """
    Water-filling discharge over the control hours of each evening.
    g : (day, hour, M) RE output per unit RE capacity
    p : (M,) storage power per unit RE capacity
    e : (M,) usable energy per unit RE capacity (h x p.u.)
    returns g + discharge
    """
    p = np.broadcast_to(p, g.shape[2:])[None, None, :]
    e = np.broadcast_to(e, g.shape[2:])[None, :]
    lo = g.min(1)
    hi = g.max(1) + p[:, 0]
    full = np.clip(hi[:, None, :] - g, 0, p).sum(1) <= e      # enough energy for P every hour
    for _ in range(iters):
        mid = (lo + hi) / 2
        used = np.clip(mid[:, None, :] - g, 0, p).sum(1)
        over = used > e
        hi = np.where(over, mid, hi)
        lo = np.where(over, lo, mid)
    d = np.clip(lo[:, None, :] - g, 0, p)
    d = np.where(full[:, None, :], p, d)
    return g + d


def required_storage(g: np.ndarray, duration: float, target: float,
                     r_max: float = 1.0, iters: int = 18) -> np.ndarray:
    """Smallest storage power ratio (of RE capacity) lifting P5 to target."""
    M = g.shape[2]
    lo, hi = np.zeros(M), np.full(M, r_max)
    base = p5(g)
    done = base >= target
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = p5(storage_dispatch(g, mid, mid * duration * ETA_USABLE)) >= target
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    out = np.where(done, 0.0, hi)
    reach = p5(storage_dispatch(g, np.full(M, r_max), np.full(M, r_max * duration * ETA_USABLE))) >= target
    return np.where(done | reach, out, np.nan)


# ============================================================
# 3. Project level
# ============================================================

def assess_projects(cf, years, cells, proj, policy) -> pd.DataFrame:
    col = pd.Series(np.arange(len(cells)), index=cells["cell_id"].values)
    proj = proj[proj["cell_id"].isin(col.index)].copy()
    proj["series"] = np.where(proj["tech"] == "solar", "pv_fixed", proj["tech"])

    out = []
    for series, grp in proj.groupby("series"):
        ucell = np.unique(grp["cell_id"])
        x = cf[series][:, :, col[ucell].values]
        res = pd.DataFrame({
            "cell_id": ucell,
            "cf_mean_control": x.mean((0, 1)),
            "credit_p5": p5(x),
        })
        ann = p5_by_year(x, years)
        res["credit_p5_annual_min"] = ann.min(0)
        res["credit_p5_annual_median"] = np.median(ann, 0)
        if series == "pv_fixed":
            xt = cf["pv_tracker"][:, :, col[ucell].values]
            res["credit_p5_tracker"] = p5(xt)
            res["cf_mean_control_tracker"] = xt.mean((0, 1))

        # provincial storage policy
        prov_of_cell = cells.set_index("cell_id").loc[ucell, "province"].values
        key = "pv_ratio" if series == "pv_fixed" else "wind_ratio"
        r = np.array([policy.get(pv, DEFAULT_POLICY)[key] for pv in prov_of_cell])
        d = np.array([policy.get(pv, DEFAULT_POLICY)["duration"] for pv in prov_of_cell])
        res["storage_policy_ratio"] = r
        res["storage_policy_hours"] = d
        res["credit_p5_with_policy_storage"] = p5(storage_dispatch(x, r, r * d * ETA_USABLE))
        for dur in (2, 4):
            res[f"req_storage_ratio_{dur}h_for_10pct"] = required_storage(x, dur, TARGET_NEW_CENTRAL)
        res["series"] = series
        out.append(grp.merge(res, on=["cell_id", "series"], how="left"))
        print(f"  projects {series}: {len(grp)} phases, {len(ucell)} cells")
    return pd.concat(out, ignore_index=True)


# ============================================================
# 4. Fleet (node / province / national)
# ============================================================

def fleet_weights(cells, proj, cap_node) -> dict:
    """Per node & fleet component: (cell columns, weights summing to 1)."""
    col = pd.Series(np.arange(len(cells)), index=cells["cell_id"].values)
    proj = proj[proj["cell_id"].isin(col.index)]
    W = {}
    for node in cap_node.index:
        nc = cells[cells["node"] == node]
        land, sea = nc[~nc["offshore"]], nc[nc["offshore"]]
        for comp, tech, fallback in (("onwind", "onwind", land), ("offwind", "offwind", sea),
                                     ("pv_central", "solar", land)):
            g = proj[(proj["node"] == node) & (proj["tech"] == tech)]
            if len(g):
                s = g.groupby("cell_id")["capacity_mw"].sum()
            elif len(fallback):
                s = pd.Series(1.0, index=fallback["cell_id"].values)
            else:
                continue
            W[(node, comp)] = (col[s.index].values, (s / s.sum()).values)
        pop = land.set_index("cell_id")["pop"]
        pop = pop[pop > 0] if (pop > 0).any() else pd.Series(1.0, index=land["cell_id"].values)
        if len(pop):
            W[(node, "pv_dist")] = (col[pop.index].values, (pop / pop.sum()).values)
    return W


COMP_SERIES = {"onwind": "onwind", "offwind": "offwind",
               "pv_central": "pv_central", "pv_dist": "pv_rooftop"}


def fleet_series(cf, W, cap_node) -> dict:
    """MW-normalised output (GW) per node & component, shape (day, hour)."""
    S = {}
    for (node, comp), (cols, w) in W.items():
        gw = cap_node.at[node, comp]
        if gw > 0:
            S[(node, comp)] = (cf[COMP_SERIES[comp]][:, :, cols] @ w) * gw
    return S


def summarise(label, parts: dict, cap: dict, stor_gw, stor_gwh, years, rng) -> dict:
    """parts: comp -> GW series; cap: comp -> GW."""
    wind = sum((parts[c] for c in ("onwind", "offwind") if c in parts), np.zeros_like(next(iter(parts.values()))))
    pv = sum((parts[c] for c in ("pv_central", "pv_dist") if c in parts), np.zeros_like(wind))
    cw = cap.get("onwind", 0) + cap.get("offwind", 0)
    cp = cap.get("pv_central", 0) + cap.get("pv_dist", 0)
    re = wind + pv
    r = {"area": label, "wind_GW": cw, "pv_GW": cp, "pv_central_GW": cap.get("pv_central", 0),
         "pv_dist_GW": cap.get("pv_dist", 0), "storage_src_GW": stor_gw, "storage_src_GWh": stor_gwh}
    for name, x, c in (("wind", wind, cw), ("pv", pv, cp), ("re", re, cw + cp)):
        if c <= 0:
            continue
        r[f"{name}_cf_mean_control"] = x.mean() / c
        r[f"{name}_credit"] = p5(x[:, :, None])[0] / c
        r[f"{name}_firm_GW"] = p5(x[:, :, None])[0]
        lo, hi = p5_boot(x[:, :, None], years, rng)
        r[f"{name}_credit_ci90_lo"], r[f"{name}_credit_ci90_hi"] = lo[0] / c, hi[0] / c
        r[f"{name}_credit_by_hour"] = "|".join(f"{v:.3f}" for v in np.quantile(x, Q, axis=0) / c)
    if cw + cp > 0 and stor_gw > 0:
        e = stor_gwh * ETA_USABLE
        y = storage_dispatch(re[:, :, None], np.array([stor_gw]), np.array([e]))
        r["re_storage_firm_GW"] = p5(y)[0]
        r["re_storage_credit"] = p5(y)[0] / (cw + cp)
    else:
        r["re_storage_firm_GW"] = r.get("re_firm_GW", 0.0)
        r["re_storage_credit"] = r.get("re_credit", np.nan)
    return r


def assess_fleet(cf, years, cells, proj, cap_node, stor_node, node_prov) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(2025)
    W = fleet_weights(cells, proj, cap_node)
    S = fleet_series(cf, W, cap_node)
    comps = list(COMP_SERIES)

    def collect(nodes):
        parts, cap = {}, {}
        for c in comps:
            xs = [S[(n, c)] for n in nodes if (n, c) in S]
            if xs:
                parts[c] = sum(xs)
            cap[c] = float(cap_node.loc[nodes, c].sum())
        sg = float(stor_node.loc[nodes, "storage_src_GW"].sum())
        sh = float(stor_node.loc[nodes, "storage_src_GWh"].sum())
        return parts, cap, sg, sh

    rows = []
    for n in cap_node.index:
        parts, cap, sg, sh = collect([n])
        if parts:
            rows.append({"level": "node", **summarise(n, parts, cap, sg, sh, years, rng)})
    for prov, nodes in node_prov.groupby(node_prov).groups.items():
        parts, cap, sg, sh = collect(list(nodes))
        if parts:
            rows.append({"level": "province", **summarise(prov, parts, cap, sg, sh, years, rng)})
    parts, cap, sg, sh = collect(list(cap_node.index))
    nat = summarise("China (copper plate)", parts, cap, sg, sh, years, rng)
    rows.append({"level": "national", **nat})

    df = pd.DataFrame(rows)
    # national without inter-provincial sharing: sum of provincial firm power
    pr = df[df["level"] == "province"]
    iso = {"level": "national", "area": "China (sum of provinces)"}
    for k in ("wind", "pv", "re", "re_storage"):
        fcol = f"{k}_firm_GW"
        cap_tot = pr["wind_GW"].sum() * (k == "wind") + pr["pv_GW"].sum() * (k == "pv") + \
            (pr["wind_GW"].sum() + pr["pv_GW"].sum()) * (k in ("re", "re_storage"))
        iso[fcol] = pr[fcol].sum()
        iso[f"{k}_credit"] = iso[fcol] / cap_tot
    for c in ("wind_GW", "pv_GW", "pv_central_GW", "pv_dist_GW", "storage_src_GW", "storage_src_GWh"):
        iso[c] = pr[c].sum()
    df = pd.concat([df, pd.DataFrame([iso])], ignore_index=True)
    return df, S


# ============================================================
# 5. CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default="data/firm_capacity/control_hours_cells.nc")
    ap.add_argument("--cells", default="data/firm_capacity/grid_cells.csv")
    ap.add_argument("--projects", default="data/firm_capacity/projects.csv")
    ap.add_argument("--calib", default="data/firm_capacity/calibration.csv")
    ap.add_argument("--cap_node", default="data/firm_capacity/inputs/re_capacity_by_node_2025.csv")
    ap.add_argument("--policy", default="data/firm_capacity/inputs/storage_policy_by_province.csv")
    ap.add_argument("--out_dir", default="results/firm_capacity")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    out = root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(root / args.cells)
    proj = pd.read_csv(root / args.projects)
    calib = pd.read_csv(root / args.calib)
    capn = pd.read_csv(root / args.cap_node).set_index("node")
    pol = pd.read_csv(root / args.policy)
    policy = {r.province: dict(wind_ratio=r.wind_ratio, pv_ratio=r.pv_ratio, duration=r.duration_h)
              for r in pol.itertuples()}

    print("[1] loading control-hour cube")
    cf, years = load_cf(root / args.ctrl, cells, calib)

    print("[2] project level")
    pj = assess_projects(cf, years, cells, proj, policy)
    pj.drop(columns=["series"]).to_csv(out / "project_credit.csv", index=False)

    print("[3] node / province / national")
    cap_node = capn[["onwind", "offwind", "pv_central", "pv_dist"]].fillna(0.0)
    stor_node = capn[["storage_src_GW", "storage_src_GWh"]].fillna(0.0)
    fleet, S = assess_fleet(cf, years, cells, proj, cap_node, stor_node, capn["province"])
    fleet.to_csv(out / "fleet_credit.csv", index=False)

    # hourly national profile of the fleet for plots
    nat = {c: sum(v for (n, cc), v in S.items() if cc == c) for c in COMP_SERIES}
    prof = pd.DataFrame({c: v.ravel() for c, v in nat.items() if not np.isscalar(v)})
    prof.insert(0, "hour", np.tile(["17-18", "18-19", "19-20", "20-21"], len(years)))
    prof.insert(0, "year", np.repeat(years, 4))
    prof.to_csv(out / "national_control_hours_GW.csv", index=False)
    print(f"[ok] results in {out}")


if __name__ == "__main__":
    main()
