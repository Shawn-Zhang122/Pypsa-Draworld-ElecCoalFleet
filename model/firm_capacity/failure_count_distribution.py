#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Empirical distribution of the seasonal failure count X.

For a fixed asset (project or fleet, with fixed storage), let
    I_t = 1 if output in control hour t < THRESHOLD (10 % of RE capacity)
    X   = sum_t I_t   over the N control hours of one summer
          (Jul–Aug x 17-18..20-21 BJT -> N = 62 x 4 = 248).
Weather is the only random input: placing the same asset into each of the
30 ERA5 summers (1992–2021) gives 30 draws of X -- no distributional assumption.

Compared against the textbook Binomial(N, p_hat) (i.i.d. hours, p_hat = pooled
failure rate). Cases:
  design_2h / design_4h : storage sized so the pooled 30-year P5 = 10 %
                          exactly (p_hat ~ 5 %), i.e. the asset just meets
                          the 规划 threshold on the 95 % definition
  as_built              : projects without storage; fleets with their
                          allocated source-side storage

Outputs (results/firm_capacity/failure_count/):
  X_by_year_projects.csv   X per (site, case, year)
  X_summary_projects.csv   per site: mean, sd, quantiles, binomial sd,
                           dispersion = var_emp / var_binom, P(X > 5 % N)
  X_by_year_fleet.csv      provinces / nodes / national
  X_summary_fleet.csv
  X_pooled_distribution.csv  design-case X pooled over sites vs binomial pmf
  failure_rate_by_hour.csv   p by control hour (non-identical hours)
  failure_clustering.csv     day-to-day persistence of failure evenings
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import assess_firm_capacity as af


THRESHOLD = 0.10


# ============================================================
# 1. Core statistics
# ============================================================

def x_by_year(y: np.ndarray, years: np.ndarray, thr: float = THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """y: (day, hour, M) per unit capacity -> X (n_year, M), I (day, hour, M)."""
    fail = y < thr - 1e-9
    uy = np.unique(years)
    return np.stack([fail[years == yr].sum((0, 1)) for yr in uy]), fail


def summarise_x(X: np.ndarray, n: int) -> pd.DataFrame:
    """X: (n_year, M)."""
    p = X.sum(0) / (n * X.shape[0])
    var_b = n * p * (1 - p)
    var_e = X.var(0, ddof=1)
    k5 = int(np.floor(0.05 * n))
    q = np.quantile(X, [0.0, 0.1, 0.5, 0.9, 1.0], axis=0)
    return pd.DataFrame({
        "N_hours_per_summer": n,
        "p_hat": p,
        "X_mean": X.mean(0),
        "X_sd": np.sqrt(var_e),
        "X_min": q[0], "X_p10": q[1], "X_median": q[2], "X_p90": q[3], "X_max": q[4],
        "binom_sd": np.sqrt(var_b),
        "binom_p10": stats.binom.ppf(0.1, n, p), "binom_p90": stats.binom.ppf(0.9, n, p),
        "dispersion_var_ratio": np.where(var_b > 0, var_e / np.maximum(var_b, 1e-12), np.nan),
        "share_years_X_gt_5pct": (X > k5).mean(0),
        "binom_P_X_gt_5pct": stats.binom.sf(k5, n, p),
        "worst_year_X_share": X.max(0) / n,
    })


def clustering(fail: np.ndarray) -> dict:
    """fail: (day, hour, M). Persistence of 'failure evenings' (>=1 failed hour)."""
    ev = fail.any(1)                                       # (day, M)
    pe = ev.mean()
    # consecutive evenings within the same summer only (62-day blocks)
    same = (np.arange(ev.shape[0] - 1) % 62) != 61
    a, b = ev[:-1][same], ev[1:][same]
    p_next = (a & b).sum() / max(a.sum(), 1)
    # within-evening: share of failure evenings where all 4 hours fail
    all4 = fail.all(1).sum() / max(ev.sum(), 1)
    hrs_per_fail_evening = fail.sum() / max(ev.sum(), 1)
    return dict(p_fail_evening=pe, p_fail_next_evening_given_fail=p_next,
                lift_vs_independent=p_next / pe if pe > 0 else np.nan,
                failed_hours_per_failure_evening=hrs_per_fail_evening,
                share_failure_evenings_all_4_hours=all4,
                iid_expected_hours_per_failure_evening=(fail.mean() * 4) / max(1 - (1 - fail.mean()) ** 4, 1e-12))


def design_output(g: np.ndarray, dur: float) -> tuple[np.ndarray, np.ndarray]:
    r = af.required_storage(g, dur, THRESHOLD)
    ok = ~np.isnan(r)
    y = np.full_like(g, np.nan)
    if ok.any():
        rr = r[ok]
        y[:, :, ok] = af.storage_dispatch(g[:, :, ok], rr, rr * dur * af.ETA_USABLE)
    return y, r


# ============================================================
# 2. Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default="data/firm_capacity/control_hours_cells.nc")
    ap.add_argument("--cells", default="data/firm_capacity/grid_cells.csv")
    ap.add_argument("--projects", default="data/firm_capacity/projects.csv")
    ap.add_argument("--calib", default="data/firm_capacity/calibration.csv")
    ap.add_argument("--cap_node", default="data/firm_capacity/inputs/re_capacity_by_node_2025.csv")
    ap.add_argument("--out_dir", default="results/firm_capacity/failure_count")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    out = root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(root / args.cells)
    proj = pd.read_csv(root / args.projects)
    calib = pd.read_csv(root / args.calib)
    cf, years = af.load_cf(root / args.ctrl, cells, calib)
    uy = np.unique(years)
    n = int((years == uy[0]).sum() * 4)
    col = pd.Series(np.arange(len(cells)), index=cells["cell_id"].values)

    # ---------------- project sites (unique cell x technology)
    proj = proj[proj["cell_id"].isin(col.index) & (proj["status"] == "operating")]
    proj = proj.assign(series=np.where(proj["tech"] == "solar", "pv_fixed", proj["tech"]))
    sites = proj.groupby(["series", "cell_id"]).agg(
        province=("province", "first"), node=("node", "first"),
        capacity_mw=("capacity_mw", "sum"), n_phases=("gem_id", "size")).reset_index()

    rows_y, rows_s, pooled, hour_rows, clus_rows = [], [], {}, [], []
    for series, grp in sites.groupby("series"):
        g = cf[series][:, :, col[grp["cell_id"]].values]
        cases = {"as_built": (g, np.zeros(len(grp)))}
        for dur in (2, 4):
            y, r = design_output(g, dur)
            cases[f"design_{dur}h"] = (y, r)
        for case, (y, r) in cases.items():
            ok = ~np.isnan(y).any((0, 1))
            if not ok.any():
                continue
            X, fail = x_by_year(y[:, :, ok], years)
            meta = grp[ok].reset_index(drop=True)
            s = summarise_x(X, n)
            s.insert(0, "storage_ratio", r[ok])
            s.insert(0, "case", case)
            rows_s.append(pd.concat([meta, s], axis=1))
            yy = pd.DataFrame(X, index=uy, columns=meta["cell_id"]).stack().rename("X").reset_index()
            yy.columns = ["year", "cell_id", "X"]
            yy.insert(0, "case", case); yy.insert(0, "series", series)
            rows_y.append(yy)
            pooled[(series, case)] = X.ravel()
            pr = fail.mean((0, 2))
            hour_rows.append({"entity": f"projects:{series}", "case": case,
                              **{h: v for h, v in zip(["17-18", "18-19", "19-20", "20-21"], pr)}})
            clus_rows.append({"entity": f"projects:{series}", "case": case, **clustering(fail)})
        print(f"  {series}: {len(grp)} sites")

    pd.concat(rows_y).to_csv(out / "X_by_year_projects.csv", index=False)
    summ = pd.concat(rows_s, ignore_index=True)
    summ.to_csv(out / "X_summary_projects.csv", index=False)

    # pooled design-case distribution vs binomial with the same pooled p
    pd_rows = []
    for (series, case), X in pooled.items():
        if not case.startswith("design"):
            continue
        p = X.mean() / n
        k = np.arange(0, n + 1)
        emp = np.bincount(X.astype(int), minlength=n + 1)[: n + 1] / len(X)
        pd_rows.append(pd.DataFrame({"series": series, "case": case, "X": k,
                                     "empirical_pmf": emp,
                                     "binomial_pmf": stats.binom.pmf(k, n, p)}))
    pd.concat(pd_rows).query("empirical_pmf > 0 or binomial_pmf > 1e-6") \
        .to_csv(out / "X_pooled_distribution.csv", index=False)

    # ---------------- fleets (node / province / national), as built and design
    capn = pd.read_csv(root / args.cap_node).set_index("node")
    cap_node = capn[["onwind", "offwind", "pv_central", "pv_dist"]].fillna(0.0)
    W = af.fleet_weights(cells, pd.read_csv(root / args.projects), cap_node)
    S = af.fleet_series(cf, W, cap_node)
    groups = {("node", n_): [n_] for n_ in cap_node.index}
    groups.update({("province", p): list(ix) for p, ix in capn.groupby("province").groups.items()})
    groups[("national", "China (copper plate)")] = list(cap_node.index)

    fy, fs = [], []
    for (lvl, name), nodes in groups.items():
        for tech, comps in (("wind", ("onwind", "offwind")), ("pv", ("pv_central", "pv_dist")),
                            ("re", ("onwind", "offwind", "pv_central", "pv_dist"))):
            xs = [S[(nd, c)] for nd in nodes for c in comps if (nd, c) in S]
            capgw = float(cap_node.loc[nodes, list(comps)].sum().sum())
            if not xs or capgw <= 0:
                continue
            g = (sum(xs) / capgw)[:, :, None]
            cases = {"no_storage": (g, np.array([0.0]))}
            if tech == "re":
                sg = float(capn.loc[nodes, "storage_src_GW"].sum()) / capgw
                se = float(capn.loc[nodes, "storage_src_GWh"].sum()) * af.ETA_USABLE / capgw
                cases["as_built"] = (af.storage_dispatch(g, np.array([sg]), np.array([se])), np.array([sg]))
            for dur in (2, 4):
                cases[f"design_{dur}h"] = design_output(g, dur)
            for case, (y, r) in cases.items():
                if np.isnan(y).any():
                    continue
                X, fail = x_by_year(y, years)
                s = summarise_x(X, n).iloc[0].to_dict()
                fs.append({"level": lvl, "area": name, "tech": tech, "case": case,
                           "storage_ratio": float(r[0]), "capacity_GW": capgw, **s,
                           **clustering(fail)})
                fy += [{"level": lvl, "area": name, "tech": tech, "case": case, "year": yr, "X": int(v)}
                       for yr, v in zip(uy, X[:, 0])]
                if lvl == "national":
                    hour_rows.append({"entity": f"national:{tech}", "case": case,
                                      **{h: v for h, v in zip(["17-18", "18-19", "19-20", "20-21"],
                                                              fail.mean((0, 2)))}})
    pd.DataFrame(fy).to_csv(out / "X_by_year_fleet.csv", index=False)
    pd.DataFrame(fs).to_csv(out / "X_summary_fleet.csv", index=False)
    pd.DataFrame(hour_rows).to_csv(out / "failure_rate_by_hour.csv", index=False)
    pd.DataFrame(clus_rows + [{k: v for k, v in r.items() if k in
                               ("level", "area", "tech", "case", "p_fail_evening",
                                "p_fail_next_evening_given_fail", "lift_vs_independent",
                                "failed_hours_per_failure_evening",
                                "share_failure_evenings_all_4_hours",
                                "iid_expected_hours_per_failure_evening")}
                              for r in fs if r["level"] != "node"]) \
        .to_csv(out / "failure_clustering.csv", index=False)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
