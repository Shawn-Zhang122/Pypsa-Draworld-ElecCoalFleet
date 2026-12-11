#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Figures for the firm-capacity (置信出力) results -> results/firm_capacity/fig_*.png"""

from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


C = {"wind": "#2a78d6", "pv": "#eb6834", "re": "#1baf7a", "stor": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def provincial_bars(fleet: pd.DataFrame, out: Path):
    pr = fleet[fleet["level"] == "province"].sort_values("re_storage_credit")
    nat = fleet[fleet["area"].str.startswith("China")]
    rows = pd.concat([pr, nat])
    y = np.arange(len(rows))
    h = 0.2
    fig, ax = plt.subplots(figsize=(7.5, 9))
    for k, (col, lab, c) in enumerate((("wind_credit", "Wind", C["wind"]), ("pv_credit", "PV", C["pv"]),
                                       ("re_credit", "Wind+PV", C["re"]),
                                       ("re_storage_credit", "Wind+PV+source-side storage", C["stor"]))):
        ax.barh(y + (1.5 - k) * h, rows[col].fillna(0) * 100, height=h * 0.9, color=c, label=lab)
    ax.axvline(10, color=INK, lw=1, ls="--")
    ax.text(10.2, len(rows) - 0.4, "10 % (new centralised)", color=INK, fontsize=8, va="top")
    ax.axvline(8, color=INK2, lw=0.8, ls=":")
    ax.text(8.2, len(rows) + 0.4, "8 % national avg target", color=INK2, fontsize=8, va="top")
    ax.set_yticks(y, rows["area"])
    ax.set_xlabel("Firm-capacity credit (P5 of output in Jul–Aug 17–21 BJT, % of installed capacity)")
    ax.set_title("Firm-capacity credit by province, end-2025 fleet, ERA5 1992–2021", loc="left", color=INK)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "fig_province_credit.png")
    plt.close(fig)


def project_map(pj: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (tech, lab) in zip(axes, (("wind", "Wind projects"), ("solar", "PV projects (fixed tilt)"))):
        d = pj[(pj["tech"] != "solar") if tech == "wind" else (pj["tech"] == "solar")]
        d = d[d["status"] == "operating"].sort_values("credit_p5")
        sc = ax.scatter(d["lon"], d["lat"], c=d["credit_p5"] * 100, s=np.clip(d["capacity_mw"] / 20, 2, 40),
                        cmap="Blues", vmin=0, vmax=max(5, np.nanquantile(d["credit_p5"] * 100, 0.99)),
                        edgecolors="none")
        ax.set_title(f"{lab}: P5 credit without storage", loc="left", color=INK)
        ax.set_xlim(73, 136); ax.set_ylim(17, 54)
        ax.set_xlabel("lon")
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label("% of capacity")
    axes[0].set_ylabel("lat")
    fig.savefig(out / "fig_project_credit_map.png")
    plt.close(fig)


def required_storage(pj: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, 60, 61)
    for tech, lab, c in (("onwind", "Onshore wind", C["wind"]), ("solar", "PV", C["pv"]),
                         ("offwind", "Offshore wind", C["re"])):
        d = pj[(pj["tech"] == tech) & (pj["status"] == "operating")]
        v = d["req_storage_ratio_2h_for_10pct"] * 100
        ax.hist(v.dropna(), bins=bins, weights=d.loc[v.notna(), "capacity_mw"] / d["capacity_mw"].sum() * 100,
                histtype="step", lw=2, color=c, label=f"{lab} (median {np.nanmedian(v):.0f} %)")
    ax.set_xlabel("2 h source-side storage needed for 10 % credit (% of project capacity)")
    ax.set_ylabel("% of capacity")
    ax.set_title("Storage needed per project to reach the 10 % threshold", loc="left", color=INK)
    ax.legend(frameon=False)
    fig.savefig(out / "fig_required_storage.png")
    plt.close(fig)


def x_distribution(fc: Path, out: Path):
    pdist = pd.read_csv(fc / "X_pooled_distribution.csv")
    d = pdist[pdist["case"] == "design_2h"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, (s, lab) in zip(axes, (("onwind", "Onshore wind"), ("offwind", "Offshore wind"),
                                   ("pv_fixed", "PV"))):
        x = d[d["series"] == s]
        if x.empty:
            continue
        b = (x["X"] // 4) * 4                                   # 4-hour bins (one evening)
        g = x.groupby(b)[["empirical_pmf", "binomial_pmf"]].sum()
        ax.bar(g.index + 2, g["empirical_pmf"] * 100, width=3.6, color=C["wind"],
               label="ERA5 empirical (30 summers)")
        ax.step(np.r_[g.index, g.index[-1] + 4], np.r_[g["binomial_pmf"], g["binomial_pmf"].iloc[-1]] * 100,
                where="post", color=C["pv"], lw=2, label="Binomial (i.i.d., same p)")
        ax.axvline(0.05 * 248, color=INK, lw=0.8, ls="--")
        ax.set_xlim(0, max(40, x.loc[x["empirical_pmf"] > 0, "X"].quantile(0.99) + 5))
        ax.set_title(f"{lab}", loc="left", color=INK)
        ax.set_xlabel("X = failed control hours per summer (N = 248)")
    axes[0].set_ylabel("% of site-summers (4-hour bins)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Seasonal failure count, sites with 2 h storage sized to exactly 10 % P5 credit",
                 x=0.01, ha="left", color=INK)
    fig.savefig(out / "fig_X_distribution_projects.png")
    plt.close(fig)

    fy = pd.read_csv(fc / "X_by_year_fleet.csv")
    nat = fy[(fy["level"] == "national") & (fy["tech"] == "re")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for case, c, off in (("design_2h", C["wind"], -0.2), ("as_built", C["stor"], 0.2)):
        x = nat[nat["case"] == case]
        ax.bar(x["year"] + off, x["X"], width=0.4, color=c, label=case.replace("_", " "))
    ax.axhline(0.05 * 248, color=INK, lw=0.8, ls="--")
    ax.text(nat["year"].min(), 0.05 * 248 + 0.5, "5 % of 248", fontsize=8, color=INK)
    ax.set_ylabel("X (hours < 10 % of capacity)")
    ax.set_title("National wind+PV fleet: failure hours per summer", loc="left", color=INK)
    ax.legend(frameon=False)
    fig.savefig(out / "fig_X_by_year_national.png")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2]
    out = root / "results/firm_capacity"
    fleet = pd.read_csv(out / "fleet_credit.csv")
    pj = pd.read_csv(out / "project_credit.csv")
    provincial_bars(fleet, out)
    project_map(pj, out)
    required_storage(pj, out)
    if (out / "failure_count").exists():
        x_distribution(out / "failure_count", out)
    print("[ok] figures")


if __name__ == "__main__":
    main()
