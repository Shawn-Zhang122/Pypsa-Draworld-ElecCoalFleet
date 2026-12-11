#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compile end-2025 provincial wind / PV capacity for the firm-capacity study.

Raw research table: data/firm_capacity/inputs/raw/prov_capacity_2025_research.csv
(sources in prov_capacity_2025_sources.md). Gaps are filled, never silently:

  PV (total / centralised / distributed)  NEA 2025年光伏发电建设情况 - complete, exact
  wind total   official where published (CEC top-10, provincial 统计公报);
               remaining provinces share  national 640.01 GW - sum(official)
               in proportion to the CWEA 2025 吊装 map (GEM operating+construction
               where CWEA is blank)
  offshore     official where published; residual of the NEA national ~47 GW
               split by GEM operating offshore capacity
Every filled value carries a *_source flag.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


NATIONAL_WIND_GW = 640.01
NATIONAL_OFFWIND_GW = 47.0

# official provincial values found outside the main table (sources md, §wind)
EXTRA_WIND = {"Guizhou": 9.5545,     # 贵州省统计局 2025统计公报
              "Fujian": 8.4403,      # 福建省统计局 2025统计公报
              "Ningxia": 15.5137}    # 宁夏统计局 2025统计公报
EXTRA_OFFWIND = {"Fujian": 4.23}     # 福建"海上福建"规划报道 (search snippet, unverified)


def main():
    root = Path(__file__).resolve().parents[2]
    d = root / "data/firm_capacity/inputs"
    raw = pd.read_csv(d / "raw/prov_capacity_2025_research.csv")
    raw["province_en"] = raw["province_en"].str.strip()
    nat = raw[raw["province_en"] == "National"].iloc[0]
    df = raw[raw["province_en"] != "National"].set_index("province_en").copy()
    proj = pd.read_csv(root / "data/firm_capacity/projects.csv")
    gem = proj.pivot_table(index="province", columns=["tech", "status"], values="capacity_mw",
                           aggfunc="sum").fillna(0) / 1e3

    # ---------------- wind total
    for p, v in EXTRA_WIND.items():
        df.loc[p, "wind_total_GW"] = v
    df["wind_total_source"] = np.where(df["wind_total_GW"].notna(), "official", "")
    miss = df["wind_total_GW"].isna()
    gem_w = (gem.get(("onwind", "operating"), 0) + gem.get(("onwind", "construction"), 0)
             + gem.get(("offwind", "operating"), 0) + gem.get(("offwind", "construction"), 0))
    w = df.loc[miss, "wind_cwea_hoisted_GW"].copy()
    src = pd.Series("residual x CWEA hoisted share", index=w.index)
    src[w.isna()] = "residual x GEM share"
    w = w.fillna(gem_w.reindex(w.index))
    resid = NATIONAL_WIND_GW - df.loc[~miss, "wind_total_GW"].sum()
    df.loc[miss, "wind_total_GW"] = w * resid / w.sum()
    df.loc[miss, "wind_total_source"] = src
    print(f"wind: official {(~miss).sum()} provinces, residual {resid:.1f} GW over {miss.sum()} "
          f"(scale vs CWEA/GEM {resid / w.sum():.3f})")

    # ---------------- offshore
    for p, v in EXTRA_OFFWIND.items():
        df.loc[p, "offwind_GW"] = v
    known_off = df["offwind_GW"].notna() & (df["offwind_GW"] > 0)
    df["offwind_source"] = np.where(known_off, "official", "")
    df.loc[df.index.isin(["Fujian"]), "offwind_source"] = "snippet (unverified)"
    gem_off = gem.get(("offwind", "operating"), pd.Series(dtype=float)).reindex(df.index).fillna(0)
    cand = (~known_off) & (gem_off > 0)
    resid_off = NATIONAL_OFFWIND_GW - df.loc[known_off, "offwind_GW"].sum()
    df.loc[cand, "offwind_GW"] = gem_off[cand] * resid_off / gem_off[cand].sum()
    df.loc[cand, "offwind_source"] = "residual x GEM operating share"
    df["offwind_GW"] = df["offwind_GW"].fillna(0.0)
    df["offwind_GW"] = np.minimum(df["offwind_GW"], df["wind_total_GW"])
    df["onwind_GW"] = df["wind_total_GW"] - df["offwind_GW"]
    print(f"offshore: residual {resid_off:.1f} GW over {cand.sum()} provinces")

    df["pv_source"] = "official (NEA)"
    out = df.reset_index()
    out.to_csv(d / "prov_capacity_2025.csv", index=False)
    print(out[["province_en", "onwind_GW", "offwind_GW", "wind_total_GW", "wind_total_source",
               "offwind_source", "solar_central_GW", "solar_distributed_GW"]].round(2).to_string())
    print("sums:", out[["onwind_GW", "offwind_GW", "wind_total_GW", "solar_total_GW"]].sum().round(1).to_dict())


if __name__ == "__main__":
    main()
