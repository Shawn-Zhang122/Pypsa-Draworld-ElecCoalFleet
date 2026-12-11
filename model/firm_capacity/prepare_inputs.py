#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Turn the end-2025 statistics in data/firm_capacity/inputs/ into model inputs.

  re_capacity_by_node_2025.csv        onwind, offwind, pv_central, pv_dist (GW),
                                      source-side storage (GW, GWh) per 33-node
  storage_policy_by_province.csv      配储 ratio / duration used at project level

Provincial -> node split (Hebei: 冀北/河北南网, Inner Mongolia: 蒙东/蒙西) uses
the published grid-area figures when present in prov_capacity_2025.csv
(rows named HEBEI_NORTH, HEBEI_SOUTH, NM_EAST, NM_WEST), otherwise the GEM
capacity shares of each technology.

Source-side (新能源配建) storage is only published nationally
(NEA 2026 report: 50.203 GW / 134.45 GWh at end-2025). It is allocated to
provinces in proportion to  sum_tech(policy ratio x 2021-2025 additions),
the additions taken from GEM start years, and energy follows each province's
policy duration rescaled to the national GWh.
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


NATIONAL_SRC_STORAGE_GW = 50.203
NATIONAL_SRC_STORAGE_GWH = 134.45
SPLIT_NODES = {"Hebei": ("HEBEI_NORTH", "HEBEI_SOUTH"),
               "Inner Mongolia": ("NM_EAST", "NM_WEST")}


def parse_pct(x, default):
    """'10-20' -> 15 ; '15' -> 15 ; blank -> default (all in %)."""
    if pd.isna(x) or str(x).strip() == "":
        return default
    s = str(x).replace("%", "").replace("～", "-").replace("~", "-").replace("–", "-")
    parts = [float(p) for p in s.split("-") if p.strip()]
    return float(np.mean(parts)) if parts else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/firm_capacity/inputs")
    ap.add_argument("--projects", default="data/firm_capacity/projects.csv")
    ap.add_argument("--mapping", default="config/region_province_node_33.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    d = root / args.in_dir
    cap = pd.read_csv(d / "prov_capacity_2025.csv")
    cap["province_en"] = cap["province_en"].astype(str).str.strip()
    cap = cap.set_index("province_en")
    pol_raw = pd.read_csv(d / "prov_storage_policy.csv")
    proj = pd.read_csv(root / args.projects)

    # ---------------- policy table
    pol = pd.DataFrame({
        "province": pol_raw["province_en"].str.strip(),
        "wind_ratio": [parse_pct(x, 10) / 100 for x in pol_raw["wind_ratio_pct"]],
        "pv_ratio": [parse_pct(x, 10) / 100 for x in pol_raw["pv_ratio_pct"]],
        "duration_h": [parse_pct(x, 2) for x in pol_raw["duration_h"]],
        "policy_year": pol_raw.get("policy_year"),
    }).drop_duplicates("province", keep="last")
    provs = sorted(proj["province"].unique())
    missing = [p for p in provs if p not in set(pol["province"])]
    if missing:
        pol = pd.concat([pol, pd.DataFrame({"province": missing, "wind_ratio": 0.10, "pv_ratio": 0.10,
                                            "duration_h": 2.0, "policy_year": "default"})])
    pol.to_csv(d / "storage_policy_by_province.csv", index=False)

    # ---------------- provincial RE capacity (GW)
    def g(p, c):
        v = cap.at[p, c] if (p in cap.index and c in cap.columns) else np.nan
        return float(v) if pd.notna(v) else np.nan

    rows = []
    for p in provs:
        wt, off = g(p, "wind_total_GW"), g(p, "offwind_GW")
        on = g(p, "onwind_GW")
        off = 0.0 if np.isnan(off) else off
        on = (wt - off) if np.isnan(on) and not np.isnan(wt) else on
        pc, pdist = g(p, "solar_central_GW"), g(p, "solar_distributed_GW")
        if np.isnan(pc) and not np.isnan(g(p, "solar_total_GW")):
            pc, pdist = g(p, "solar_total_GW"), 0.0
        rows.append(dict(province=p, onwind=on, offwind=off, pv_central=pc,
                         pv_dist=0.0 if np.isnan(pdist) else pdist))
    pc = pd.DataFrame(rows).set_index("province")
    if pc.isna().any().any():
        print("[warn] missing provincial capacity, filled from GEM operating+construction:\n",
              pc[pc.isna().any(axis=1)])
        gem = proj.pivot_table(index="province", columns="tech", values="capacity_mw", aggfunc="sum").fillna(0) / 1e3
        pc["onwind"] = pc["onwind"].fillna(gem.get("onwind"))
        pc["pv_central"] = pc["pv_central"].fillna(gem.get("solar"))
    pc = pc.fillna(0.0)

    # ---------------- source-side storage allocation
    new = proj[proj["start_year"].between(2021, 2025)]
    add = new.assign(t=np.where(new["tech"] == "solar", "pv", "wind")) \
             .pivot_table(index="province", columns="t", values="capacity_mw", aggfunc="sum").fillna(0)
    pl = pol.set_index("province")
    wgt = (add.get("wind", 0) * pl["wind_ratio"].reindex(add.index)
           + add.get("pv", 0) * pl["pv_ratio"].reindex(add.index)).fillna(0)
    s_gw = NATIONAL_SRC_STORAGE_GW * wgt / wgt.sum()
    e_raw = s_gw * pl["duration_h"].reindex(s_gw.index).fillna(2.0)
    s_gwh = e_raw * NATIONAL_SRC_STORAGE_GWH / e_raw.sum()
    pc["storage_src_GW"] = s_gw.reindex(pc.index).fillna(0.0)
    pc["storage_src_GWh"] = s_gwh.reindex(pc.index).fillna(0.0)

    # ---------------- province -> node
    gem_node = proj.assign(t=proj["tech"].replace({"solar": "pv"})) \
                   .pivot_table(index="node", columns="t", values="capacity_mw", aggfunc="sum").fillna(0)
    out = []
    for p, r in pc.iterrows():
        if p not in SPLIT_NODES:
            out.append({"node": p, "province": p, **r.to_dict()})
            continue
        nodes = SPLIT_NODES[p]
        for n in nodes:
            row = {"node": n, "province": p}
            for c in r.index:
                if n in cap.index and c in ("onwind", "offwind", "pv_central", "pv_dist") and \
                        pd.notna(g(n, {"onwind": "onwind_GW", "offwind": "offwind_GW",
                                       "pv_central": "solar_central_GW",
                                       "pv_dist": "solar_distributed_GW"}[c])):
                    row[c] = g(n, {"onwind": "onwind_GW", "offwind": "offwind_GW",
                                   "pv_central": "solar_central_GW", "pv_dist": "solar_distributed_GW"}[c])
                    continue
                t = {"onwind": "onwind", "offwind": "offwind", "pv_central": "pv",
                     "pv_dist": "pv", "storage_src_GW": "pv", "storage_src_GWh": "pv"}[c]
                if c.startswith("storage"):
                    tot = gem_node.loc[list(nodes), ["onwind", "pv"]].sum(1)
                    share = tot[n] / tot.sum()
                else:
                    col = gem_node.get(t, pd.Series(0, index=gem_node.index))
                    s = col.reindex(list(nodes)).fillna(0)
                    share = s[n] / s.sum() if s.sum() > 0 else 0.5
                row[c] = r[c] * share
            out.append(row)
    node = pd.DataFrame(out)
    node.to_csv(d / "re_capacity_by_node_2025.csv", index=False)
    print(node.round(2).to_string())
    print("totals GW:", node[["onwind", "offwind", "pv_central", "pv_dist", "storage_src_GW",
                              "storage_src_GWh"]].sum().round(1).to_dict())


if __name__ == "__main__":
    main()
