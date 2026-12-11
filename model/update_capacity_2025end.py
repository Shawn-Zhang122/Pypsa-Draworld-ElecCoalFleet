#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Refresh the non-fossil calibration workbook to end-2025 statistics.

Reads   data/raw/Calibration_Capacity_nonfossilfuel_mannualcollection-2025.xlsx  (cap0_2025)
        data/firm_capacity/inputs/prov_capacity_2025.csv      (compiled, flagged)
        data/firm_capacity/inputs/re_capacity_by_node_2025.csv (node split)
Writes  data/raw/Calibration_Capacity_nonfossilfuel_mannualcollection-2025end.xlsx
        sheet cap0_2025 (same layout, so build_nonfossil_generators.py reads it
        unchanged) + sheet 'sources' recording what changed and from where.

Updated columns (GW):
  Onshore Wind, Offshore Wind, SolarPV   node level, NEA/CEC end-2025 (+ flagged fills)
  Nuclear                                CEC end-2025, exact
  Hydro                                  where CEC hydro incl. pumped is published:
                                         that value minus the sheet's PumpHydro
  Battery                                NEA new-type storage: published provinces exact,
                                         the national remainder split by previous shares
  Max load                               where a 2025 peak was found
Everything else keeps its previous value.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


NATIONAL_STORAGE_GW = 136.0
SPLIT = {"Hebei": ("HEBEI_NORTH", "HEBEI_SOUTH"), "Inner Mongolia": ("NM_EAST", "NM_WEST")}


def main():
    root = Path(__file__).resolve().parents[1]
    src = root / "data/raw/Calibration_Capacity_nonfossilfuel_mannualcollection-2025.xlsx"
    dst = src.with_name(src.stem + "end.xlsx")

    raw = pd.read_excel(src, sheet_name="cap0_2025", header=None, engine="openpyxl")
    hdr = raw.iloc[1].tolist()
    body = raw.iloc[2:].copy()
    body.columns = hdr
    is_row = body["BAs"].notna() & pd.to_numeric(body["Simulation Year"], errors="coerce").notna() \
        & ~body["BAs"].isin(["Inner Mongolia", "Hebei"])
    ba = body.loc[is_row, "BAs"].astype(str).str.strip()

    cap = pd.read_csv(root / "data/firm_capacity/inputs/prov_capacity_2025.csv").set_index("province_en")
    node = pd.read_csv(root / "data/firm_capacity/inputs/re_capacity_by_node_2025.csv").set_index("node")
    prov_of = node["province"]

    log = []

    def setv(i, col, v, why):
        old = body.at[i, col]
        body.at[i, col] = round(float(v), 4)
        log.append(dict(BA=body.at[i, "BAs"], column=col, old=old, new=round(float(v), 4), source=why))

    # previous battery shares for the national remainder
    bat_prev = pd.to_numeric(body.loc[is_row, "Battery"], errors="coerce").fillna(0)
    known_bat = {"Inner Mongolia": 20.26, "Xinjiang": 18.80, "Shandong": 11.21}
    known_nodes = [n for n in ba if prov_of.get(n) in known_bat]
    rest = bat_prev[~ba.isin(known_nodes)]
    rest_total = NATIONAL_STORAGE_GW - sum(known_bat.values())

    for i, n in ba.items():
        if n not in node.index:
            continue
        p = prov_of[n]
        r = node.loc[n]
        setv(i, "Onshore Wind", r["onwind"], f"wind: {cap.at[p, 'wind_total_source']}")
        setv(i, "Offshore Wind", r["offwind"], f"offshore: {cap.at[p, 'offwind_source'] or 'none'}")
        setv(i, "SolarPV", r["pv_central"] + r["pv_dist"], "NEA 2025年光伏发电建设情况")

        share = 1.0
        if p in SPLIT:   # split provincial-only items by the node's RE share
            re = node.loc[list(SPLIT[p]), ["onwind", "offwind", "pv_central", "pv_dist"]].sum(axis=1)
            share = re[n] / re.sum()

        if pd.notna(cap.at[p, "nuclear_GW"]):
            setv(i, "Nuclear", cap.at[p, "nuclear_GW"] * share, "CEC end-2025")
        hp = cap.at[p, "hydro_incl_pumped_GW"]
        if pd.notna(hp):
            ph = cap.at[p, "pumped_hydro_GW"]
            ph = float(ph) if pd.notna(ph) else float(pd.to_numeric(body.at[i, "PumpHydro"], errors="coerce") or 0) / share
            if pd.notna(cap.at[p, "pumped_hydro_GW"]):
                setv(i, "PumpHydro", ph * share, "CEC end-2025")
            setv(i, "Hydro", max(hp - ph, 0) * share, "CEC hydro incl. pumped minus PumpHydro")
        if p in known_bat:
            setv(i, "Battery", known_bat[p] * share, "NEA press conference 2026-01-30")
        else:
            setv(i, "Battery", rest_total * bat_prev[i] / rest.sum(),
                 "NEA national 136 GW remainder x previous share")
        ml = cap.at[p, "max_load_2025_GW"]
        if pd.notna(ml) and p not in SPLIT:
            setv(i, "Max load", ml, "2025 peak (see sources md)")

    out = raw.copy()
    out.iloc[2:, :] = body.values
    out.iloc[0, 1] = ("Unit: GW. End-2025 update 2026-12-11: NEA 2025年光伏发电建设情况; CEC 2025 provincial "
                      "tables; NEA 新型储能 2026-01-30; see sheet 'sources' and "
                      "data/firm_capacity/inputs/raw/prov_capacity_2025_sources.md")
    with pd.ExcelWriter(dst, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="cap0_2025", header=False, index=False)
        pd.DataFrame(log).to_excel(xw, sheet_name="sources", index=False)
    print(f"[ok] {dst.name}: {len(log)} cells updated")
    tot = body.loc[is_row, ["Onshore Wind", "Offshore Wind", "SolarPV", "Nuclear", "Hydro", "Battery"]] \
        .apply(pd.to_numeric, errors="coerce").sum().round(1)
    print(tot.to_dict())


if __name__ == "__main__":
    main()
