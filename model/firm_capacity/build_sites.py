#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Spatial layer for the firm-capacity (置信出力) assessment.

1. ERA5 grid cells (0.25°) -> province / 33-node, land-sea mask, population
   weight (for distributed PV), offshore cells -> nearest coastal province.
2. GEM wind & solar projects (operating + construction) -> ERA5 cell, node.

Outputs (data/firm_capacity/):
  grid_cells.csv   one row per ERA5 cell inside China or its near-shore waters
  projects.csv     one row per GEM wind/solar phase
"""

from __future__ import annotations
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr


SHP_DIR = "data/raw/中国标准地图-审图号GS(2020)4619号-shp格式"

PROV_CN_EN = {
    "北京": "Beijing", "天津": "Tianjin", "河北": "Hebei", "山西": "Shanxi",
    "内蒙古": "Inner Mongolia", "辽宁": "Liaoning", "吉林": "Jilin",
    "黑龙江": "Heilongjiang", "上海": "Shanghai", "江苏": "Jiangsu",
    "浙江": "Zhejiang", "安徽": "Anhui", "福建": "Fujian", "江西": "Jiangxi",
    "山东": "Shandong", "河南": "Henan", "湖北": "Hubei", "湖南": "Hunan",
    "广东": "Guangdong", "广西": "Guangxi", "海南": "Hainan", "重庆": "Chongqing",
    "四川": "Sichuan", "贵州": "Guizhou", "云南": "Yunnan", "西藏": "Tibet",
    "陕西": "Shaanxi", "甘肃": "Gansu", "青海": "Qinghai", "宁夏": "Ningxia",
    "新疆": "Xinjiang",
}

# grid-company split used by the 33-node model
HEBEI_NORTH_PREF_CN = {"张家口市", "承德市", "唐山市", "秦皇岛市", "廊坊市", "香河县"}
NM_EAST_PREF_CN = {"海拉尔市", "乌兰浩特市", "通辽市", "赤峰市", "霍林郭勒市"}
HEBEI_NORTH_PREF_EN = {"zhangjiakou", "chengde", "tangshan", "qinhuangdao", "langfang"}
NM_EAST_PREF_EN = {"hulunbuir", "hinggan league", "tongliao", "chifeng"}

OFFSHORE_REACH_KM = 120


# ============================================================
# 1. Helpers
# ============================================================

def node_of(province: str, pref_flag_north_or_east: bool) -> str:
    if province == "Hebei":
        return "HEBEI_NORTH" if pref_flag_north_or_east else "HEBEI_SOUTH"
    if province == "Inner Mongolia":
        return "NM_EAST" if pref_flag_north_or_east else "NM_WEST"
    return province


def load_polygons(root: Path):
    shp = root / SHP_DIR
    prov = gpd.read_file(shp / "省级行政区.shp")
    prov = prov[prov["NAME"].isin(PROV_CN_EN)].copy()
    prov["province"] = prov["NAME"].map(PROV_CN_EN)
    prov = prov[["province", "geometry"]].dissolve("province").reset_index()

    pref = gpd.read_file(shp / "中国地州界.shp")
    pref["split"] = pref["NAME"].isin(HEBEI_NORTH_PREF_CN | NM_EAST_PREF_CN)

    county = gpd.read_file(shp / "全国县级统计数据.shp")[["popu10000", "geometry"]]
    return prov, pref[["NAME", "split", "geometry"]], county


# ============================================================
# 2. Grid cells
# ============================================================

def build_grid(root: Path, static_nc: Path) -> pd.DataFrame:
    prov, pref, county = load_polygons(root)
    crs = prov.crs

    st = xr.open_dataset(static_nc)
    lat2, lon2 = np.meshgrid(st.latitude.values, st.longitude.values, indexing="ij")
    iy, ix = np.meshgrid(np.arange(st.sizes["latitude"]), np.arange(st.sizes["longitude"]), indexing="ij")
    cells = gpd.GeoDataFrame(
        {"iy": iy.ravel(), "ix": ix.ravel(), "lat": lat2.ravel(), "lon": lon2.ravel(),
         "lsm": st.lsm.values.ravel(), "height": st.height.values.ravel()},
        geometry=gpd.points_from_xy(lon2.ravel(), lat2.ravel()), crs="EPSG:4326",
    ).to_crs(crs)

    # land / inside-boundary cells
    j = gpd.sjoin(cells, prov, how="left", predicate="within").drop(columns="index_right")
    j = j[~j.index.duplicated()]

    # near-shore water cells -> nearest province within reach
    sea = j["province"].isna() & (j["lsm"] < 0.5)
    near = gpd.sjoin_nearest(j.loc[sea, ["geometry"]], prov, how="left",
                             max_distance=OFFSHORE_REACH_KM * 1e3, distance_col="dist_m")
    near = near[~near.index.duplicated()]
    j.loc[near.index, "province"] = near["province"]
    j["offshore"] = sea & j["province"].notna()
    j = j[j["province"].notna()].copy()

    # node split by prefecture
    jp = gpd.sjoin_nearest(j[["geometry"]], pref[["split", "geometry"]], how="left")
    jp = jp[~jp.index.duplicated()]
    j["node"] = [node_of(p, bool(s)) for p, s in zip(j["province"], jp["split"])]

    # population per cell: county population split evenly over the cells it holds
    land = j[~j["offshore"]]
    jc = gpd.sjoin(land[["geometry"]], county, how="inner", predicate="within")
    jc = jc[~jc.index.duplicated()]
    n_in = jc.groupby("index_right").size()
    jc["pop"] = jc["popu10000"] / jc["index_right"].map(n_in)
    j["pop"] = jc["pop"].reindex(j.index).fillna(0.0)
    # counties too small to contain a cell centre -> nearest cell
    missing = county.loc[~county.index.isin(n_in.index)]
    if len(missing):
        cen = missing.copy()
        cen["geometry"] = cen.geometry.representative_point()
        nn = gpd.sjoin_nearest(cen, land[["geometry"]], how="left")
        add = nn.groupby("index_right")["popu10000"].sum()
        j.loc[add.index, "pop"] += add.values

    j["cell_id"] = j["iy"] * 10000 + j["ix"]
    cols = ["cell_id", "iy", "ix", "lat", "lon", "province", "node", "offshore", "lsm", "height", "pop"]
    return pd.DataFrame(j[cols]).reset_index(drop=True)


# ============================================================
# 3. GEM projects
# ============================================================

def build_projects(root: Path, gem_xlsx: Path, grid: pd.DataFrame, static_nc: Path) -> pd.DataFrame:
    g = pd.read_excel(gem_xlsx, sheet_name="Power facilities")
    g = g[(g["Country/area"] == "China") & g["Type"].isin(["wind", "solar"])
          & g["Status"].isin(["operating", "construction"])].copy()
    g = g[g["Technology"] != "Solar Thermal"]
    g = g.dropna(subset=["Latitude", "Longitude"])

    tech = np.where(g["Type"] == "solar", "solar",
                    np.where(g["Technology"].astype(str).str.startswith("Offshore"), "offwind", "onwind"))
    pref = g["Major area (prefecture, district)"].astype(str).str.strip().str.lower()
    prov = g["Subnational unit (state, province)"].astype(str).str.strip()
    split = (prov.eq("Hebei") & pref.isin(HEBEI_NORTH_PREF_EN)) | \
            (prov.eq("Inner Mongolia") & pref.isin(NM_EAST_PREF_EN))

    st = xr.open_dataset(static_nc)
    lats, lons = st.latitude.values, st.longitude.values
    iy = np.clip(np.rint((lats[0] - g["Latitude"].values) / 0.25).astype(int), 0, len(lats) - 1)
    ix = np.clip(np.rint((g["Longitude"].values - lons[0]) / 0.25).astype(int), 0, len(lons) - 1)

    # offshore wind: prefer the nearest water cell in the 3x3 neighbourhood
    lsm = st.lsm.values
    for k in np.where(tech == "offwind")[0]:
        if lsm[iy[k], ix[k]] < 0.5:
            continue
        best = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = iy[k] + dy, ix[k] + dx
                if 0 <= y < lsm.shape[0] and 0 <= x < lsm.shape[1] and \
                        (best is None or lsm[y, x] < lsm[best]):
                    best = (y, x)
        iy[k], ix[k] = best

    out = pd.DataFrame({
        "gem_id": g["GEM unit/phase ID"].values,
        "name": g["Plant / Project name"].astype(str).values,
        "phase": g["Unit / Phase name"].astype(str).values,
        "tech": tech,
        "status": g["Status"].values,
        "start_year": pd.to_numeric(g["Start year"], errors="coerce").values,
        "capacity_mw": g["Capacity (MW)"].values,
        "province": prov.values,
        "prefecture": g["Major area (prefecture, district)"].values,
        "node": [node_of(p, s) for p, s in zip(prov, split)],
        "lat": g["Latitude"].values, "lon": g["Longitude"].values,
        "loc_accuracy": g["Location accuracy"].values,
        "cell_id": iy * 10000 + ix,
    })
    out = out[out["province"].isin(PROV_CN_EN.values())]

    # make sure every project cell is in the grid table
    missing = set(out["cell_id"]) - set(grid["cell_id"])
    if missing:
        print(f"[warn] {len(missing)} project cells outside the grid mask; they keep their GEM province")
    return out.reset_index(drop=True)


# ============================================================
# 4. CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static_nc", default="data/era5/era5_china_static.nc")
    ap.add_argument("--gem_xlsx", default="data/raw/Global-Integrated-Power-September-2025-II_China.xlsx")
    ap.add_argument("--out_dir", default="data/firm_capacity")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = build_grid(root, root / args.static_nc)
    grid.to_csv(out_dir / "grid_cells.csv", index=False)
    print(f"[ok] grid_cells.csv  {len(grid)} cells  "
          f"({grid['offshore'].sum()} offshore)")

    proj = build_projects(root, root / args.gem_xlsx, grid, root / args.static_nc)
    proj.to_csv(out_dir / "projects.csv", index=False)
    print(f"[ok] projects.csv  {len(proj)} phases  "
          f"{proj.groupby('tech')['capacity_mw'].sum().div(1e3).round(1).to_dict()} GW")


if __name__ == "__main__":
    main()
