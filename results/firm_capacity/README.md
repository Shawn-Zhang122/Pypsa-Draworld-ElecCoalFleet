# 风光置信出力评估 (ERA5, 1992–2021) — project / province / national

Run date 2026-12-11. Code: `model/firm_capacity/`. Fleet: end-2025 statistics.

## Definition and setup

- **置信出力** follows 《可再生能源发展"十五五"规划》 footnote 2, verified against the NDRC PDF: "省级电网或场站范围风电、光伏发电（含源侧配建储能）在保供控制时段、95%置信水平下的保证发电功率与风电、光伏发电装机的比值。"
  - National average = **capacity-weighted average of provincial credits**, i.e. the row `China (sum of provinces)`.
- **保供控制时段** is not defined in the plan. This study uses Jul–Aug, 17:00–21:00 BJT as hourly intervals 17-18, 18-19, 19-20 and 20-21.
- **Sample:** every control interval of the 1992–2021 summers, 30 × 62 × 4 = 7,440 per site.
- **Guaranteed power** = 5th percentile of output over the pooled sample. Credit = that value ÷ installed wind and PV capacity.
- **Weather:** ERA5 0.25° hourly from Google ARCO-ERA5 (u100, v100, t2m, ssrd, fdir).
- **Wind conversion:**
  - Density-corrected 100 m wind speed through a smoothed farm power curve. Onshore 300 W/m², offshore 360 W/m².
- **PV conversion:**
  - Hay–Davies transposition with sub-hourly sun geometry, so the sunset hours are handled properly.
  - Three layouts: fixed tilt, single-axis tracker (15% of utility PV), and 15° rooftop (distributed PV).
- **Calibration:** to national 2025 statistics (wind 1979 h at 94.3% utilisation; PV 1088 h at 94.8%), using full-year 2020 ERA5. The results are a wind-speed factor α = 1.16 and a PV output factor κ = 0.79. Provincial utilisation hours are not published, so no provincial calibration was possible.
- **Fleet:**
  - PV: NEA 2025 provincial table, exact, centralised and distributed separately.
  - Wind: official for 14 provinces; the rest are filled from the national 640 GW (flags in `data/firm_capacity/inputs/prov_capacity_2025.csv`).
  - Locations: GEM project sites; distributed PV placed by county population.
- **Source-side storage:**
  - National 50.2 GW / 134.45 GWh (NEA 2026 report), allocated to provinces by policy ratio × 2021–25 additions.
  - Dispatch: each evening, water-filling over the 4 control hours, starting full, with 90% usable energy.

## Headline results (`fleet_credit.csv`, `project_credit.csv`)

| Level | Wind | PV | Wind+PV | Wind+PV+storage | Plan 2030 |
|---|---|---|---|---|---|
| National, plan definition (provincial weighted avg) | 3.8 % | 0.3 % | 2.7 % | **5.2 %** (≈95 GW firm) | 11 % / 6 % / 8 % |
| National copper plate (no transmission limit) | 10.9 % (90 % CI 10.5–11.3) | 0.3 % | 5.5 % | 8.1 % (148 GW) | — |
| Best provinces with storage | Xinjiang 13.9 %, Tibet 12.8 %, Inner Mongolia 11.4 %, Gansu 8.9 % | | | | |
| Operating projects, no storage (capacity-weighted) | onshore 0.2 %, offshore 0.8 % | fixed 0.4 %, tracker 0.8 % | | | ≥10 % new centralised |
| Operating projects + provincial policy storage | onshore 7.7 % (24 % of capacity ≥10 %) | 9.2 % (36 % ≥10 %) | | | |

What the results show:

- **No single operating project reaches 10 % without storage.** For a single site, P5 in the evening window is almost always ≈0.
- **To reach 10 %, a project needs storage of about 20 % of its capacity at 2 h, or about 10 % at 4 h** (median, `fig_required_storage.png`).
- **PV contributes almost nothing.** The exception is the far west (Xinjiang, Tibet, Qinghai), where 20–21 h BJT is still daylight because solar time runs about 2 h behind Beijing time.
- **The plan's national figures (wind 11 %, 8 % overall) match what one fully pooled national fleet would deliver**, about 10.9 % and 8.1 %. On the plan's own definition (weighted average of provincial credits), the end-2025 fleet reaches 3.8 % and 5.2 %.

## Seasonal failure count X (`failure_count/`)

**Setup**
- I_t = 1 when output in control hour t is below 10 % of capacity. X = Σ I_t over one summer, N = **248** (Jul–Aug × 4 hourly intervals).
- Each fixed asset is run through all 30 ERA5 summers, giving 30 draws of X. No distributional assumption.
- **Design case:** storage sized so the pooled P5 is exactly 10 %, which gives p̂ = 5 %. This is compared with Binomial(248, 0.05).

| Design case, 2 h storage | X mean | sd, empirical | sd, binomial | var ratio | P10–P90, empirical | P10–P90, binomial | worst summer |
|---|---|---|---|---|---|---|---|
| Onshore wind sites (median over sites) | 12.4 | 7.6 | 3.4 | 4.9 | 4–20 | 8–17 | 32 h (13 %) |
| Offshore wind sites | 12.4 | 7.4 | 3.4 | 4.7 | 4–20 | 8–17 | 28 h |
| PV sites | 12.4 | 7.9 | 3.4 | 5.3 | 4–21 | 8–17 | 32 h |
| Inner Mongolia fleet | 12.3 | 12.6 | 3.4 | 13.6 | 0–48 (min–max) | | 48 h |
| National copper-plate fleet | 12.4 | 10.9 | 3.4 | 10.1 | 0–46 (min–max) | | 46 h (1993) |

- **The empirical spread is about 2–3.5× the binomial standard deviation, so its variance is about 5–14× larger.**
- Many summers have almost no failures. The bad summers have 2–4× the expected count, and the binomial says that should essentially never happen. Example: X ≥ 30 has binomial probability < 10⁻⁵, yet it occurs in a few % of site-summers.
- **Failure rates differ by hour, which breaks the "identically distributed" assumption.**
  - As-built PV fails 47 % of the time at 17-18 and ≈100 % at 20-21.
  - The national wind fleet fails 5.5 % at 17-18 and 0.8 % at 20-21.
  - See `failure_rate_by_hour.csv`.
- **Failures cluster, which breaks independence.**
  - A failure evening is followed by another failure evening 2–9× more often than independence implies. For the national PV/RE fleet it is 6–12×.
  - Within an evening, storage levels the 4 hours, so failures come as whole evenings. That is why empirical X falls on multiples of 4.
  - See `failure_clustering.csv`.
- **The binomial is therefore far too optimistic about bad summers.** If a capacity mechanism assesses credit summer by summer, a project designed for exactly 10 % will miss the 95 % criterion in about a third of summers, sometimes by a wide margin.

## Caveats

- **Complex terrain biases wind low.** ERA5 at 0.25° cannot resolve ridge-top wind in Sichuan, Chongqing, Yunnan, Guizhou, Hunan or Shanxi, and a single national factor cannot correct this. Wind credits there are too low. Provincial utilisation hours would fix it.
- **Storage is assumed full at 17:00.** For pure-wind sites, charging from the site itself is not checked.
- **Provincial storage is allocated, not observed.** Only the national total is published, plus total storage for Inner Mongolia, Xinjiang and Shandong.
- **Policy ratios are pre-136号文.** Since Feb 2025, storage is no longer a grid-connection precondition.
- **Weather years end in 2021 and the fleet is 2025.** Trends in climate or turbine technology are not modelled.

## Files

- `project_credit.csv`: per GEM phase. Credit, mean control-period CF, credit by individual summer, credit with policy storage, and the storage ratio needed for 10 % at 2 h and 4 h.
- `fleet_credit.csv`: node, province and national credits, firm GW, 90 % bootstrap CI over summers, and credit by hour.
- `national_control_hours_GW.csv`: national fleet output for every control hour.
- `failure_count/`: X by year and summaries for projects and fleets, the pooled distribution against the binomial, failure rate by hour, and clustering.
- `fig_*.png`: provincial credits, project map, required storage, X distribution, and national X by year.

## Data update (`/data`, end-2025)

- **New:** `data/raw/Calibration_Capacity_nonfossilfuel_mannualcollection-2025end.xlsx`. Same layout as the old file, plus a `sources` sheet. It updates wind, offshore, PV, nuclear, storage, part of hydro, and 6 max loads.
- **Regenerated:** `data/generators/nonfossil_generators_units.csv`, `data/capacities/nonfossil_capacity_by_node_tech_2025end.csv`, and the non-fossil rows of `data/inputs_2025/Generator/generators_units.csv`.
- **Backups:** originals are in `data/_backup_pre_2025end_20261211/`.
- **Research sources:** `data/firm_capacity/inputs/raw/` (`prov_capacity_2025_sources.md`, `policy_notes.md`).
