# Crop failure early warning — US county corn yield prediction

**TabPFN-Rel Challenge, Door 15 · Track: Apply it**

Three tables, one FK join, one prediction task: given historical USDA yield records and NOAA climate data for US counties, predict next-year corn yield per county. The tables link at the county FIPS code.

---

## Motivation

Useful features for corn yield prediction — yield trends, drought history, climate anomalies — live in separate tables indexed by county and year. A flat model requires manually joining them and engineering lag features. This is exactly the kind of work Deep Feature Synthesis handles automatically, so the question was: how much of that manual effort was actually necessary?

The prediction is made at January 1 — before the Corn Belt's planting season (March–May) — so it functions as a genuine pre-season forecast.

---

## Dataset

Three CSV tables, all public domain:

| Table | Source | Rows | Key |
|---|---|---|---|
| `counties.csv` | USDA NASS | 2,317 | `fips_code` (PK) |
| `crop_yields.csv` | USDA NASS Quick Stats | 38,845 | `fips_code` → counties |
| `climate.csv` | NOAA ACIS + NCEI PDSI | 53,199 | `fips_code` → counties |

Schema:

```
counties ──< crop_yields   (annual corn yield per county, 2000–2022)
counties ──< climate       (annual precip, avg temp, PDSI drought index, 2000–2022)
```

Task: given all data up to anchor year Y, predict corn yield (bu/acre) for year Y+1.

- Temporal anchor: `YYYY-01-01`
- Timedelta window: 366 days (captures next Jan 1 for all years including leap years)
- Train: 2000–2016 · Val: 2017–2018 · Test: 2019+

---

## How to run

Prerequisites: Python 3.11 or 3.12, a [TabPFN API token](https://tabpfn.com).

```bash
git clone https://github.com/StudiStudiDent/tabpfn-rel-corn-yield.git
cd tabpfn-rel-corn-yield
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

echo "USDA_API_KEY=YOUR_KEY_HERE" > api_keys.local   # free at quickstats.nass.usda.gov/api

python 01_download_data.py    # ~20 min (NOAA ACIS batch requests)
python 02_run_tabpfnrel.py    # TabPFN-Rel fit + test RMSE
python 03_baselines.py        # XGBoost, flat TabPFN, persistence
python 04_ablation.py         # table-removal ablation
python 05_plot.py             # results/ plots
```

---

## Results

### Schema V1 — annual climate averages (all models on 2019 anchor)

| Model | RMSE (bu/acre) |
|---|---|
| Flat TabPFN (manual features) | **18.38** |
| XGBoost (manual rolling features) | 19.29 |
| **TabPFN-Rel — schema V1** | **19.45** |
| Persistence (last year's yield) | 21.97 |

TabPFN-Rel matches XGBoost (Δ = 0.16 bu/acre) without any hand-engineered features, but does not beat it. The manual baselines required explicit lag construction, rolling means, and climate joins; TabPFN-Rel got only the raw tables and their FK relationships — and reached the same ballpark.

The gap to flat TabPFN (−1.07 bu/acre) turned out to be a schema problem, not a model problem: see [Schema V2](#schema-v2--monthly-pdsi) below.

*All models evaluated on the 2019 anchor year (n ≈ 1,100–1,700 counties depending on history requirements).*

### Schema V1 — ablation: table contribution

| Schema | RMSE (bu/acre) | Δ vs full |
|---|---|---|
| Full (yields + climate) | 19.45 | — |
| Remove climate | 19.58 | +0.13 |
| Remove yield history | — | fails (no features) |

The climate table contributes less than expected (+0.13 bu/acre). Yield history is what the model actually depends on — without it, DFS has no temporal features to aggregate and the fit fails outright.

---

## Schema V2 — monthly PDSI

The V1 climate table uses annual averages, discarding the within-year signal that matters most for corn: drought in July crushes a harvest; drought in November does not. V1 also cannot correlate climate with yield in the same county-year because `climate` and `crop_yields` hang off `counties` independently — DFS aggregates each in isolation.

Schema V2 adds a `pdsi_monthly` table (monthly Palmer Drought Severity Index, 12 rows per county per year) alongside the existing tables:

```
counties ──< crop_yields          (annual, 2000–2022)
counties ──< climate              (annual, V1 — precip + temp + pdsi)
counties ──< pdsi_monthly         (monthly, V2 — 12 PDSI values per county-year)
```

DFS now has monthly temporal resolution and can discover which months drive yield. No new data sources — the same NOAA NCEI climdiv file, stored at monthly instead of growing-season-mean granularity.

| Model | RMSE (bu/acre) |
|---|---|
| Flat TabPFN (manual features) | 18.38 |
| XGBoost (manual rolling features) | 19.29 |
| **TabPFN-Rel — schema V1** | **19.45** |
| **TabPFN-Rel — schema V2 (monthly PDSI)** | **19.11** |
| Persistence | 21.97 |

---

## What TabPFN-Rel does automatically

The XGBoost baseline required explicit code for:
- 3-year rolling yield means per county
- Lag-1, lag-2, lag-3 yield features
- Climate join by county and year
- Missing value imputation

TabPFN-Rel gets the raw tables and their FK links. DFS traverses the graph, aggregates time-indexed rows within the temporal window, and feeds the result to TabPFN.

---

## Discussion

**Schema V1:** TabPFN-Rel reaches XGBoost level (19.45 vs 19.29) without writing a single feature-engineering line. That's the floor — zero effort, baseline-competitive. Flat TabPFN beats both (18.38), which at first looks like a TabPFN-Rel failure. It isn't: flat TabPFN's advantage comes from the same manually engineered features that TabPFN-Rel skipped. The interesting question is whether the right schema can close that gap automatically.

**Why V1 climate barely helps (+0.13 bu/acre when removed):** `climate` and `crop_yields` are independent branches in the star schema. DFS aggregates each separately and cannot learn "yield deviation relative to that year's drought index." Only raw per-county climate aggregations enter the feature set. Annual averages also lose the within-year signal — a wet spring followed by July drought looks identical to a drought spring followed by a wet July.

**Schema V2 hypothesis:** Monthly PDSI gives DFS 12× more temporal observations per county-year. DFS can now weight July drought differently from November drought, and learn multi-year drought trajectories at monthly resolution. If this closes the gap to flat TabPFN, it confirms that schema granularity — not model choice — was the limiting factor.

**V2 result:** RMSE drops from 19.45 to 19.11 (−0.34 bu/acre). The gap to flat TabPFN narrows from 1.07 to 0.73. Monthly temporal resolution helps — DFS finds growing-season patterns that annual averages hide. The gap to flat TabPFN likely reflects the remaining structural constraint (no direct cross-table FK between climate and yield rows); closing it would require a different schema design.

---

## Files

```
00_extract_pdsi_monthly.py  Extract monthly PDSI from NOAA NCEI climdiv → data/pdsi_monthly.csv
01_download_data.py    USDA NASS + NOAA ACIS + NCEI PDSI download
02_run_tabpfnrel.py    TabPFN-Rel fit + test evaluation (schema V1)
02c_run_v2schema.py    TabPFN-Rel fit + test evaluation (schema V2, monthly PDSI)
03_baselines.py        XGBoost, flat TabPFN, persistence baselines
04_ablation.py         Table-removal ablation
05_plot.py             Result and ablation bar charts
database.yaml          Relational schema V1 (3 tables)
database_v2.yaml       Relational schema V2 (4 tables, monthly PDSI)
task.yaml              Prediction task V1
task_v2.yaml           Prediction task V2
requirements.txt       Python dependencies
```

---

## License

Data: USDA NASS and NOAA are US government open data (public domain).  
Code: MIT.
