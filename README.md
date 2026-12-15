# Crop failure early warning — US county corn yield prediction

**TabPFN-Rel Challenge, Door 15 · Track: Apply it**

---

## Abstract

County-level corn yield prediction from multi-table agricultural and climate data is formulated as a relational prediction task to evaluate how much manual feature engineering TabPFN-Rel can replace. Four public-domain tables — county metadata, annual yield records (USDA NASS), annual climate summaries (NOAA ACIS), and monthly drought indices (NOAA NCEI climdiv) — are linked by county FIPS code and fed directly to TabPFN-Rel without hand-constructed lag or rolling-window features. Schema V1 (annual climate averages) achieves RMSE 19.45 bu/acre, matching XGBoost (19.29) within 0.16 bu/acre; schema V2 (monthly PDSI replacing annual averages) reduces RMSE to 19.11 bu/acre, narrowing the gap to a manually engineered flat-TabPFN baseline from 1.07 to 0.73 bu/acre.

---

## Motivation

Useful features for corn yield prediction — yield trends, drought history, climate anomalies — reside in separate tables indexed by county and year. A flat model requires explicit joins, lag construction, and rolling-window aggregation. This setup matches the target use case of Deep Feature Synthesis (DFS): automatically deriving temporal features from relational time-indexed tables.

The prediction is anchored at January 1 of the target year — before the Corn Belt's planting season (March–May) — so it functions as a genuine pre-season forecast with operational relevance.

---

## Dataset

Four CSV tables, all public domain:

| Table | Source | Rows | Key |
|---|---|---|---|
| `counties.csv` | USDA NASS | 2,317 | `fips_code` (PK) |
| `crop_yields.csv` | USDA NASS Quick Stats | 38,845 | `fips_code` → counties |
| `climate.csv` | NOAA ACIS + NCEI PDSI | 53,199 | `fips_code` → counties |
| `pdsi_monthly.csv` | NOAA NCEI climdiv | 321,816 | `fips_code` → counties |

---

## Task definition

Given all data strictly prior to anchor timestamp *t*, predict corn yield (bu/acre) for the county in the interval *(t, t + 366 d]*.

- **Anchor timestamp** *t*: `YYYY-01-01` (January 1 of target year)
- **Features**: all rows with `timestamp ≤ t` (temporal leakage prevention enforced by TabPFN-Rel)
- **Target**: annual yield in *(t, t + 366 d]* (the following harvest, reported the same calendar year)
- **Target column**: `yield_next_year` (SQL alias over `yield_bu_acre` in `crop_yields.csv`)
- **Split**: train 2000–2016 · val 2017–2018 · test anchor = 2019

---

## Schema design

### V1 — star schema with annual climate averages

```
counties ──< crop_yields   (annual corn yield per county, 2000–2022)
counties ──< climate       (annual precip, avg temp, PDSI drought index, 2000–2022)
```

Both event tables hang off the `counties` dimension independently. DFS aggregates each branch in isolation: temporal aggregations over `crop_yields` rows and over `climate` rows are computed separately, and no direct cross-table feature (e.g., "yield deviation relative to that year's drought index") can be formed. Annual climate averages further discard the within-year signal relevant to crop growth.

### V2 — extended star schema with monthly PDSI

```
counties ──< crop_yields          (annual, 2000–2022)
counties ──< climate              (annual, V1 — precip + temp + pdsi)
counties ──< pdsi_monthly         (monthly, 12 PDSI rows per county-year, 2000–2022)
```

V2 replaces annual PDSI summaries with 12 monthly PDSI observations per county per year (321,816 rows total, source: NOAA NCEI climdiv). This provides DFS with 12× more temporal resolution per county-year. DFS can now identify month-specific drought effects (e.g., July drought vs. November drought) and construct multi-year drought trajectories at monthly granularity. No new data source is required; the same NCEI climdiv file is stored at monthly rather than growing-season-mean granularity.

---

## Results

### Schema V1 — annual climate averages (test: 2019 anchor)

| Model | RMSE (bu/acre) |
|---|---|
| Flat TabPFN (manual features) | **18.38** |
| XGBoost (manual rolling features) | 19.29 |
| **TabPFN-Rel — schema V1** | **19.45** |
| Persistence (last year's yield) | 21.97 |

TabPFN-Rel V1 matches XGBoost (Δ = 0.16 bu/acre) without any hand-engineered features. The flat-TabPFN baseline (18.38) has access to the same manually constructed lag and rolling-window features as XGBoost and therefore does not represent a fair no-engineering comparison. The gap between V1 TabPFN-Rel and flat TabPFN is attributable to schema design, not model capacity — see schema V2 and Discussion.

*All models evaluated on 2019 anchor year. n varies by model: TabPFN-Rel tests all counties with a 2019 yield record (≈ 1,668); flat baselines require ≥ 3 years of yield history (≈ 1,172). Comparison is directionally valid but not on identical county sets.*

### Schema V1 — table-removal ablation

| Schema | RMSE (bu/acre) | Δ vs full |
|---|---|---|
| Full (yields + climate) | 19.45 | — |
| Yields only (remove climate) | 19.58 | +0.13 |
| Climate only (remove yield history) | — | fails (no DFS features) |

The climate table contributes marginally (+0.13 bu/acre when removed). Yield history is the dominant signal — without it, DFS has no temporal rows to aggregate and fails outright.

### Schema V2 — monthly PDSI (test: 2019 anchor)

| Model | RMSE (bu/acre) | Δ vs V1 |
|---|---|---|
| Flat TabPFN (manual features) | 18.38 | (reference) |
| XGBoost (manual rolling features) | 19.29 | (reference) |
| TabPFN-Rel — schema V1 | 19.45 | — |
| **TabPFN-Rel — schema V2 (monthly PDSI)** | **19.11** | **−0.34** |
| Persistence | 21.97 | +2.52 |

Schema V2 beats XGBoost (19.11 < 19.29) and reduces the gap to flat TabPFN from 1.07 to 0.73 bu/acre. The improvement is achieved by schema redesign alone — no additional data sources and no model changes.

---

## What TabPFN-Rel does automatically

The XGBoost baseline required explicit implementation of:
- 3-year rolling yield means per county
- Lag-1, lag-2, lag-3 yield features
- Climate join by county and year
- Missing value imputation

TabPFN-Rel receives only the raw tables and their FK relationships. DFS traverses the relational graph, aggregates time-indexed rows within the temporal window defined by the prediction task, and feeds the resulting feature matrix to TabPFN. All temporal aggregation logic is derived automatically.

---

## Discussion

**Schema V1 baseline:** Without manual feature engineering, TabPFN-Rel reaches XGBoost-level accuracy (19.45 vs. 19.29 bu/acre). The gap to flat TabPFN (18.38) is not evidence of model inferiority: flat TabPFN's advantage derives from manually constructed features that TabPFN-Rel was not given.

**Why V1 climate barely helps (Δ = +0.13 bu/acre when removed):** In the V1 star schema, `climate` and `crop_yields` are independent branches from `counties`. DFS aggregates each in isolation and cannot construct cross-table features such as yield deviation relative to that year's drought index. Annual averages further discard within-year variation — a wet spring followed by a dry July is indistinguishable from the reverse.

**V2 improvement and remaining gap:** Monthly PDSI raises DFS temporal resolution from 1 to 12 observations per county-year. RMSE drops to 19.11 (Δ = −0.34 from V1), and schema V2 outperforms XGBoost. The remaining gap to flat TabPFN (0.73 bu/acre) is consistent with the residual structural constraint: `climate`/`pdsi_monthly` and `crop_yields` remain independent branches with no direct FK, so cross-table relational features cannot be formed in this schema. A schema that chains climate to yield rows directly would be required to close this gap fully.

---

## How to run

Prerequisites: Python 3.11 or 3.12, a [TabPFN API token](https://tabpfn.com).

```bash
git clone https://github.com/StudiStudiDent/tabpfn-rel-corn-yield.git
cd tabpfn-rel-corn-yield
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

echo "USDA_API_KEY=YOUR_KEY_HERE" > api_keys.local   # free at quickstats.nass.usda.gov/api
echo "TABPFN_TOKEN=YOUR_TOKEN_HERE" >> api_keys.local

python 01_download_data.py         # ~20 min (NOAA ACIS batch requests); produces counties.csv used by next step
python 00_extract_pdsi_monthly.py  # extract monthly PDSI → data/pdsi_monthly.csv (requires 01 to have run first)
python 02_run_tabpfnrel.py         # TabPFN-Rel V1 fit + test RMSE
python 02c_run_v2schema.py         # TabPFN-Rel V2 fit + test RMSE (monthly PDSI)
python 03_baselines.py             # XGBoost, flat TabPFN, persistence
python 04_ablation.py              # table-removal ablation
python 05_plot.py                  # results/ plots
```

---

## Files

```
00_extract_pdsi_monthly.py  Extract monthly PDSI from NOAA NCEI climdiv → data/pdsi_monthly.csv
01_download_data.py         USDA NASS + NOAA ACIS + NCEI PDSI download
02_run_tabpfnrel.py         TabPFN-Rel fit + test evaluation (schema V1)
02c_run_v2schema.py         TabPFN-Rel fit + test evaluation (schema V2, monthly PDSI)
03_baselines.py             XGBoost, flat TabPFN, persistence baselines
04_ablation.py              Table-removal ablation
05_plot.py                  Result and ablation bar charts
database.yaml               Relational schema V1 (3 tables)
database_v2.yaml            Relational schema V2 (4 tables, monthly PDSI)
task.yaml                   Prediction task V1
task_v2.yaml                Prediction task V2
requirements.txt            Python dependencies
```

---

## License

*Data: USDA NASS Quick Stats, NOAA ACIS, NOAA NCEI climdiv. All public domain. Code: MIT.*
