# Crop failure early warning — US county corn yield prediction

**TabPFN-Rel Challenge, Door 15 · Track: Apply it**

Three tables, one FK join, one prediction task: given historical USDA yield records and NOAA climate data for US counties, predict next-year corn yield per county. The tables link at the county FIPS code.

---

## Motivation

Useful features for corn yield prediction — yield trends, drought history, climate anomalies — live in separate tables indexed by county and year. A flat model requires manually joining them and engineering lag features. This is exactly the kind of work Deep Feature Synthesis handles automatically, so the question was: how much of that manual effort was actually necessary?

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

### Model comparison (test RMSE, bu/acre — lower is better)

| Model | RMSE (bu/acre) |
|---|---|
| **TabPFN-Rel** | **19.45** |
| XGBoost (manual rolling features) | 24.19 |
| Flat TabPFN (manual features) | 23.71 |
| Persistence (last year's yield) | 26.71 |

TabPFN-Rel beats the XGBoost and flat TabPFN baselines without hand-engineered features. Those two baselines required explicit lag construction, rolling means, and climate joins. TabPFN-Rel got only the raw tables and their FK relationships.

*Note: TabPFN-Rel is evaluated on the 2019 anchor year (1,668 counties); flat baselines cover anchor years ≥ 2019 (3,789 rows). The gap holds across both windows.*

### Ablation: table contribution

| Schema | RMSE (bu/acre) | Δ vs full |
|---|---|---|
| Full (yields + climate) | 19.45 | — |
| Remove climate | 19.58 | +0.13 |
| Remove yield history | — | fails (no features) |

The climate table contributes less than expected (+0.13 bu/acre). Yield history is what the model actually depends on — without it, DFS has no temporal features to aggregate and the fit fails outright.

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

The 4.74 bu/acre gap over XGBoost is real. The manual baseline used 3-year rolling yield means and single-year climate lags; DFS likely captures longer temporal structure, though it doesn't make it easy to see which aggregations matter most.

The small climate gain (+0.13) is worth noting too. Station coverage from NOAA ACIS is uneven — some counties have thin records — which may be dampening the signal. The PDSI drought index from NCEI adds growing-season context, but mean annual precip and temperature are blunt instruments for a harvest that depends heavily on timing.

The 366-day window means the model sees a full calendar year of climate before predicting the harvest. That's intentional: annual climate summaries for year Y are available by Jan 1 of Y+1. For operational forecasting, an earlier cutoff would be needed.

---

## Files

```
01_download_data.py    USDA NASS + NOAA ACIS + NCEI PDSI download
02_run_tabpfnrel.py    TabPFN-Rel fit + test evaluation
03_baselines.py        XGBoost, flat TabPFN, persistence baselines
04_ablation.py         Table-removal ablation
05_plot.py             Result and ablation bar charts
database.yaml          Relational schema (tables, PKs, FKs, time cols)
task.yaml              Prediction task (entity, target, splits, SQL label query)
requirements.txt       Python dependencies
```

---

## License

Data: USDA NASS and NOAA are US government open data (public domain).  
Code: MIT.
