# Crop Failure Early Warning — US County Corn Yield Prediction

**TabPFN-Rel Challenge, Door 15 · Track: Apply it**

This submission demonstrates TabPFN-Rel on a three-table relational problem: predicting next-year corn yield per US county from historical USDA yield records and NOAA climate data, joined through a shared county FIPS key.

---

## Motivation

County-level crop yield forecasting matters for food security planning, insurance pricing, and early-warning systems. The core difficulty is relational: useful features (yield trends, drought history, temperature anomalies) live across multiple tables indexed by county and time. A flat model requires painstaking manual feature engineering; TabPFN-Rel handles the aggregation automatically through Deep Feature Synthesis.

---

## Dataset

Three CSV tables, all public domain:

| Table | Source | Rows | Key |
|---|---|---|---|
| `counties.csv` | USDA NASS | 2,317 | `fips_code` (PK) |
| `crop_yields.csv` | USDA NASS Quick Stats | 45,083 | `fips_code` → counties |
| `climate.csv` | NOAA ACIS + NCEI PDSI | ~45,000 | `fips_code` → counties |

**Schema:**

```
counties ──< crop_yields   (annual corn yield per county, 2000–2022)
counties ──< climate       (annual precip, avg temp, PDSI drought index, 2000–2022)
```

**Task:** Given all data up to anchor year Y, predict corn yield (bu/acre) for year Y+1.

- Temporal anchor: `YYYY-01-01`
- Timedelta window: 366 days (safely captures the next Jan 1 for all years including leap years)
- Train: 2000–2016 · Val: 2017–2018 · Test: 2019–2022

---

## How to Run

**Prerequisites:** Python 3.11 or 3.12, a [TabPFN API token](https://tabpfn.com).

```bash
# 1. Clone and install
git clone https://github.com/GITHUB_USER/REPO_NAME.git
cd REPO_NAME
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Add your USDA NASS API key (free at https://quickstats.nass.usda.gov/api)
echo "USDA_API_KEY=YOUR_KEY_HERE" > api_keys.local

# 3. Download data (~20 min, mostly NOAA ACIS batches)
python 01_download_data.py

# 4. Fit TabPFN-Rel and get test RMSE
python 02_run_tabpfnrel.py

# 5. Run all baselines
python 03_baselines.py

# 6. Ablation study (table contribution)
python 04_ablation.py

# 7. Generate plots
python 05_plot.py
```

Results are written to `results/`.

---

## Results

### Model comparison (test set RMSE, bu/acre — lower is better)

| Model | RMSE (bu/acre) |
|---|---|
| **TabPFN-Rel** (this work) | **TBD** |
| XGBoost (manual rolling features) | TBD |
| Flat TabPFN (manual features) | TBD |
| Persistence (last year's yield) | TBD |
| Constant per county | TBD |
| Global constant | TBD |

### Ablation: contribution of each relational table

| Schema | RMSE (bu/acre) | Δ vs full |
|---|---|---|
| Full (counties + yields + climate) | TBD | — |
| Remove climate table | TBD | +TBD |
| Remove yield history | TBD | +TBD |

*Results will be filled in after the run completes.*

---

## What TabPFN-Rel Does Automatically

The XGBoost baseline required manual construction of:
- 3-year rolling yield means per county
- Lag-1, lag-2, lag-3 yield features
- Climate join by county and year
- Imputation of missing climate values

TabPFN-Rel receives only the raw tables and their FK relationships. Deep Feature Synthesis traverses the graph, aggregates time-indexed rows within the temporal window, and feeds the result to TabPFN — no feature engineering code required.

---

## Discussion

Corn yield prediction is a genuinely relational problem: the signal is distributed across a county's multi-year yield trajectory, the concurrent climate record, and cross-county patterns. The relational schema captures this structure directly.

Limitations: NOAA ACIS station coverage is uneven; some counties have sparse climate records. The 366-day temporal window means the model sees the full calendar year of climate before predicting the next harvest — this is intentional (climate data for year Y is typically finalized by Jan 1 of Y+1) but should be verified against operational deployment constraints.

---

## Files

```
01_download_data.py    USDA NASS + NOAA ACIS + NCEI PDSI download
02_run_tabpfnrel.py    TabPFN-Rel fit + test evaluation
03_baselines.py        XGBoost, flat TabPFN, persistence, constant baselines
04_ablation.py         Table-removal ablation study
05_plot.py             Result and ablation bar charts
database.yaml          Relational schema (tables, PKs, FKs, time cols)
task.yaml              Prediction task (entity, target, splits, SQL label query)
requirements.txt       Python dependencies
```

---

## License

Data: USDA NASS and NOAA are US government open data (public domain).  
Code: MIT.
