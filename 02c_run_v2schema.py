"""
TabPFN-Rel — Schema V2 (adds monthly PDSI table)

Same task as 02_run_tabpfnrel.py but uses database_v2.yaml which includes
a pdsi_monthly table (12 rows per county per year) instead of only the
annual growing-season PDSI average in climate.csv.

Hypothesis: monthly temporal resolution lets DFS discover which months
drive yield variability, improving over V1 (19.45 bu/acre RMSE).

Usage:
    .venv/bin/python 02c_run_v2schema.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from tabpfn_client import init as tabpfn_init
from tabpfn_rel import (
    PredictiveContext,
    PredictiveQuery,
    PredictiveQuerySpec,
    TabPFNRel,
)


def _load_api_keys():
    local = Path("api_keys.local")
    if local.exists():
        for line in local.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


_load_api_keys()

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = Path("cache/v2")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TASK_YAML = "task_v2.yaml"
DATA_DIR = "data"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    tabpfn_init()

    print("Loading PredictiveQuerySpec (Schema V2)...")
    spec = PredictiveQuerySpec.from_yaml(TASK_YAML, data_dir=DATA_DIR)

    print("Building PredictiveContext...")
    context = PredictiveContext(spec)

    try:
        train_df = context.task.get_table("train").df
        print(f"  Training rows: {len(train_df):,}")
        print(f"  Val rows:      {len(context.task.get_table('val').df):,}")
        print(f"  Test rows:     {len(context.task.get_table('test').df):,}")
    except Exception as e:
        print(f"  Warning: could not inspect task tables: {e}")

    print("Fitting TabPFN-Rel (V2 schema)...")
    model = TabPFNRel(model="client")
    model.fit(context, n_trials=0, seed=42, cache_dir=str(CACHE_DIR))

    print("Predicting on test cohort...")
    task = spec.task

    yields_df = pd.read_csv(Path(DATA_DIR) / "crop_yields.csv", parse_dates=["timestamp"])
    test_anchor = pd.Timestamp(task.test_timestamp)
    td_days = int(str(task.timedelta).split()[0])
    td = pd.Timedelta(days=td_days)
    gt = (
        yields_df[
            (yields_df["timestamp"] > test_anchor)
            & (yields_df["timestamp"] <= test_anchor + td)
        ]
        .rename(columns={"yield_bu_acre": task.target_col})
        [["fips_code", task.target_col]]
        .copy()
    )

    entities = gt["fips_code"].tolist()

    query = PredictiveQuery(
        entities=entities,
        at_timestamp=task.test_timestamp,
    )
    preds = model.predict(query, cache_dir=str(CACHE_DIR))

    pred_col = f"{task.target_col}_pred"
    merged = preds[["fips_code", pred_col]].merge(gt, on="fips_code", how="inner")

    score = rmse(merged[task.target_col], merged[pred_col])
    print(f"\nTabPFN-Rel V2 RMSE: {score:.2f} bu/acre  (n={len(merged):,})")
    print(f"V1 was: 19.45 bu/acre — delta: {score - 19.45:+.2f}")

    result = {
        "model": "TabPFN-Rel-V2",
        "schema": "database_v2.yaml (+ pdsi_monthly)",
        "rmse": score,
        "n_test": len(merged),
        "target": task.target_col,
        "v1_rmse": 19.45,
        "delta_vs_v1": round(score - 19.45, 4),
    }
    with open(RESULTS_DIR / "v2_result.json", "w") as f:
        json.dump(result, f, indent=2)
    merged.to_csv(RESULTS_DIR / "v2_predictions.csv", index=False)

    print(f"Results saved to {RESULTS_DIR}/")
    return score


if __name__ == "__main__":
    main()
