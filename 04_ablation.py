"""
Ablation study: measure RMSE degradation when removing tables from the schema.

Three conditions:
  1. Full  — counties + crop_yields + climate (TabPFN-Rel with all tables)
  2. No climate — counties + crop_yields only
  3. No history — counties only (entity features only, no time-series tables)

Usage:
    .venv/bin/python 04_ablation.py

Requires 02_run_tabpfnrel.py to have completed first (for the full-schema result).
"""

import json
import os
import shutil
import tempfile
from pathlib import Path


def _load_api_keys():
    local = Path("api_keys.local")
    if local.exists():
        for line in local.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


_load_api_keys()

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error

from tabpfn_client import init as tabpfn_init
from tabpfn_rel import (
    PredictiveContext,
    PredictiveQuery,
    PredictiveQuerySpec,
    TabPFNRel,
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
TASK_YAML = "task.yaml"
DATA_YAML = "database.yaml"
DATA_DIR = "data"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_ablation(condition_name, db_yaml_override):
    """
    Runs TabPFN-Rel with a modified database.yaml written to a temp directory.
    Returns RMSE on the test cohort.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write modified database.yaml
        db_path = tmpdir / "database.yaml"
        with open(db_path, "w") as f:
            yaml.dump(db_yaml_override, f)

        # Read task.yaml and patch database reference
        with open(TASK_YAML) as f:
            task_cfg = yaml.safe_load(f)
        task_cfg["database"] = str(db_path)
        task_path = tmpdir / "task.yaml"
        with open(task_path, "w") as f:
            yaml.dump(task_cfg, f)

        # Cache dir per condition to avoid cross-contamination
        cache_dir = Path("cache") / condition_name
        cache_dir.mkdir(parents=True, exist_ok=True)

        spec = PredictiveQuerySpec.from_yaml(str(task_path), data_dir=DATA_DIR)
        context = PredictiveContext(spec)
        task = spec.task

        model = TabPFNRel(model="client")
        model.fit(context, n_trials=0, seed=42, cache_dir=str(cache_dir))

        # Ground truth: yields in the forward window after test_timestamp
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
        query = PredictiveQuery(entities=entities, at_timestamp=task.test_timestamp)
        preds = model.predict(query, cache_dir=str(cache_dir))

        pred_col = f"{task.target_col}_pred"
        merged = preds[["fips_code", pred_col]].merge(gt, on="fips_code", how="inner")
        score = rmse(merged[task.target_col], merged[pred_col])
    return score


def main():
    tabpfn_init()

    with open(DATA_YAML) as f:
        full_db = yaml.safe_load(f)

    # --- Condition 2: no climate table ---
    db_no_climate = {k: v for k, v in full_db.items() if k != "climate"}

    # --- Condition 3: no crop_yields history (entity table only) ---
    db_no_history = {k: v for k, v in full_db.items() if k == "counties"}

    # Full result from previous run
    tabpfnrel_path = RESULTS_DIR / "tabpfnrel_result.json"
    if tabpfnrel_path.exists():
        with open(tabpfnrel_path) as f:
            full_result = json.load(f)
        rmse_full = full_result["rmse"]
        print(f"Full schema (from prior run): RMSE = {rmse_full:.2f}")
    else:
        print("Running full schema...")
        rmse_full = run_ablation("full", full_db)
        print(f"Full schema: RMSE = {rmse_full:.2f}")

    print("Running no-climate condition...")
    rmse_no_climate = run_ablation("no_climate", db_no_climate)
    print(f"No climate table:   RMSE = {rmse_no_climate:.2f}")

    print("Running no-history condition...")
    try:
        rmse_no_history = run_ablation("no_history", db_no_history)
        print(f"No crop history:    RMSE = {rmse_no_history:.2f}")
    except Exception as e:
        print(f"No crop history:    FAILED (no features available — {type(e).__name__}: {e})")
        rmse_no_history = None

    ablation = {
        "full_schema": rmse_full,
        "no_climate": rmse_no_climate,
        "no_history": rmse_no_history,
        "climate_contribution_rmse": round(rmse_no_climate - rmse_full, 3),
        "history_contribution_rmse": round((rmse_no_history - rmse_no_climate) if rmse_no_history is not None else None, 3) if rmse_no_history is not None else None,
    }

    with open(RESULTS_DIR / "ablation.json", "w") as f:
        json.dump(ablation, f, indent=2)

    print("\n=== Ablation Summary ===")
    print(f"  Full schema:      {rmse_full:.2f} bu/acre")
    print(f"  Remove climate:   {rmse_no_climate:.2f} bu/acre  (+{rmse_no_climate - rmse_full:.2f})")
    if rmse_no_history is not None:
        print(f"  Remove history:   {rmse_no_history:.2f} bu/acre  (+{rmse_no_history - rmse_full:.2f})")
    else:
        print(f"  Remove history:   N/A — no features available (entity table only)")


if __name__ == "__main__":
    main()
