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
import shutil
import tempfile
from pathlib import Path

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

        model = TabPFNRel(model="client")
        model.fit(context, n_trials=0, seed=42, cache_dir=str(cache_dir))

        test_df = context.task.get_table("test").df
        entities = test_df[spec.entity_col].tolist()
        query = PredictiveQuery(entities=entities, at_timestamp=spec.test_timestamp)
        preds = model.predict(query, cache_dir=str(cache_dir))

        pred_col = f"{spec.target_col}_pred"
        merged = test_df[[spec.entity_col, spec.target_col]].merge(
            preds[[spec.entity_col, pred_col]], on=spec.entity_col, how="inner"
        )
        score = rmse(merged[spec.target_col], merged[pred_col])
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
    rmse_no_history = run_ablation("no_history", db_no_history)
    print(f"No crop history:    RMSE = {rmse_no_history:.2f}")

    ablation = {
        "full_schema": rmse_full,
        "no_climate": rmse_no_climate,
        "no_history": rmse_no_history,
        "climate_contribution_rmse": rmse_no_climate - rmse_full,
        "history_contribution_rmse": rmse_no_history - rmse_no_climate,
    }

    with open(RESULTS_DIR / "ablation.json", "w") as f:
        json.dump(ablation, f, indent=2)

    print("\n=== Ablation Summary ===")
    print(f"  Full schema:      {rmse_full:.2f} bu/acre")
    print(f"  Remove climate:   {rmse_no_climate:.2f} bu/acre  (+{rmse_no_climate - rmse_full:.2f})")
    print(f"  Remove history:   {rmse_no_history:.2f} bu/acre  (+{rmse_no_history - rmse_full:.2f})")


if __name__ == "__main__":
    main()
