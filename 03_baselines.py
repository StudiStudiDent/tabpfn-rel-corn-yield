"""
Baselines for crop yield prediction.

1. Constant-per-entity  — relarena's built-in (predict mean yield per county)
2. Constant-global      — relarena's built-in (predict global mean yield)
3. Flat TabPFN          — manually join tables, fit TabPFNRegressor (no relational DFS)
4. XGBoost              — hand-engineered rolling features, same flat join

Usage:
    .venv/bin/python 03_baselines.py
"""

import json
import os
import warnings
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
import xgboost as xgb
from sklearn.metrics import mean_squared_error

from tabpfn_client import init as tabpfn_init
from tabpfn_rel import PredictiveContext, PredictiveQuerySpec

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = Path("cache")

TASK_YAML = "task.yaml"
DATA_DIR = "data"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_relarena_baselines(context, spec):
    """constant-per-entity and constant-global baselines via relarena."""
    task = spec.task
    results = {}
    for name in ("constant-per-entity", "constant-global"):
        try:
            from relarena import RelarenaModel  # noqa: F401 — availability check
            baseline = context.fit(name, n_trials=0, seed=0)
            test_df = context.task.get_table("test").df
            preds = baseline.predict_test()
            pred_col = f"{task.target_col}_pred"
            if pred_col not in preds.columns:
                pred_col = preds.columns[-1]
            merged = test_df.merge(preds[[task.entity_col, pred_col]], on=task.entity_col, how="inner")
            score = rmse(merged[task.target_col], merged[pred_col])
            print(f"  {name}: RMSE = {score:.2f}")
            results[name] = score
        except Exception as e:
            print(f"  {name}: FAILED — {e}")
            results[name] = None
    return results


def build_flat_features(data_dir="data", year_start=2000, year_test_start=2019):
    """
    Manual window features for flat baselines (XGBoost and flat TabPFN).

    Features at prediction time t (year Y):
      - yield_lag1: yield in year Y (last observed)
      - yield_lag2: yield in year Y-1
      - yield_lag3: yield in year Y-2
      - yield_roll3_mean: 3-year rolling mean up to Y
      - precip_lag1: precip in year Y
      - temp_lag1: avg temp in year Y
      - pdsi_lag1: PDSI growing season in year Y

    Target: yield in year Y+1
    """
    yields = pd.read_csv(f"{data_dir}/crop_yields.csv", parse_dates=["timestamp"])
    climate = pd.read_csv(f"{data_dir}/climate.csv", parse_dates=["timestamp"])

    yields["year"] = yields["timestamp"].dt.year
    climate["year"] = climate["timestamp"].dt.year

    # Pivot yields wide so we can easily create lags
    rows = []
    for fips, grp in yields.groupby("fips_code"):
        grp = grp.sort_values("year")
        for i, row in grp.iterrows():
            yr = row["year"]
            hist = grp[grp["year"] <= yr].sort_values("year")
            if len(hist) < 3:
                continue
            # Next year's yield = target
            future = grp[grp["year"] == yr + 1]
            if future.empty:
                continue
            target_yield = future.iloc[0]["yield_bu_acre"]

            lag1 = hist.iloc[-1]["yield_bu_acre"]
            lag2 = hist.iloc[-2]["yield_bu_acre"]
            lag3 = hist.iloc[-3]["yield_bu_acre"]
            roll3 = hist.tail(3)["yield_bu_acre"].mean()

            clim = climate[(climate["fips_code"] == fips) & (climate["year"] == yr)]
            precip = clim.iloc[0]["precip_in"] if len(clim) > 0 else np.nan
            temp = clim.iloc[0]["temp_avg_f"] if len(clim) > 0 else np.nan
            pdsi = clim.iloc[0].get("pdsi_growing_season", np.nan) if len(clim) > 0 else np.nan

            rows.append({
                "fips_code": fips,
                "anchor_year": yr,
                "yield_lag1": lag1,
                "yield_lag2": lag2,
                "yield_lag3": lag3,
                "yield_roll3_mean": roll3,
                "precip_lag1": precip,
                "temp_lag1": temp,
                "pdsi_lag1": pdsi if not isinstance(pdsi, float) or not np.isnan(pdsi) else np.nan,
                "target_yield": target_yield,
            })

    df = pd.DataFrame(rows)
    # Temporal splits matching task.yaml
    train = df[df["anchor_year"] < 2017]
    val = df[(df["anchor_year"] >= 2017) & (df["anchor_year"] < 2019)]
    test = df[df["anchor_year"] == 2019]

    feat_cols = ["yield_lag1", "yield_lag2", "yield_lag3", "yield_roll3_mean",
                 "precip_lag1", "temp_lag1", "pdsi_lag1"]

    return train, val, test, feat_cols


def run_xgboost(train, val, test, feat_cols):
    target = "target_yield"
    X_train = pd.concat([train, val])[feat_cols].fillna(-999)
    y_train = pd.concat([train, val])[target]
    X_test = test[feat_cols].fillna(-999)
    y_test = test[target]

    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = rmse(y_test, preds)
    print(f"  XGBoost (manual features): RMSE = {score:.2f}")

    # Save predictions for plotting
    out = test[["fips_code", "anchor_year", target]].copy()
    out["xgb_pred"] = preds
    out.to_csv(RESULTS_DIR / "xgb_predictions.csv", index=False)
    return score


def run_flat_tabpfn(train, val, test, feat_cols):
    """Flat TabPFN: same manual features as XGBoost, no relational DFS."""
    try:
        from tabpfn_client import TabPFNRegressor
    except ImportError:
        from tabpfn import TabPFNRegressor

    target = "target_yield"
    X_train = pd.concat([train, val])[feat_cols].fillna(-999)
    y_train = pd.concat([train, val])[target]
    X_test = test[feat_cols].fillna(-999)
    y_test = test[target]

    # TabPFN has row limit: use a random subsample of train if too large
    max_rows = 3000
    if len(X_train) > max_rows:
        idx = np.random.default_rng(42).choice(len(X_train), max_rows, replace=False)
        X_train = X_train.iloc[idx]
        y_train = y_train.iloc[idx]

    model = TabPFNRegressor()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = rmse(y_test, preds)
    print(f"  Flat TabPFN (manual features): RMSE = {score:.2f}")
    return score


def persistence_baseline(test):
    """Naive persistence: predict last year's yield."""
    score = rmse(test["target_yield"], test["yield_lag1"])
    print(f"  Persistence (last year): RMSE = {score:.2f}")
    return score


def main():
    tabpfn_init()

    spec = PredictiveQuerySpec.from_yaml(TASK_YAML, data_dir=DATA_DIR)
    context = PredictiveContext(spec)

    print("Running relarena baselines...")
    relarena_results = run_relarena_baselines(context, spec)

    print("\nBuilding flat feature table...")
    train, val, test, feat_cols = build_flat_features()
    print(f"  Train: {len(train):,}  Val: {len(val):,}  Test: {len(test):,}")

    print("\nRunning persistence baseline...")
    rmse_persistence = persistence_baseline(test)

    print("\nRunning XGBoost baseline...")
    rmse_xgb = run_xgboost(train, val, test, feat_cols)

    print("\nRunning flat TabPFN baseline...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rmse_flat_tabpfn = run_flat_tabpfn(train, val, test, feat_cols)

    # Combine with TabPFN-Rel result (from previous step)
    tabpfnrel_result = None
    tabpfnrel_path = RESULTS_DIR / "tabpfnrel_result.json"
    if tabpfnrel_path.exists():
        with open(tabpfnrel_path) as f:
            tabpfnrel_result = json.load(f)

    all_results = {
        "persistence": rmse_persistence,
        "constant_per_entity": relarena_results.get("constant-per-entity"),
        "constant_global": relarena_results.get("constant-global"),
        "xgboost_manual": rmse_xgb,
        "flat_tabpfn": rmse_flat_tabpfn,
        "tabpfnrel": tabpfnrel_result["rmse"] if tabpfnrel_result else None,
    }

    with open(RESULTS_DIR / "all_baselines.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n=== Summary ===")
    for k, v in all_results.items():
        tag = "→ lower is better"
        print(f"  {k:30s}: {f'{v:.2f}' if v is not None else 'N/A':>8} bu/acre")

    print(f"\nResults saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
