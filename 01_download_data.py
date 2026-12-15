"""
Download US county-level corn yield (USDA NASS) and climate data (NOAA ACIS + PDSI).

Usage:
    USDA_API_KEY=<key> python 01_download_data.py

Outputs:
    data/counties.csv    - static county reference (fips_code, state_name, county_name)
    data/crop_yields.csv - annual corn yields per county 2000-2022
    data/climate.csv     - annual climate per county 2000-2022
"""

import os
import sys
import json
import time
import re
import requests
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def _load_api_keys():
    """Load API keys from api_keys.local if present (never committed)."""
    local = Path("api_keys.local")
    if local.exists():
        for line in local.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


_load_api_keys()

USDA_API_KEY = os.environ.get("USDA_API_KEY", "")
YEAR_START = 2000
YEAR_END = 2022


# ---------------------------------------------------------------------------
# 1. USDA NASS Quick Stats — corn grain yield, county level
# ---------------------------------------------------------------------------

def download_usda_yields():
    """Fetch corn grain yields from USDA NASS Quick Stats API (year by year)."""
    if not USDA_API_KEY:
        print("ERROR: USDA_API_KEY env var not set. Register at https://quickstats.nass.usda.gov/api")
        sys.exit(1)

    url = "https://quickstats.nass.usda.gov/api/api_GET/"
    all_rows = []

    print("Downloading USDA NASS corn yields (one request per year)...")
    for year in range(YEAR_START, YEAR_END + 1):
        params = {
            "key": USDA_API_KEY,
            "commodity_desc": "CORN",
            "statisticcat_desc": "YIELD",
            "unit_desc": "BU / ACRE",
            "agg_level_desc": "COUNTY",
            "year": year,
            "format": "JSON",
        }
        try:
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            if "data" in data:
                all_rows.extend(data["data"])
                print(f"  {year}: {len(data['data'])} rows")
            else:
                print(f"  {year}: no data")
        except Exception as e:
            print(f"  {year}: ERROR — {e}")
        time.sleep(0.5)

    df = pd.DataFrame(all_rows)
    print(f"  Raw rows: {len(df)}")

    # Keep only grain (not silage, etc.)
    df = df[df["util_practice_desc"].str.upper().str.contains("GRAIN", na=False)]

    # Build 5-digit FIPS
    df["fips_code"] = (
        df["state_fips_code"].astype(str).str.zfill(2)
        + df["county_code"].astype(str).str.zfill(3)
    )
    # Exclude state-rollup pseudo-county codes (998, 999)
    df = df[df["county_code"].astype(str).str.zfill(3) < "998"]

    df["timestamp"] = pd.to_datetime(df["year"].astype(str) + "-01-01")
    df["yield_bu_acre"] = pd.to_numeric(df["Value"].str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=["yield_bu_acre"])

    yields_df = df[["fips_code", "timestamp", "yield_bu_acre"]].copy()
    yields_df = yields_df.sort_values(["fips_code", "timestamp"]).reset_index(drop=True)
    print(f"  Retained rows: {len(yields_df)}, counties: {yields_df['fips_code'].nunique()}")

    # Build counties reference table from yield data
    counties_df = (
        df[["fips_code", "state_name", "county_name"]]
        .drop_duplicates("fips_code")
        .reset_index(drop=True)
    )
    print(f"  Unique counties: {len(counties_df)}")

    return counties_df, yields_df


# ---------------------------------------------------------------------------
# 2. NOAA ACIS — annual precipitation + average temperature, county level
# ---------------------------------------------------------------------------

def download_acis_climate(fips_list):
    """
    Fetch annual precip + avg temperature from NOAA ACIS for each county.
    Uses MultiStnData endpoint (no API key required).
    Data array is positional (index = year offset from sdate); aggregated across stations.
    """
    url = "http://data.rcc-acis.org/MultiStnData"
    records = []
    batch_size = 50
    fips_list = list(fips_list)
    sdate_year = YEAR_START

    print(f"Downloading NOAA ACIS climate for {len(fips_list)} counties (batches of {batch_size})...")

    for i in range(0, len(fips_list), batch_size):
        batch = [str(f).zfill(5) for f in fips_list[i : i + batch_size]]
        payload = {
            "county": batch,
            "sdate": str(YEAR_START),
            "edate": str(YEAR_END),
            "elems": [
                {"name": "pcpn", "interval": "yly", "reduce": "sum", "maxmissing": 10},
                {"name": "avgt", "interval": "yly", "reduce": "mean", "maxmissing": 10},
            ],
            "meta": "county",
        }
        try:
            resp = requests.post(url, json=payload, timeout=90)
            resp.raise_for_status()
            result = resp.json()
            for stn in result.get("data", []):
                fips = stn.get("meta", {}).get("county", "")
                if not fips:
                    continue
                fips = fips.zfill(5)
                for j, row in enumerate(stn.get("data", [])):
                    year = sdate_year + j
                    if year < YEAR_START or year > YEAR_END:
                        continue
                    try:
                        pv, tv = row[0], row[1]
                        precip = float(pv) if pv not in ("M", "T", "") else np.nan
                        temp   = float(tv) if tv not in ("M", "T", "") else np.nan
                        records.append({
                            "fips_code": fips,
                            "year": year,
                            "precip_in": precip,
                            "temp_avg_f": temp,
                        })
                    except (ValueError, TypeError, IndexError):
                        continue
        except Exception as e:
            print(f"  Warning: batch {i // batch_size} failed: {e}")

        if i % 500 == 0:
            print(f"  Progress: {min(i + batch_size, len(fips_list))}/{len(fips_list)}")
        time.sleep(0.3)

    df = pd.DataFrame(records)
    if df.empty:
        return df
    # Average across stations for the same (fips, year)
    df = (
        df.groupby(["fips_code", "year"], as_index=False)
        .agg(precip_in=("precip_in", "mean"), temp_avg_f=("temp_avg_f", "mean"))
    )
    print(f"  ACIS rows: {len(df)} (across {df['fips_code'].nunique()} counties)")
    return df


# ---------------------------------------------------------------------------
# 3. NOAA NCEI climdiv — county PDSI (Palmer Drought Severity Index)
# ---------------------------------------------------------------------------

CLIMDIV_BASE = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"
PDSI_CY_PREFIX = "climdiv-pdsicy-v"


def download_pdsi():
    """
    Download county-level monthly PDSI from NOAA NCEI climdiv HTTPS.
    Returns annual growing-season (Apr-Sep) mean per county per year.
    """
    print("Downloading PDSI from NOAA NCEI climdiv (HTTPS)...")
    try:
        # Find the latest pdsicy file from directory listing
        resp = requests.get(CLIMDIV_BASE, timeout=30)
        resp.raise_for_status()
        matches = re.findall(r'climdiv-pdsicy-v[\d.]+-\d+', resp.text)
        if not matches:
            print("  Warning: no pdsicy file found in directory listing, skipping PDSI")
            return None
        pdsi_filename = sorted(set(matches))[-1]
        url = CLIMDIV_BASE + pdsi_filename
        print(f"  Using: {pdsi_filename}")

        resp2 = requests.get(url, timeout=120)
        resp2.raise_for_status()
        content = resp2.content.decode("latin-1")
    except Exception as e:
        print(f"  Warning: PDSI download failed: {e}")
        return None

    # Fixed-width format: CCCSSYYYY + 12 monthly values (7 chars each)
    # CCC = climdiv county code (5 digits), SS = element (01=PDSI), YYYY = year
    records = []
    for line in content.splitlines():
        line = line.rstrip()
        if len(line) < 11 + 12 * 7:
            continue
        try:
            code = line[0:5].strip()
            year = int(line[7:11].strip())
            if year < YEAR_START or year > YEAR_END:
                continue
            monthly = []
            for m in range(12):
                val_str = line[11 + m * 7 : 11 + (m + 1) * 7].strip()
                val = float(val_str)
                monthly.append(np.nan if val <= -99.0 else val)
            # Growing season: Apr(3)–Sep(8) (0-indexed)
            growing = monthly[3:9]
            pdsi_gs = np.nanmean(growing) if not all(np.isnan(g) for g in growing) else np.nan
            records.append({
                "climdiv_code": code,
                "year": year,
                "pdsi_growing_season": pdsi_gs,
            })
        except (ValueError, IndexError):
            continue

    pdsi_df = pd.DataFrame(records)
    print(f"  PDSI rows: {len(pdsi_df)}")
    return pdsi_df


def merge_pdsi_to_fips(pdsi_df):
    """County climdiv file uses 5-digit FIPS codes directly — no remapping needed."""
    df = pdsi_df.copy()
    df["fips_code"] = df["climdiv_code"].astype(str).str.zfill(5)
    return df[["fips_code", "year", "pdsi_growing_season"]]


# ---------------------------------------------------------------------------
# 4. Merge and save
# ---------------------------------------------------------------------------

def main():
    yields_path = DATA_DIR / "crop_yields.csv"
    counties_path = DATA_DIR / "counties.csv"

    if yields_path.exists() and counties_path.exists():
        print("Loading existing USDA data...")
        yields_df = pd.read_csv(yields_path, parse_dates=["timestamp"])
        counties_df = pd.read_csv(counties_path, dtype={"fips_code": str})
        print(f"  counties: {len(counties_df)}, yields: {len(yields_df)}")
    else:
        counties_df, yields_df = download_usda_yields()

    fips_set = set(yields_df["fips_code"].astype(str).str.zfill(5).unique())

    acis_cache = DATA_DIR / "acis_cache.csv"
    if acis_cache.exists():
        print("Loading cached ACIS data...")
        acis_df = pd.read_csv(acis_cache, dtype={"fips_code": str})
        print(f"  ACIS cached rows: {len(acis_df)}")
    else:
        acis_df = download_acis_climate(fips_set)
        if acis_df is not None and len(acis_df) > 0:
            acis_df.to_csv(acis_cache, index=False)

    pdsi_raw = download_pdsi()

    # Build climate table
    if acis_df is not None and len(acis_df) > 0:
        climate_df = acis_df.copy()
    else:
        # fallback: empty frame with correct columns
        climate_df = pd.DataFrame(columns=["fips_code", "year", "precip_in", "temp_avg_f"])

    if pdsi_raw is not None and len(pdsi_raw) > 0:
        pdsi_fips = merge_pdsi_to_fips(pdsi_raw)
        climate_df = climate_df.merge(
            pdsi_fips[["fips_code", "year", "pdsi_growing_season"]],
            on=["fips_code", "year"], how="left"
        )
    else:
        climate_df["pdsi_growing_season"] = np.nan

    # Keep only counties that have yield data and are in the FIPS set
    climate_df = climate_df[climate_df["fips_code"].isin(fips_set)].copy()

    # Add timestamp column (required for TabPFN-Rel time_col)
    climate_df["timestamp"] = pd.to_datetime(climate_df["year"].astype(str) + "-01-01")
    climate_df = climate_df.drop(columns=["year"])
    climate_df = climate_df.sort_values(["fips_code", "timestamp"]).reset_index(drop=True)

    # Save
    counties_df.to_csv(DATA_DIR / "counties.csv", index=False)
    yields_df.to_csv(DATA_DIR / "crop_yields.csv", index=False)
    climate_df.to_csv(DATA_DIR / "climate.csv", index=False)

    print("\n=== Saved ===")
    print(f"  counties.csv:    {len(counties_df):,} rows")
    print(f"  crop_yields.csv: {len(yields_df):,} rows")
    print(f"  climate.csv:     {len(climate_df):,} rows")
    print("Done.")


if __name__ == "__main__":
    main()
