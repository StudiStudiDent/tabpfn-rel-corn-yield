"""
Extract monthly PDSI from NOAA NCEI climdiv pdsicy file → data/pdsi_monthly.csv

Schema V2: monthly temporal resolution instead of annual growing-season mean.
Columns: fips_code (str 5-digit), timestamp (YYYY-MM-01), pdsi (float)
"""

import re
import requests
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
YEAR_START = 2000
YEAR_END = 2022
CLIMDIV_BASE = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"


def download_pdsi_raw():
    resp = requests.get(CLIMDIV_BASE, timeout=30)
    resp.raise_for_status()
    matches = re.findall(r'climdiv-pdsicy-v[\d.]+-\d+', resp.text)
    if not matches:
        raise RuntimeError("No pdsicy file found in NCEI climdiv directory")
    filename = sorted(set(matches))[-1]
    print(f"Downloading {filename} ...")
    resp2 = requests.get(CLIMDIV_BASE + filename, timeout=120)
    resp2.raise_for_status()
    return resp2.content.decode("latin-1")


def parse_pdsi_monthly(content, valid_fips):
    records = []
    for line in content.splitlines():
        line = line.rstrip()
        if len(line) < 11 + 12 * 7:
            continue
        try:
            code = line[0:5].strip().zfill(5)
            if code not in valid_fips:
                continue
            year = int(line[7:11].strip())
            if year < YEAR_START or year > YEAR_END:
                continue
            for m in range(12):
                val_str = line[11 + m * 7: 11 + (m + 1) * 7].strip()
                val = float(val_str)
                if val <= -99.0:
                    continue
                timestamp = f"{year}-{m + 1:02d}-01"
                records.append({"fips_code": code, "timestamp": timestamp, "pdsi": val})
        except (ValueError, IndexError):
            continue
    return records


def main():
    counties = pd.read_csv(DATA_DIR / "counties.csv", dtype={"fips_code": str})
    valid_fips = set(counties["fips_code"].str.zfill(5).unique())
    print(f"Valid FIPS codes: {len(valid_fips)}")

    content = download_pdsi_raw()
    records = parse_pdsi_monthly(content, valid_fips)

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["fips_code", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    out = DATA_DIR / "pdsi_monthly.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    print(df.head())


if __name__ == "__main__":
    main()
