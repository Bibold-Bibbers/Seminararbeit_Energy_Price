"""Hourly load and generation per German TSO control area from SMARD.de, for the grid model.

Source
- SMARD.de chart-data API (Bundesnetzagentur | SMARD.de, CC BY 4.0), resolution hour, regions DE and the four
  control areas 50Hertz, Amprion, TenneT, TransnetBW. SMARD serves one JSON file per series, region and week;
  the raw weekly files are cached in data/raw/grid/smard/.

Output
- data/processed/grid/smard_regions_hourly_<year>.csv   long table: time (UTC), region, series, MW (hourly mean;
  SMARD gives MWh per hour)

Check: the four control areas add up to the DE value for every series.

Run:  .venv/bin/python scripts/grid/fetch_smard_regions.py [--year 2025] [--refresh]
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid" / "smard"
OUT = ROOT / "data" / "processed" / "grid"
BASE = "https://www.smard.de/app/chart_data"

REGIONS = ["DE", "50Hertz", "Amprion", "TenneT", "TransnetBW"]
# SMARD filter id -> series name
SERIES = {
    410: "load",
    4067: "wind_onshore",
    1225: "wind_offshore",
    4068: "solar",
    4066: "biomass",
    1226: "hydro",
    1228: "other_renewable",
    1223: "lignite",
    4069: "hard_coal",
    4071: "gas",
    4070: "pumped_storage",
    1227: "other_conventional",
    1224: "nuclear",
}


def get_json(url, path, refresh):
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.load(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    time.sleep(0.2)
    return data


def fetch_series(fid, region, year, refresh):
    """All hourly values of one series and region that fall in the given (UTC) year."""
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    # the index is always re-downloaded, it changes as SMARD adds weeks
    try:
        index = get_json(f"{BASE}/{fid}/{region}/index_hour.json", RAW / f"index_{fid}_{region}.json", True)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        # SMARD has no series for technologies a control area does not have (e.g. nuclear in 50Hertz)
        return pd.DataFrame(columns=["time", "MW"])
    weeks = [t for t in index["timestamps"]
             if start - pd.Timedelta(days=7) <= pd.Timestamp(t, unit="ms", tz="UTC") < end]
    rows = []
    for t in weeks:
        name = f"{fid}_{region}_hour_{t}.json"
        rows += get_json(f"{BASE}/{fid}/{region}/{name}", RAW / name, refresh)["series"]
    s = pd.DataFrame(rows, columns=["ms", "MW"]).dropna()
    s["time"] = pd.to_datetime(s["ms"], unit="ms", utc=True)
    return s.loc[(s["time"] >= start) & (s["time"] < end), ["time", "MW"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    parts = []
    for fid, series in SERIES.items():
        for region in REGIONS:
            s = fetch_series(fid, region, args.year, args.refresh)
            parts.append(s.assign(region=region, series=series))
            print(f"{series:20s} {region:11s} {len(s):5d} h")
    df = pd.concat(parts, ignore_index=True)[["time", "region", "series", "MW"]]

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"smard_regions_hourly_{args.year}.csv"
    df.to_csv(path, index=False)
    print(f"\nwritten {path.relative_to(ROOT)}")

    # check: sum of control areas = DE, as annual energy per series
    twh = df.pivot_table(index="series", columns="region", values="MW", aggfunc="sum") / 1e6
    twh["sum_4_TSOs"] = twh[REGIONS[1:]].sum(axis=1)
    twh["diff_%"] = 100 * (twh["sum_4_TSOs"] / twh["DE"] - 1)
    print(f"\nAnnual energy {args.year} [TWh]")
    print(twh[REGIONS + ["sum_4_TSOs", "diff_%"]].round(2).to_string())


if __name__ == "__main__":
    main()
