"""Hourly day-ahead prices 2025 of Germany's neighbours (ENTSO-E A44) for the neighbour price curves of the main model.

Decided by Lukas 2026-11-03: each neighbour is one node that sells imports and buys exports at its real day-ahead
price. Since 1 Oct 2025 the day-ahead market clears in 15-minute steps; those are averaged to hours. Curve type A03
(a position is left out when the price repeats) is filled forward. DE-LU is fetched too, for checks.

Output: data/processed/grid/neighbour_prices_2025.csv  (UTC hours × zones, €/MWh; neighbour price curves,
network.py, since 2026-11-08); raw XML cached in data/raw/grid/entsoe_prices/. Written for the digital twin (step 4)
and moved here from pypsa_twin/ when the twin was archived (2026-11-20; archive/pypsa_twin/, deleted 2026-12-01, in git at 75f9781b). Uses the token and API
helper of check_units_entsoe.py.

Run:  .venv/bin/python scripts/grid/fetch_neighbour_prices.py [--refresh]   (~1 min)
"""
import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_units_entsoe import API, local, token  # noqa: E402

OUT = ROOT / "data" / "processed" / "grid"
RAW = ROOT / "data" / "raw" / "grid" / "entsoe_prices"
ZONES = {"FR": "10YFR-RTE------C", "NL": "10YNL----------L", "BE": "10YBE----------2", "DK1": "10YDK-1--------W",
         "DK2": "10YDK-2--------M", "PL": "10YPL-AREA-----S", "CZ": "10YCZ-CEPS-----N", "AT": "10YAT-APG------L",
         "CH": "10YCH-SWISSGRIDZ", "NO2": "10YNO-2--------T", "SE4": "10Y1001A1001A47J", "DE_LU": "10Y1001A1001A82H"}
STEP = {"PT15M": pd.Timedelta(minutes=15), "PT30M": pd.Timedelta(minutes=30), "PT60M": pd.Timedelta(hours=1)}


def fetch(zone: str, month: int, refresh: bool) -> Path:
    path = RAW / f"{zone}_2025-{month:02d}.xml"
    if path.exists() and not refresh:
        return path
    start = pd.Timestamp(2025, month, 1)
    end = start + pd.offsets.MonthBegin(1)
    params = {"securityToken": token(), "documentType": "A44", "in_Domain": ZONES[zone], "out_Domain": ZONES[zone],
              "periodStart": start.strftime("%Y%m%d%H%M"), "periodEnd": end.strftime("%Y%m%d%H%M"),
              "contract_MarketAgreement.type": "A01"}
    for attempt in range(3):
        r = requests.get(API, params=params, timeout=120)
        if r.status_code == 200:
            path.write_bytes(r.content)
            return path
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{zone} {month}: HTTP {r.status_code} {r.text[:200]}")


def parse(path: Path) -> pd.Series:
    """Hourly price: each resolution in the file averaged to hours; where several cover an hour, the finest wins.
    (Months around the 15-minute switch, and some NO2 months, mix PT60M and PT15M series.)
    Only classification sequence 1 = the SDAC day-ahead auction. DE-LU and AT carry a second auction as sequence 2
    in every month (15-minute steps, probably EXAA); before the fix of 2026-11-06 the finest-wins rule picked it, so
    DE-LU was off from SMARD by 7.6 €/MWh per hour on average (sequence 1 alone: identical in all 8,760 hours)."""
    rows = {}
    for ts in ET.parse(path).getroot():
        if local(ts.tag) != "TimeSeries":
            continue
        seq = next((e.text for e in ts.iter()
                    if local(e.tag) == "classificationSequence_AttributeInstanceComponent.position"), "1")
        if seq.strip() != "1":
            continue
        for period in (e for e in ts if local(e.tag) == "Period"):
            el = {local(e.tag): e for e in period}
            res = el["resolution"].text
            ti = {local(e.tag): e.text for e in el["timeInterval"]}
            t0, t1 = pd.Timestamp(ti["start"]).tz_localize(None), pd.Timestamp(ti["end"]).tz_localize(None)
            n = int((t1 - t0) / STEP[res])
            pts = {int(next(c for c in p if local(c.tag) == "position").text):
                   float(next(c for c in p if local(c.tag) == "price.amount").text)
                   for p in period if local(p.tag) == "Point"}
            s = pd.Series(pts).reindex(range(1, n + 1)).ffill()  # A03: repeated prices are left out
            s.index = t0 + (s.index - 1) * STEP[res]
            rows.setdefault(res, []).append(s)
    out = None
    for res in sorted(rows, key=lambda r: STEP[r]):
        h = pd.concat(rows[res]).groupby(level=0).first().resample("h").mean()
        out = h if out is None else out.combine_first(h)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    hours = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", name="time_utc")
    out = {}
    for zone in ZONES:
        s = pd.concat([parse(fetch(zone, m, args.refresh)) for m in range(1, 13)]).sort_index()
        s = s[~s.index.duplicated()]
        out[zone] = s.reindex(hours)
    df = pd.DataFrame(out)
    gaps = df.isna().sum()
    df = df.interpolate(limit=6).ffill().bfill()
    df.round(2).to_csv(OUT / "neighbour_prices_2025.csv")
    print(pd.DataFrame({"mean": df.mean(), "min": df.min(), "max": df.max(), "missing_h": gaps}).round(1).to_string())


if __name__ == "__main__":
    main()
