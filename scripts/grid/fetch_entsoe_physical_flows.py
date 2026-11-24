"""Measured exchange per Danish price zone 2025 (DK1 and DK2 as two countries, decided by Lukas 2026-11-23).

The border flow input (border_flows_country_hourly_2025.csv, Energy-Charts) has one Danish total. Its split over DK1
(AC ties in Jutland) and DK2 (the Kontek DC cable to Zealand) was the tie rating, so the DK2 cable carried 7.7 % of the
Danish flow in every hour. Here the split comes from ENTSO-E's cross-border physical flows (A11) DE-LU <-> DK1 and
DE-LU <-> DK2 (both directions, net = import to Germany). The two sources do not match exactly, so (Lukas 2026-11-23):
DK2 = the ENTSO-E Kontek flow, DK1 = the Danish total - DK2. The Danish total, and with it every German total, stays
as before.

Output: data/processed/grid/border_flows_zone_hourly_2025.csv  (UTC hours; DK1, DK2 = measured net import to Germany
[MW] used by the model; entsoe_DK1, entsoe_DK2 = ENTSO-E as published, for checks); raw XML cached in
data/raw/grid/entsoe_flows/. Uses the token and API helper of check_units_entsoe.py.
Run:  .venv/bin/python scripts/grid/fetch_entsoe_physical_flows.py [--refresh]   (~1 min)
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

GRID = ROOT / "data" / "processed" / "grid"
RAW = ROOT / "data" / "raw" / "grid" / "entsoe_flows"
OUT = GRID / "border_flows_zone_hourly_2025.csv"
DE = "10Y1001A1001A82H"  # DE-LU bidding zone
ZONES = {"DK1": "10YDK-1--------W", "DK2": "10YDK-2--------M"}
STEP = {"PT15M": pd.Timedelta(minutes=15), "PT30M": pd.Timedelta(minutes=30), "PT60M": pd.Timedelta(hours=1)}


def fetch(src: str, dst: str, name: str, month: int, refresh: bool) -> Path:
    """Physical flow from src into dst (A11) for one month."""
    path = RAW / f"{name}_2025-{month:02d}.xml"
    if path.exists() and not refresh:
        return path
    start = pd.Timestamp(2025, month, 1)
    end = start + pd.offsets.MonthBegin(1)
    params = {"securityToken": token(), "documentType": "A11", "out_Domain": src, "in_Domain": dst,
              "periodStart": start.strftime("%Y%m%d%H%M"), "periodEnd": end.strftime("%Y%m%d%H%M")}
    for attempt in range(3):
        r = requests.get(API, params=params, timeout=120)
        if r.status_code == 200:
            path.write_bytes(r.content)
            return path
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{name} {month}: HTTP {r.status_code} {r.text[:200]}")


def parse(path: Path) -> pd.Series:
    """Hourly mean flow [MW] (finer resolutions averaged to hours)."""
    parts = []
    for ts in ET.parse(path).getroot():
        if local(ts.tag) != "TimeSeries":
            continue
        for period in (e for e in ts if local(e.tag) == "Period"):
            el = {local(e.tag): e for e in period}
            res = el["resolution"].text
            t0 = pd.Timestamp({local(e.tag): e.text for e in el["timeInterval"]}["start"]).tz_localize(None)
            pts = {int(next(c for c in p if local(c.tag) == "position").text):
                   float(next(c for c in p if local(c.tag) == "quantity").text)
                   for p in period if local(p.tag) == "Point"}
            s = pd.Series(pts).sort_index()
            s.index = t0 + (s.index - 1) * STEP[res]
            parts.append(s)
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts).groupby(level=0).mean().resample("h").mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    hours = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", name="time")
    out = {}
    for z, code in ZONES.items():
        imp = pd.concat([parse(fetch(code, DE, f"{z}_to_DE", m, args.refresh)) for m in range(1, 13)])
        exp = pd.concat([parse(fetch(DE, code, f"DE_to_{z}", m, args.refresh)) for m in range(1, 13)])
        imp, exp = (s[~s.index.duplicated()].reindex(hours) for s in (imp, exp))
        print(f"{z}: {imp.isna().sum()} / {exp.isna().sum()} hours missing (import / export), counted as 0")
        out[f"entsoe_{z}"] = imp.fillna(0) - exp.fillna(0)  # a missing direction = no flow that way
    df = pd.DataFrame(out)
    total = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])["DK"]
    total = total.reindex(hours)
    assert total.notna().all(), "Danish total missing for some hours"
    df["DK2"] = df["entsoe_DK2"]
    df["DK1"] = total - df["DK2"]
    df = df[["DK1", "DK2", "entsoe_DK1", "entsoe_DK2"]]
    df.round(1).to_csv(OUT)
    tw = df.sum() / 1e6
    print(f"net import to Germany 2025 [TWh]: DK1 {tw['DK1']:.2f}, DK2 {tw['DK2']:.2f} (ENTSO-E DK1 "
          f"{tw['entsoe_DK1']:.2f}); Danish total {total.sum() / 1e6:.2f}; old capacity split DK2 = 7.7 % = "
          f"{0.077 * total.sum() / 1e6:.2f}")
    d = (df["entsoe_DK1"] + df["entsoe_DK2"] - total).abs()
    print(f"ENTSO-E DK1 + DK2 vs. the Danish total: mean |difference| {d.mean():.0f} MW, max {d.max():.0f} MW")


if __name__ == "__main__":
    main()
