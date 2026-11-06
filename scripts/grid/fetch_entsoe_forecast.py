"""Grid model: TSO day-ahead forecast of wind and solar per German control area 2025 (ENTSO-E, added 2026-11-06).

Why (Lukas 2026-11-06): SMARD shows the wind/solar that was fed in, i.e. what the market accepted. In hours with
negative prices part of the offered wind/solar stopped on its own (market curtailment), and that offered energy set the
price; no official hourly series of it exists. The day-ahead forecast is made before the market, so it estimates what
could have been produced. network.re_offer_extra turns it into the extra offer of the unit-commitment market. Check
(RESULTS.md, 2026-11-06): calibrated, the forecast follows the feed-in closely at normal prices (hourly corr 0.96-0.99)
and is ~1.8 GW above it in the hours <= 0 €/MWh; for onshore wind ERA5 gives the same (1,173 vs. 1,145 GWh).

Method: document A69 (wind and solar forecast), process A01 (day ahead), per control area (50Hertz, Amprion, TenneT,
TransnetBW) and half-year; raw XML cached gzip-compressed in data/raw/grid/entsoe_forecast/ (git-ignored). Curve
positions are forward-filled; 15-minute values averaged to hours. Times in UTC.

Output: data/processed/grid/entsoe_re_forecast_2025.csv   hourly MW, columns <area> <tech> (tech = wind_onshore,
        wind_offshore, solar; no offshore in Amprion and TransnetBW)

Run:  .venv/bin/python scripts/grid/fetch_entsoe_forecast.py [--refresh]   (~1 min; needs the ENTSO-E token, see
      check_units_entsoe.py)
"""

import argparse
import gzip
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_units_entsoe import API, CONTROL_AREAS, PSR, local, token  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid" / "entsoe_forecast"
OUT = ROOT / "data" / "processed" / "grid" / "entsoe_re_forecast_2025.csv"
HALVES = [("202501010000", "202507010000"), ("202507010000", "202601010000")]
HOURS = pd.date_range("2025-01-01", periods=8760, freq="h")


def fetch(area: str, start: str, end: str, refresh: bool) -> Path:
    path = RAW / f"a69_{area}_{start[:6]}.xml.gz"
    if path.exists() and not refresh:
        return path
    query = urllib.parse.urlencode({"securityToken": token(), "documentType": "A69", "processType": "A01",
                                    "in_Domain": CONTROL_AREAS[area], "periodStart": start, "periodEnd": end})
    data = urllib.request.urlopen(f"{API}?{query}", timeout=300).read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data))
    return path


def parse(path: Path, area: str) -> list[tuple]:
    rows = []
    for ts in ET.fromstring(gzip.decompress(path.read_bytes())).iter():
        if local(ts.tag) != "TimeSeries":
            continue
        tech = PSR.get(next((e.text for e in ts.iter() if local(e.tag) == "psrType"), ""), None)
        for per in (e for e in ts.iter() if local(e.tag) == "Period"):
            start = pd.Timestamp(next(e.text for e in per.iter() if local(e.tag) == "start"))
            res = next(e.text for e in per.iter() if local(e.tag) == "resolution")
            step = pd.Timedelta(minutes=15 if res == "PT15M" else 60)
            pts = {int(next(x.text for x in p if local(x.tag) == "position")):
                   float(next(x.text for x in p if local(x.tag) == "quantity")) for p in per if local(p.tag) == "Point"}
            values = pd.Series([pts.get(i) for i in range(1, max(pts) + 1)]).ffill()
            rows += [(start + i * step, area, tech, v) for i, v in enumerate(values)]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="download again instead of using the cache")
    args = parser.parse_args()
    rows = [r for area in CONTROL_AREAS for a, b in HALVES for r in parse(fetch(area, a, b, args.refresh), area)]
    df = pd.DataFrame(rows, columns=["time", "area", "tech", "MW"])
    assert set(df["tech"]) == {"wind_onshore", "wind_offshore", "solar"}, set(df["tech"])
    df["time"] = df["time"].dt.tz_convert(None).dt.floor("h")
    wide = df.groupby(["time", "area", "tech"])["MW"].mean().unstack(["area", "tech"]).reindex(HOURS)
    wide.columns = [f"{a} {t}" for a, t in wide.columns]
    gaps = int(wide.isna().sum().sum())
    wide = wide.interpolate(limit=3).fillna(0.0)  # a few missing hours (DST changes, gaps at the half-year edge)
    wide.index.name = "time_utc"
    wide.sort_index(axis=1).round(1).to_csv(OUT)
    print(f"{OUT.name}: {len(wide)} hours, {wide.shape[1]} series, {gaps} missing values filled; TWh per series:")
    print((wide.sum() / 1e6).round(1).to_string())


if __name__ == "__main__":
    main()
