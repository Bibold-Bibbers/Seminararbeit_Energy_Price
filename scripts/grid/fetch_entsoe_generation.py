"""Grid model: actual hourly generation per unit 2025 from the ENTSO-E Transparency Platform (added 2026-11-02).

Why: the market run can so far only be checked as totals (per fuel and TSO area from SMARD, and the price). ENTSO-E
publishes the actual output of every generation unit >= 100 MW (document A73, process A16), so the market dispatch and
the redispatch can be checked plant by plant and hour by hour. The unit names are written like the plant names in the
Netztransparenz redispatch measures (e.g. GUD_HERNE_6, KMW_KW2GT), which makes ENTSO-E the bridge for matching them.

Method
- One request per German control area and day (the API allows at most one day for A73): 4 x 365 requests, run in
  parallel (WORKERS); each raw XML is cached gzip-compressed in data/raw/grid/entsoe_generation/ (git-ignored).
- Curve type A03: a point holds until the next position (omitted points repeat the previous value), so positions are
  forward-filled over the period. 15-minute series are averaged to hours. Times in UTC.
- A day that ENTSO-E answers with "no matching data" is stored as empty.

Outputs
- data/processed/grid/entsoe_generation_2025.csv        hourly output [MW] per unit (columns = unit EIC), UTC index
- data/processed/grid/entsoe_generation_units_2025.csv  per unit: EIC, name, production unit EIC, fuel, control area,
                                                         hours with data, energy [TWh]

Run:  .venv/bin/python scripts/grid/fetch_entsoe_generation.py [--refresh] [--days 14]   (~25 min first run, needs
      the ENTSO-E token, see check_units_entsoe.py; afterwards ~1 min from the cache)
"""

import argparse
import gzip
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_units_entsoe import API, CONTROL_AREAS, PSR, local, token  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid" / "entsoe_generation"
OUT = ROOT / "data" / "processed" / "grid"
START = pd.Timestamp("2025-01-01", tz="UTC")
HOURS = pd.date_range(START, periods=8760, freq="h")
WORKERS = 6
RES = {"PT60M": 60, "PT30M": 30, "PT15M": 15}


def fetch(area: str, day: int, refresh: bool) -> Path:
    path = RAW / area / f"{day:03d}.xml.gz"
    if path.exists() and not refresh:
        return path
    t0 = START + pd.Timedelta(days=day)
    query = urllib.parse.urlencode({"securityToken": token(), "documentType": "A73", "processType": "A16",
                                    "in_Domain": CONTROL_AREAS[area], "periodStart": t0.strftime("%Y%m%d%H%M"),
                                    "periodEnd": (t0 + pd.Timedelta(days=1)).strftime("%Y%m%d%H%M")})
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(f"{API}?{query}", timeout=120).read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 400:  # "no matching data" comes as HTTP 400 with an acknowledgement document
                data = e.read()
                break
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{area} day {day}: request failed 5 times")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data))
    return path


def parse(path: Path, area: str) -> tuple[dict, list]:
    """Hourly values {eic: Series} and unit rows of one cached day."""
    root = ET.fromstring(gzip.decompress(path.read_bytes()))
    if local(root.tag) == "Acknowledgement_MarketDocument":
        return {}, []
    series, units = {}, []
    for ts in (e for e in root if local(e.tag) == "TimeSeries"):
        eic = name = psr = prod = None
        for e in ts.iter():
            tag = local(e.tag)
            if tag == "registeredResource.mRID":
                prod = e.text
            elif tag == "psrType":
                psr = e.text
            elif tag == "PowerSystemResources":
                for f in e:
                    if local(f.tag) == "mRID":
                        eic = f.text
                    elif local(f.tag) == "name":
                        name = f.text
        for period in (e for e in ts if local(e.tag) == "Period"):
            start = res = None
            points = {}
            for e in period:
                tag = local(e.tag)
                if tag == "timeInterval":
                    start = pd.Timestamp(next(f.text for f in e if local(f.tag) == "start"))
                    end = pd.Timestamp(next(f.text for f in e if local(f.tag) == "end"))
                elif tag == "resolution":
                    res = RES[e.text]
                elif tag == "Point":
                    pos = qty = None
                    for f in e:
                        if local(f.tag) == "position":
                            pos = int(f.text)
                        elif local(f.tag) == "quantity":
                            qty = float(f.text)
                    points[pos] = qty
            n = int((end - start) / pd.Timedelta(minutes=res))
            vals = pd.Series(np.nan, index=range(1, n + 1))
            vals.loc[list(points)] = list(points.values())
            vals = vals.ffill()  # curve type A03: an omitted position repeats the previous value
            vals.index = pd.date_range(start, periods=n, freq=f"{res}min")
            hourly = vals.resample("h").mean()
            series[eic] = pd.concat([series[eic], hourly]) if eic in series else hourly
        units.append({"eic": eic, "name": name, "production_unit": prod,
                      "fuel": PSR.get(psr, psr), "control_area": area})
    return series, units


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--days", type=int, default=365, help="first n days only (test)")
    args = parser.parse_args()

    jobs = [(a, d) for a in CONTROL_AREAS for d in range(args.days)]
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        paths = []
        for i, p in enumerate(pool.map(lambda j: (j[0], fetch(j[0], j[1], args.refresh)), jobs)):
            paths.append(p)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1} of {len(jobs)} days fetched, {time.time() - t0:.0f} s", flush=True)

    cols, meta = {}, {}
    for area, path in paths:
        series, units = parse(path, area)
        for eic, s in series.items():
            cols.setdefault(eic, []).append(s)
        for u in units:
            meta.setdefault(u["eic"], u)
    dup = {}
    for eic, parts in cols.items():
        s = pd.concat(parts)
        dup[eic] = int(s.index.duplicated().sum())  # same unit reported twice in an hour (e.g. by two control areas)
        cols[eic] = s[~s.index.duplicated()]
    if sum(dup.values()):
        print(f"duplicate unit-hours dropped (first value kept): {sum(dup.values())} in "
              f"{sum(v > 0 for v in dup.values())} units")
    gen = pd.DataFrame(cols)
    gen = gen.reindex(HOURS if args.days == 365 else gen.index.sort_values())
    gen.index.name = "time_utc"
    units = pd.DataFrame(meta.values()).set_index("eic").loc[gen.columns]
    units.index.name = "eic"
    units["hours_with_data"] = gen.notna().sum()
    units["TWh"] = gen.sum() / 1e6
    sfx = "" if args.days == 365 else f"_days{args.days}"
    gen.round(1).to_csv(OUT / f"entsoe_generation_2025{sfx}.csv")
    units.reset_index().to_csv(OUT / f"entsoe_generation_units_2025{sfx}.csv", index=False)
    print(f"{len(units)} units, {units['TWh'].sum():.1f} TWh; by fuel [TWh]:")
    print(units.groupby("fuel")["TWh"].sum().round(1).to_string())


if __name__ == "__main__":
    main()
