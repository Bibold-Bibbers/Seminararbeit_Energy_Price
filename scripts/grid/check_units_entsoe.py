"""Check the TSO node of the conventional plants against ENTSO-E, which publishes every unit >= 100 MW per control area.

Source
- ENTSO-E Transparency Platform REST API, "Installed Capacity per Production Unit" (document A71, process A33,
  year 2025), one request per German control area. Needs a free API token: environment variable ENTSOE_API_KEY or
  the file data/raw/grid/entsoe_token.txt (git-ignored). Raw XML cached in data/raw/grid/entsoe_units/.

Checks
1. Capacity per control area and fuel (lignite, hard coal, gas): ENTSO-E vs. our plants_nodes_2025.csv (market +
   grid reserve, TenneT North + South). Our values are lower where EWI uses mean available capacity.
2. Every ENTSO-E unit matched by name to the EWI plant list (closest name of the same fuel, candidates only, check
   by hand); units whose control area differs from our node are listed. GKM Mannheim is printed in any case.

Output
- data/processed/grid/entsoe_units_2025.csv   control area, unit, EIC, fuel, MW, matched EWI unit and its node

Run:  .venv/bin/python scripts/grid/check_units_entsoe.py [--refresh]
"""

import argparse
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid" / "entsoe_units"
TOKEN_FILE = ROOT / "data" / "raw" / "grid" / "entsoe_token.txt"
OUT = ROOT / "data" / "processed" / "grid"
API = "https://web-api.tp.entsoe.eu/api"

CONTROL_AREAS = {"50Hertz": "10YDE-VE-------2", "Amprion": "10YDE-RWENET---I",
                 "TenneT": "10YDE-EON------1", "TransnetBW": "10YDE-ENBW-----N"}
PSR = {"B02": "lignite", "B05": "hard_coal", "B04": "gas", "B06": "oil", "B17": "waste", "B03": "other",
       "B20": "other", "B01": "biomass", "B10": "pumped_storage", "B11": "hydro", "B12": "hydro",
       "B14": "nuclear", "B16": "solar", "B18": "wind_offshore", "B19": "wind_onshore"}
EWI_FUEL = {"CCGT": "gas", "OCGT": "gas", "Coal": "hard_coal", "Lignite": "lignite", "Oil": "oil",
            "Waste": "waste", "Other": "other"}
FUELS = ["lignite", "hard_coal", "gas"]


def token():
    key = os.environ.get("ENTSOE_API_KEY") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "")
    if not key:
        sys.exit("No ENTSO-E token: set ENTSOE_API_KEY or write it to data/raw/grid/entsoe_token.txt")
    return key


def fetch(area, eic, refresh):
    path = RAW / f"{area}_2025.xml"
    if refresh or not path.exists():
        query = urllib.parse.urlencode({"securityToken": token(), "documentType": "A71", "processType": "A33",
                                        "in_Domain": eic, "periodStart": "202412312300",
                                        "periodEnd": "202512312300"})
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(f"{API}?{query}", timeout=120).read())
    return path


def local(tag):
    return tag.rsplit("}", 1)[-1]


def parse(path, area):
    """One row per TimeSeries: unit name, EIC, PSR type, installed capacity [MW]."""
    root = ET.parse(path).getroot()
    if local(root.tag) == "Acknowledgement_MarketDocument":
        reason = " ".join(e.text or "" for e in root.iter() if local(e.tag) == "text")
        raise RuntimeError(f"ENTSO-E refused the request for {area}: {reason}")
    rows = []
    for ts in (e for e in root.iter() if local(e.tag) == "TimeSeries"):
        fields = {local(e.tag): (e.text or "").strip() for e in ts.iter()}
        # the response holds one TimeSeries per unit and year (2024 and 2025): keep only the 2025 one
        # (bug until 2026-11-02: both were summed, about 2x the capacity)
        if not fields.get("start", "").startswith("2024-12-31T23:00"):
            continue
        rows.append({"control_area": area, "unit": fields.get("registeredResource.name"),
                     "eic": fields.get("registeredResource.mRID"),
                     "fuel": PSR.get(fields.get("psrType"), fields.get("psrType")),
                     "MW": float(fields.get("quantity", "nan"))})
    return rows


def norm(name):
    return re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    units = pd.DataFrame([row for area, eic in CONTROL_AREAS.items() for row in parse(fetch(area, eic, args.refresh),
                                                                                      area)])
    plants = pd.read_csv(OUT / "plants_nodes_2025.csv")
    plants = plants[plants["role"].isin(["market", "grid_reserve"]) & (plants["node"] != "unlocated")].copy()
    plants["fuel"] = plants["type"].map(EWI_FUEL)
    plants["control_area"] = plants["node"].replace({"TenneT_North": "TenneT", "TenneT_South": "TenneT"})

    # 1. capacity per control area and fuel
    ours = plants.pivot_table(index="fuel", columns="control_area", values="p_nom_MW", aggfunc="sum",
                              fill_value=0) / 1e3
    theirs = units.pivot_table(index="fuel", columns="control_area", values="MW", aggfunc="sum", fill_value=0) / 1e3
    print("installed capacity [GW], ENTSO-E (units >= 100 MW) / ours (all EWI units)")
    for fuel in FUELS:
        cells = [f"{a}: {theirs.get(a, {}).get(fuel, 0):.1f} / {ours.get(a, {}).get(fuel, 0):.1f}"
                 for a in CONTROL_AREAS]
        print(f"  {fuel:10s} " + "   ".join(cells))

    # 2. unit by unit: EWI unit of the same fuel whose operator + name share most words with the ENTSO-E name
    words = {i: set(norm(f"{r.operator} {r.unit}")) for i, r in plants.iterrows()}
    matches = []
    for _, u in units[units["fuel"].isin(EWI_FUEL.values())].iterrows():
        target = set(norm(u["unit"]))
        scores = {i: len(target & words[i]) / max(len(target), 1) for i in plants.index[plants["fuel"] == u["fuel"]]}
        hit = max(scores, key=scores.get, default=None)
        if hit is None or scores[hit] < 0.6:
            hit = None
        matches.append({"ewi_unit": plants.at[hit, "unit"] if hit is not None else None,
                        "ewi_node": plants.at[hit, "node"] if hit is not None else None})
    units = units.join(pd.DataFrame(matches, index=units.index[units["fuel"].isin(EWI_FUEL.values())]))
    ewi_area = units["ewi_node"].replace({"TenneT_North": "TenneT", "TenneT_South": "TenneT"})
    units["agrees"] = ewi_area.eq(units["control_area"]).where(units["ewi_node"].notna())
    OUT.mkdir(parents=True, exist_ok=True)
    units.to_csv(OUT / "entsoe_units_2025.csv", index=False)

    gkm = units[units["unit"].str.contains("GKM|Mannheim", case=False, na=False)]
    print("\nGKM Mannheim in ENTSO-E:\n" + (gkm.to_string(index=False) if len(gkm) else "  not found by name"))
    matched = units["agrees"].notna()
    differ = units[units["agrees"].eq(False)]
    print(f"\n{int(matched.sum())} of {int(units['fuel'].isin(EWI_FUEL.values()).sum())} conventional ENTSO-E units "
          f"matched by name; {len(differ)} sit in another control area than our node (check by hand):")
    print(differ[["control_area", "unit", "fuel", "MW", "ewi_unit", "ewi_node"]].to_string(index=False))


if __name__ == "__main__":
    main()
