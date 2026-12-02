"""Hourly cross-border flows 2025 per model node (grid step 3: imports enter the grid where the interconnectors are).

In the market run the net import was spread over the nodes by load share, which does not matter in one zone. With
line limits it does: Danish and Norwegian imports arrive in the north, Swiss and French ones in the south-west.

1. Interconnectors from the PyPSA-Eur OSM network v0.7: every AC line with one end in Germany and one abroad, and
   every DC link whose converter sits in Germany (NordLink, Baltic Cable, Kontek, ALEGrO). Each gets the node of its
   German substation (buses_nodes.csv; the four DC converter stations are not in it and get the node of the nearest
   AC substation). Capacity = summed thermal rating (AC) or rated power (DC).
2. Physical flows per neighbouring country, 15-min, from Energy-Charts (ENTSO-E physical flows), averaged to hours.
   Sign as published: positive = import into Germany (checked against load − generation below).
3. A country's flow is shared over its interconnector nodes in proportion to capacity (e.g. Denmark: AC lines into
   TenneT North and Kontek DC into 50Hertz).
4. Residual = SMARD load − all SMARD generation − measured net import: grid losses, unmetered generation and
   measurement differences. It stays spread over the nodes by load share, as in the market run.

Outputs
- data/processed/grid/interconnectors_DE.csv          one row per line / link: country, node, kind, capacity
- data/processed/grid/border_flows_nodes_hourly_2025.csv  time (UTC), node, import_MW (measured flows) and
  residual_MW; import + residual summed over nodes = load − generation every hour
- data/processed/grid/border_flows_country_hourly_2025.csv  time (UTC) × country, measured physical flow [MW]
  (used to place the flows in the grid clusters, network.py)
Raw: data/raw/grid/cbpf/cbpf_DE_2025-MM.json (Energy-Charts API, cached)

Run:  .venv/bin/python scripts/grid/border_flows.py [--refresh]   (after tso_areas.py, split_tennet.py)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from border_capacities import read_net

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"
RAW = ROOT / "data" / "raw" / "grid" / "cbpf"
API = "https://api.energy-charts.info/cbpf"
NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
COUNTRY_CODE = {"Austria": "AT", "Belgium": "BE", "Czech Republic": "CZ", "Denmark": "DK", "France": "FR",
                "Luxembourg": "LU", "Netherlands": "NL", "Norway": "NO", "Poland": "PL", "Sweden": "SE",
                "Switzerland": "CH"}


# ties missing in the OSM network (added 2026-12-01, Lukas; found 2026-11-24): the Kriegers Flak Combined Grid
# Solution, a 400 MW back-to-back converter at Bentwisch 380 kV (DE-DK2, since 2020) next to Kontek (600 MW); the
# measured DE<->DK2 flow (ENTSO-E) reaches 1,001 MW and is above 600 MW in 3,363 hours of 2025
MANUAL_TIES = [{"id": "kriegers_flak_cgs-DC", "kind": "DC", "country": "DK", "de_bus": "way/32063539-380",
                "capacity_MW": 400.0}]


def interconnectors() -> pd.DataFrame:
    buses = read_net("buses.csv").set_index("bus_id")
    node = pd.read_csv(GRID / "buses_nodes.csv").set_index("bus_id")["node"]
    country = buses["country"]

    lines = read_net("lines.csv")
    lines = lines[lines["under_construction"].eq("f")]
    c0, c1 = lines["bus0"].map(country), lines["bus1"].map(country)
    ac = lines[(c0 == "DE") ^ (c1 == "DE")]
    de_bus = ac["bus0"].where(c0[ac.index] == "DE", ac["bus1"])
    ac = pd.DataFrame({"id": ac["line_id"], "kind": "AC", "country": c1[ac.index].where(c0[ac.index] == "DE",
                                                                                         c0[ac.index]),
                       "de_bus": de_bus, "capacity_MW": ac["s_nom"]})

    # DC links run between DC buses; converters connect them to the AC buses
    conv = read_net("converters.csv")
    other = {**dict(zip(conv["bus0"], conv["bus1"])), **dict(zip(conv["bus1"], conv["bus0"]))}
    links = read_net("links.csv")
    links = links[links["under_construction"].eq("f")]
    a0, a1 = links["bus0"].map(lambda b: other.get(b, b)), links["bus1"].map(lambda b: other.get(b, b))
    l0, l1 = a0.map(country), a1.map(country)
    dc = links[(l0 == "DE") ^ (l1 == "DE")]
    dc = pd.DataFrame({"id": dc["link_id"], "kind": "DC", "country": l1[dc.index].where(l0[dc.index] == "DE",
                                                                                         l0[dc.index]),
                       "de_bus": a0[dc.index].where(l0[dc.index] == "DE", a1[dc.index]),
                       "capacity_MW": dc["p_nom"]})

    ic = pd.concat([ac, dc, pd.DataFrame(MANUAL_TIES)], ignore_index=True)
    ic["node"] = ic["de_bus"].map(node)
    # DC converter stations are not in buses_nodes.csv: take the node of the nearest German AC substation
    ac_buses = buses.loc[node.index, ["x", "y"]]
    for i in ic.index[ic["node"].isna()]:
        x, y = buses.loc[ic.at[i, "de_bus"], ["x", "y"]]
        d = (ac_buses["x"] - x) ** 2 * np.cos(np.radians(y)) ** 2 + (ac_buses["y"] - y) ** 2
        ic.at[i, "node"] = node[d.idxmin()]
    assert ic["node"].isin(NODES).all()
    return ic


def fetch_flows(refresh: bool) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for month in pd.date_range("2025-01-01", "2025-12-01", freq="MS", tz="UTC"):
        path = RAW / f"cbpf_DE_{month:%Y-%m}.json"
        if refresh or not path.exists():
            end = month + pd.offsets.MonthBegin(1)
            for attempt in range(5):  # the API rate-limits bursts of requests (HTTP 429)
                r = requests.get(API, params={"country": "de", "start": month.isoformat(), "end": end.isoformat()},
                                 timeout=120)
                if r.status_code != 429:
                    break
                time.sleep(30 * (attempt + 1))
            r.raise_for_status()
            path.write_text(r.text)
            time.sleep(2)
        d = json.loads(path.read_text())
        idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
        frames.append(pd.DataFrame({c["name"]: c["data"] for c in d["countries"] if c["name"] != "sum"},
                                   index=idx).astype(float))
    f = pd.concat(frames)
    f = f[~f.index.duplicated()]
    f = f[(f.index >= "2025-01-01") & (f.index < "2026-01-01")]
    hourly = f.resample("h").mean() * 1000  # GW -> MW
    hourly.index = hourly.index.tz_localize(None)
    return hourly.rename(columns=COUNTRY_CODE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    ic = interconnectors()
    ic.to_csv(GRID / "interconnectors_DE.csv", index=False)
    share = ic.groupby(["country", "node"])["capacity_MW"].sum()
    share = (share / share.groupby(level="country").transform("sum")).unstack("node", fill_value=0)

    flows = fetch_flows(args.refresh)
    assert len(flows) == 8760 and flows.notna().all().all(), flows.isna().sum()
    assert set(flows.columns) <= set(share.index), set(flows.columns) - set(share.index)
    imports = flows @ share.loc[flows.columns, NODES]  # MW per node

    smard = pd.read_csv(GRID / "smard_nodes_hourly_2025.csv", parse_dates=["time"])
    smard["time"] = smard["time"].dt.tz_localize(None)
    s = smard.pivot_table(index="time", columns="series", values="MW", aggfunc="sum")
    load_node = smard[smard["series"] == "load"].pivot(index="time", columns="node", values="MW")
    net_import = s["load"] - s.drop(columns="load").sum(axis=1)
    measured = flows.sum(axis=1)
    corr = np.corrcoef(measured, net_import)[0, 1]
    assert corr > 0.9, f"sign check failed: corr(measured flows, load − generation) = {corr:.2f}"
    residual = net_import - measured
    load_share = load_node.sum() / load_node.sum().sum()
    out = pd.concat({"import_MW": imports, "residual_MW": pd.DataFrame(
        np.outer(residual, load_share[NODES]), index=residual.index, columns=NODES)}, axis=1)
    long = out.stack("node", future_stack=True).reset_index().rename(columns={"level_0": "time"})
    long["time"] = long["time"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    long.round(1).to_csv(GRID / "border_flows_nodes_hourly_2025.csv", index=False)
    flows.rename_axis("time").round(1).to_csv(GRID / "border_flows_country_hourly_2025.csv")

    print(ic.groupby(["country", "node", "kind"])["capacity_MW"].agg(["size", "sum"]).round(0).to_string())
    print(f"\nmeasured net import {measured.sum() / 1e6:.1f} TWh, load − generation {net_import.sum() / 1e6:.1f} TWh, "
          f"residual {residual.sum() / 1e6:.1f} TWh (mean {residual.mean():.0f} MW, sd {residual.std():.0f} MW), "
          f"hourly correlation {corr:.3f}")
    print("net import per country 2025 [TWh]:", (flows.sum() / 1e6).round(1).sort_values().to_dict())
    print("net import per node 2025 [TWh]:", (imports.sum() / 1e6).round(1).to_dict())


if __name__ == "__main__":
    main()
