"""Grid model, full-grid upgrade phase B: compare the OSM line data with the TSOs' own data (JAO static grid model).

Why: the n-1 check flags about 40 lines above twice their rating, almost all weak lines parallel to a strong 380 kV
line, and the real plant placement did not change this (2026-10-27). The cause is probably in the OpenStreetMap line
data (circuits, ratings). The Core TSOs publish their relevant grid elements twice a year as the "Core Static Grid
Model" (JAO): one row per circuit with both substation names, voltage, maximum current Imax, R, X, B and length.

Source: JAO, Core Static Grid Model, 8th release (2025-09), "For publication" Excel, sheets Lines and Tielines.
Download: https://www.jao.eu/static-grid-model (raw files in data/raw/grid/jao_sgm_8th/).

Method
- German circuits (50Hertz, Amprion, TenneT GmbH, TransnetBW). Rating per circuit = √3 × kV × Imax, with Imax the
  fixed value, else the lowest of the seasonal values (the binding season).
- Imax: the fixed value, else the lowest seasonal value, else the minimum of the dynamic line rating (DLR).
- Substation names have no coordinates. For a circuit "A - B" at U kV, candidate substations are the model
  substations of that voltage whose OSM name shares a word with A (or B), cleaned as in plant_connections.py. The
  circuit is assigned to every OSM line on the shortest path of that voltage between a candidate of A and one of B,
  if the path is at most 1.5 × the JAO length + 10 km (an OSM line is often split at junctions). Parallel circuits on
  one OSM line are added up.
- Per matched OSM line: circuits and rating in OSM against JAO, and the reactance.
- Dynamic line rating (added 2026-10-27 for n1_redispatch.py --dlr): per matched OSM line the median uplift
  DLRmax / DLRmin − 1 of its circuits that have a DLR range (column jao_dlr_uplift, empty without DLR).

Output: data/processed/grid/jao_vs_osm_lines.csv  per OSM line: OSM circuits, s_nom, x; JAO circuits, rating, x;
        the JAO names; n-1 loading of the screening

Run:  .venv/bin/python scripts/grid/jao_lines.py   (after n1_screening.py)
"""

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import read_net  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from network import GRID  # noqa: E402
from plant_connections import OSM, words  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JAO = ROOT / "data" / "raw" / "grid" / "jao_sgm_8th" / "For publication" / "202509_Core Static Grid Model_for publication.xlsx"
OUT = GRID / "jao_vs_osm_lines.csv"
GERMAN = r"50HERTZ|AMPRION|TENNETGMBH|TRANSNETBW"


def jao_circuits() -> pd.DataFrame:
    rows = []
    for sheet in ("Lines", "Tielines"):
        d = pd.read_excel(JAO, sheet_name=sheet, header=1)
        d.columns = [str(c) for c in d.columns]
        d = d[d["TSO"].astype(str).str.upper().str.contains(GERMAN)]
        periods = d[[f"Period {i}" for i in range(1, 7)]].apply(pd.to_numeric, errors="coerce")
        imax = (pd.to_numeric(d["Fixed"], errors="coerce").fillna(periods.min(axis=1))
                .fillna(pd.to_numeric(d["DLRmin(A)"], errors="coerce")))  # dynamic line rating: its minimum
        kv = pd.to_numeric(d["Voltage_level(kV)"], errors="coerce")
        rows.append(pd.DataFrame({"sheet": sheet, "name": d["NE_name"], "tso": d["TSO"], "a": d["Full_name"],
                                  "b": d["Full_name.1"], "kv": kv, "imax_A": imax,
                                  "rating_MVA": np.sqrt(3) * kv * imax / 1e3,
                                  "length_km": pd.to_numeric(d["Length_(km)"], errors="coerce"),
                                  "x_ohm": pd.to_numeric(d[next(c for c in d.columns if c.startswith("Reactance"))],
                                                         errors="coerce"),  # the Ω in the header varies
                                  "dlr_uplift": pd.to_numeric(d["DLRmax(A)"], errors="coerce")
                                  / pd.to_numeric(d["DLRmin(A)"], errors="coerce") - 1}))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    pd.set_option("display.width", 250)
    jao = jao_circuits()
    print(f"JAO: {len(jao)} German circuits ({(jao['sheet'] == 'Tielines').sum()} on tie-lines), "
          f"Imax known for {jao['imax_A'].notna().sum()}")

    b = buses()
    tags = {f"{e['type']}/{e['id']}": e.get("tags", {}) for e in json.loads(OSM.read_text())["elements"]}
    b["words"] = b["key"].map(lambda k: words(tags.get(k, {}).get("name", "")))
    bw = b.set_index("bus_id")["words"]
    lines = read_net("lines.csv")
    lines = lines[lines["bus0"].isin(bw.index) & lines["bus1"].isin(bw.index)].copy()
    lines["w0"], lines["w1"] = lines["bus0"].map(bw), lines["bus1"].map(bw)

    jao["wa"], jao["wb"] = jao["a"].map(words), jao["b"].map(words)
    graphs = {}
    for kv, g in lines.groupby("voltage"):
        G = nx.Graph()
        for _, r in g.iterrows():
            G.add_edge(r["bus0"], r["bus1"], line=r["line_id"], km=r["length"] / 1e3)
        graphs[kv] = G
    volt = pd.Series(b["bus_id"].str.extract(r"-(\d+)$")[0].astype(float).values, index=b["bus_id"])
    hits = []
    for _, c in jao.iterrows():
        G = graphs.get(c["kv"])
        if G is None or not c["wa"] or not c["wb"]:
            continue
        on = [n for n in bw.index if volt[n] == c["kv"] and n in G]
        ca = [n for n in on if bw[n] & c["wa"]]
        cb = [n for n in on if bw[n] & c["wb"]]
        best = None
        for x in ca:
            dist, path = nx.single_source_dijkstra(G, x, weight="km")
            for y in cb:
                if y in dist and x != y and (best is None or dist[y] < best[0]):
                    best = (dist[y], path[y])
        if best is None:
            continue
        cap = 1.5 * c["length_km"] + 10 if pd.notna(c["length_km"]) else 80
        if best[0] > cap:
            continue
        for u, v in zip(best[1], best[1][1:]):
            hits.append({"line_id": G.edges[u, v]["line"],
                         **c[["name", "rating_MVA", "x_ohm", "kv", "dlr_uplift"]].to_dict()})
    h = pd.DataFrame(hits)
    per = h.groupby("line_id").agg(jao_circuits=("name", "size"), jao_rating_MVA=("rating_MVA", lambda r: r.sum(min_count=1)),
                                   jao_x_ohm=("x_ohm", lambda x: 1 / (1 / x).sum()),
                                   jao_names=("name", lambda s: "; ".join(sorted(set(s)))[:80]),
                                   jao_dlr_uplift=("dlr_uplift", "median"))
    res = lines.set_index("line_id")[["voltage", "circuits", "s_nom", "x", "length"]].join(per, how="inner")
    n1 = pd.read_csv(GRID / "n1_lines_2025.csv").set_index("line_id")[["n1_overload_h", "max_n1_loading"]]
    res = res.join(n1)
    res["rating_ratio"] = (res["jao_rating_MVA"] / res["s_nom"]).round(2)
    res.round(3).to_csv(OUT)

    print(f"matched: {h['name'].nunique()} of {len(jao)} circuits to {len(res)} of {len(lines)} OSM lines")
    print("JAO rating / OSM rating, by voltage (quantiles):")
    print(res.groupby("voltage")["rating_ratio"].describe(percentiles=[0.1, 0.5, 0.9]).round(2).to_string())
    print("circuits, OSM vs JAO (count of lines):")
    print(pd.crosstab(res["circuits"], res["jao_circuits"]).to_string())
    art = res[res["max_n1_loading"] > 2]
    print(f"\nartefact lines (n-1 above 2x rating) among the matched: {len(art)} of "
          f"{(n1['max_n1_loading'] > 2).sum()}")
    print(art[["voltage", "circuits", "s_nom", "jao_circuits", "jao_rating_MVA", "rating_ratio", "max_n1_loading",
               "jao_names"]].to_string(max_colwidth=40))


if __name__ == "__main__":
    main()
