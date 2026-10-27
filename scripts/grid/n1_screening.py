"""Grid model, phase A of the full-grid upgrade: n-1 screening of the 2025 market dispatch on the full grid.

Why: the model limits flows with a flat share of the thermal rating (70 / 80 %) as a stand-in for n-1 security. The
TSOs instead check every line against the flow it would carry after the outage of another element (n-1), and the
Bundesnetzagentur's lists of overloaded elements come from that check. In a corridor of parallel lines (TenneT's
north-south axis into Hesse, the Elbe-Weser area) an outage shifts flow onto the remaining lines, so those lines can
be overloaded n-1 although they stay below a flat limit. This script tests whether n-1 explains the bottlenecks the
model misses, before the model is rebuilt around it.

Method
- Flows: the one-zone market dispatch 2025 of the 34-cluster model on the full grid (781 substations, 1,019 lines,
  153 transformers), exactly as in full_grid_flows.py (same injections, same PTDF); before redispatch, like the
  TSOs' operational planning that BNetzA's lists come from.
- Outages: every line whose loss does not split the grid (PTDF of the line on its own transfer < 0.999).
  Transformers are not taken out. Line outage distribution factors LODF[l, k] = PTDF_l(k) / (1 − PTDF_k(k)), where
  PTDF_l(k) is the flow on l per MW sent from one end of k to the other; flow on l after k fails = f_l + LODF[l, k] f_k.
- Check: per line and hour the n-1 loading = largest |flow after any outage| / thermal rating; overloaded when
  above 1 (100 % of the rating, no temporary overload allowance). Also the n-0 loading (no outage) for comparison.
- BNetzA 2023 elements (check_bottlenecks.py): hours in which a line on the shortest path between the element's
  substations is overloaded n-1; found when ≥ 100 h, as in full_grid_flows.py.

Outputs
- data/processed/grid/n1_lines_2025.csv           per real line: n-0 / n-1 overload hours at 100 % of rating, max
                                                   loadings, the outage that overloads it most often
- data/processed/grid/n1_vs_bnetza_2023.csv       per BNetzA element: n-1 overload hours on its path, verdict
- figures/grid_n1_vs_bnetza.{png,pdf}              map: n-1 overload hours per real line (left), BNetzA 2023 (right)

Curative rule --curative-lodf θ (2026-10-27, phase B option 3): for a monitored 220 kV line, outages of 380 kV lines
with |LODF| ≥ θ are not counted. Such a weak line parallel to a strong 380 kV line would take a large share of its
flow; the TSOs relieve it after the outage by switching (curative measure), not by redispatch before it. Only 0.1 % of
all pairs of a 220 kV line and a 380 kV outage have |LODF| > 0.3. Default θ = CURATIVE_LODF = 0.5 (51 pairs; artefact
lines 37 -> 27, BNetzA hours found unchanged at 79 %); θ = 0.3 also drops the real bottleneck Würgassen-Bergshausen.
--curative-lodf 0 switches the rule off. Other values get the suffix _cur<θ×100>.

220 kV loops --loops monitored|unmonitored|open (2026-10-27): 220 kV lines whose market flow without an outage exceeds
LOOP_LOADING × rating (the criterion of critical_lines.py, twice the 70 % limit) are loops parallel to the 380 kV grid that
the TSOs operate open. 'unmonitored' keeps them in the grid but does not check them (as critical_lines.py does); 'open'
removes them from the grid, so their flow moves to the neighbouring lines. The loops come from the default run
(LOOPS_FROM = the run with all lines monitored). Default since 2026-10-27 (Lukas): unmonitored. Other modes get the
suffix _loops_<mode>.

Sensitivity --jao-ratings (2026-10-27): the ratings of the OSM lines matched to the TSOs' Core static grid model
(jao_lines.py) are replaced by the TSO ratings; reactances and flows stay as in OSM. Outputs get the suffix _jao.

Run:  .venv/bin/python scripts/grid/n1_screening.py [--jao-ratings]   (after market_run.py --level clusters; needs
      MaStR, ~2 min)
"""

import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from shapely import wkt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import (FIG, GREY, INK, MUTED, RAMP, WIDTHS, background, buses, draw_bnetza,  # noqa: E402
                               klass, legend, locate, read_elements)
from full_grid_flows import Placer, bus_weights, grid, injections, ptdf  # noqa: E402
from network import GRID  # noqa: E402

RADIAL = 0.999  # an outage with PTDF_k(k) above this splits the grid and is not screened
FOUND_H = 100  # BNetzA element found when a line on its path is overloaded in at least this many hours
CURATIVE_LODF = 0.5  # default of the curative rule (see docstring)
LOOP_LOADING = 1.4  # 220 kV loops: market flow above this × rating without an outage
LOOPS_FROM = "n1_lines_2025_loops_monitored.csv"
CHUNK = 24  # hours per block of the outage calculation (memory: CHUNK × lines × outages floats)


def lodf(h: np.ndarray, branches: pd.DataFrame, bus_list: list[str], outages: np.ndarray) -> np.ndarray:
    """Branch × outage matrix of line outage distribution factors."""
    idx = {bus: i for i, bus in enumerate(bus_list)}
    i0 = branches["bus0"].map(idx).values[outages]
    i1 = branches["bus1"].map(idx).values[outages]
    phi = h[:, i0] - h[:, i1]  # flow on every branch per MW sent across each outage line
    own = phi[outages, np.arange(len(outages))]
    out = phi / (1 - own)[None, :]
    out[outages, np.arange(len(outages))] = -1.0  # the failed line itself carries nothing
    return out


def loop_lines() -> set:
    """220 kV loops: lines whose market flow without an outage exceeds LOOP_LOADING × rating (default run)."""
    base = pd.read_csv(GRID / LOOPS_FROM)
    return set(base.loc[(base["voltage"] == 220) & (base["max_n0_loading"] > LOOP_LOADING), "line_id"])


def contingencies(branches: pd.DataFrame, bus_list: list[str], h: np.ndarray, loops: set,
                  curative_lodf: float = CURATIVE_LODF) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monitored lines, screened outages and the monitored × outage LODF matrix with the curative rule applied
    (a pair left out by the rule has LODF 0, so the outage leaves the line at its n-0 flow)."""
    is_line = (branches["kind"] == "line").values
    idx = {bus: i for i, bus in enumerate(bus_list)}
    own = h[np.arange(len(branches)), branches["bus0"].map(idx).values] - \
        h[np.arange(len(branches)), branches["bus1"].map(idx).values]
    outages = np.where(is_line & (own < RADIAL))[0]
    print(f"{len(outages)} line outages screened, {is_line.sum() - len(outages)} radial lines skipped")
    mon = np.where(is_line & ~branches["line_id"].isin(loops).values)[0]
    m = lodf(h, branches, bus_list, outages)[mon]
    if curative_lodf:
        v = branches["voltage"].values
        curative = (v[mon][:, None] == 220) & (v[outages][None, :] == 380) & (np.abs(m) >= curative_lodf)
        m[curative] = 0.0
        print(f"curative rule: {curative.sum():,} of {curative.size:,} line-outage pairs not checked "
              f"(220 kV line, 380 kV outage, |LODF| ≥ {curative_lodf})")
    return mon, outages, m


def screen(flow: np.ndarray, flow_out: np.ndarray, rating: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per hour and monitored line: n-1 loading and the outage that causes it (flow_out: flows of the outage lines)."""
    n_t, n_l = flow.shape
    load = np.empty((n_t, n_l), dtype=np.float32)
    worst = np.empty((n_t, n_l), dtype=np.int32)
    for s in range(0, n_t, CHUNK):
        f = flow[s:s + CHUNK]
        post = np.abs(f[:, :, None] + m[None, :, :] * flow_out[s:s + CHUNK][:, None, :])  # hours × lines × outages
        worst[s:s + CHUNK] = post.argmax(axis=2)
        load[s:s + CHUNK] = np.take_along_axis(post, worst[s:s + CHUNK][:, :, None], axis=2)[:, :, 0] / rating
    return load, worst


def compare(branches: pd.DataFrame, over: np.ndarray, merged: dict, b: pd.DataFrame) -> tuple:
    """Per BNetzA element: hours in which any line on its path is overloaded n-1."""
    subs = locate(b)
    subs["bus"] = subs["bus_id"].map(lambda x: merged.get(x, x))
    g = nx.Graph()
    for i, r in branches.iterrows():
        g.add_edge(r["bus0"], r["bus1"], idx=i, weight=max(r["length"], 1.0))
    elements = read_elements()
    old = pd.read_csv(GRID / "full_grid_vs_bnetza_2023.csv").set_index("element")
    rows = []
    for _, e in elements.iterrows():
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        if pd.notna(e["abroad"]) or len(chain) == 1:
            rows.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "n1_overload_h": np.nan,
                         "verdict": "cross-border (not modelled)"})
            continue
        idx = []
        for a, c in zip(chain, chain[1:]):
            path = nx.shortest_path(g, subs.at[a, "bus"], subs.at[c, "bus"], weight="weight")
            idx += [g.edges[u, v]["idx"] for u, v in zip(path, path[1:])]
        h = int(over[:, idx].any(axis=1).sum())
        verdict = (f"found n-1 (≥ {FOUND_H} h)" if h >= FOUND_H else "rarely (< 100 h)" if h > 0 else
                   "not overloaded n-1")
        rows.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "n1_overload_h": h, "verdict": verdict})
    cmp = pd.DataFrame(rows).sort_values("bnetza_h_2023", ascending=False)
    cmp["full_grid_70pct_h"] = cmp["element"].map(old["full_grid_overload_h"])
    return cmp, elements, subs


def plot(res: pd.DataFrame, branches: pd.DataFrame, cmp: pd.DataFrame, elements, subs, sfx: str = "",
         title: str | None = None, note: str | None = None, name: str = "grid_n1_vs_bnetza") -> None:
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    geom = gpd.GeoSeries(branches["geometry"].map(wkt.loads).values, crs="EPSG:4326").to_crs(CRS)
    lines = gpd.GeoDataFrame(res.reset_index(drop=True), geometry=geom.values, crs=CRS)
    lines = lines[lines["kind"] == "line"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2))
    for ax in axes:
        background(ax, areas)
    ax = axes[0]
    lines[lines["n1_overload_h"] < 1].plot(ax=ax, color=GREY, linewidth=0.6)
    for k in range(len(RAMP)):
        part = lines[lines["n1_overload_h"].map(klass) == k]
        if len(part):
            part.plot(ax=ax, color=RAMP[k], linewidth=WIDTHS[k], capstyle="round")
    ax.set_title(title or "Model dispatch 2025 on the full grid, n-1: hours in which a line\nexceeds 100 % of its "
                 "rating after the worst single line outage", loc="left", fontsize=10.5, color=INK)
    n_over = int((lines["n1_overload_h"] >= FOUND_H).sum())
    ax.text(0.0, -0.005, f"{n_over} of {len(lines)} real lines overloaded n-1 in ≥ {FOUND_H} h " + (
            f"(n-0 at 70 % of rating: {int((lines['n0_70pct_h'] >= FOUND_H).sum())})" if "n0_70pct_h" in lines else ""),
            transform=ax.transAxes, va="top", fontsize=7.2, color=INK)
    draw_bnetza(axes[1], elements, subs, cmp.set_index("element")["verdict"].astype(str), "model: ")
    legend(fig, "real line, never overloaded n-1")
    dom = cmp[cmp["verdict"] != "cross-border (not modelled)"]
    share = dom.loc[dom["verdict"].str.startswith("found"), "bnetza_h_2023"].sum() / dom["bnetza_h_2023"].sum()
    fig.text(0.01, -0.03,
             f"Of the BNetzA hours on domestic elements, {share:.0%} lie on elements overloaded n-1 in ≥ {FOUND_H} h "
             "(a line on the path between the substations).\n" + (note or "Left: one-zone market dispatch 2025 of "
             "the 34-cluster model shared out over the real substations (as in grid_full_network_vs_bnetza), DC power "
             "flow, every line checked after the outage of every other line that does not split the grid; no "
             "redispatch.") + "\n"
             "Sources: Bundesnetzagentur, Quartalsberichte Netzengpassmanagement Q1–Q4 2023; PyPSA-Eur OSM network "
             "v0.7 (ODbL); MaStR; BKG VG250 (dl-de/by-2-0); own model.", fontsize=7, color=MUTED, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}{sfx}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jao-ratings", action="store_true", help="TSO ratings from jao_lines.py where matched")
    parser.add_argument("--curative-lodf", type=float, default=CURATIVE_LODF,
                        help="ignore 380 kV outages for 220 kV lines with |LODF| at least this value")
    parser.add_argument("--loops", choices=["monitored", "unmonitored", "open"], default="unmonitored")
    args = parser.parse_args()
    sfx = ("_jao" if args.jao_ratings else "") + ("" if args.loops == "unmonitored" else f"_loops_{args.loops}")
    sfx = sfx + ("" if args.curative_lodf == CURATIVE_LODF
                                                    else f"_cur{args.curative_lodf * 100:.0f}")
    pd.set_option("display.width", 250)
    t0 = time.time()
    b = buses()
    branches, connected, merged = grid(b)
    loops = set()
    if args.loops != "monitored":
        loops = loop_lines()
        print(f"220 kV loops ({args.loops}): {sorted(loops)}")
    if args.loops == "open":  # open one loop after the other, but only if the grid stays connected
        for lid in sorted(loops):
            rest = branches[branches["line_id"] != lid]
            g = nx.Graph(list(zip(rest["bus0"], rest["bus1"])))
            if set(connected) <= max(nx.connected_components(g), key=len):
                branches = rest.reset_index(drop=True)
                print(f"  opened {lid}")
            else:
                print(f"  kept closed {lid}: opening it cuts off part of the grid (a radial feeder, not a loop)")
    bus_list = connected
    placer = Placer(b, connected, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    p_fixed, p_disp, times = injections(bus_weights(placer, areas, plants), bus_list, b, merged)
    p = p_fixed + p_disp
    h = ptdf(branches, bus_list)
    flow = p @ h.T
    flow -= np.outer(p.sum(axis=1), h[:, 0])  # as in full_grid_flows.py
    print(f"flows ready after {time.time() - t0:.0f} s")

    mon, outages, m = contingencies(branches, bus_list, h, loops, args.curative_lodf)
    if args.jao_ratings:
        jao = pd.read_csv(GRID / "jao_vs_osm_lines.csv").set_index("line_id")["jao_rating_MVA"].dropna()
        hit = branches["line_id"].isin(jao.index)
        branches.loc[hit, "s_nom"] = branches.loc[hit, "line_id"].map(jao).values
        print(f"TSO ratings (JAO) on {hit.sum()} lines")
    rating = branches["s_nom"].values[mon]
    n1, worst = screen(flow[:, mon].astype(np.float32), flow[:, outages].astype(np.float32), rating.astype(np.float32),
                       m.astype(np.float32))
    n0 = np.abs(flow[:, mon]) / rating
    print(f"n-1 screening done after {time.time() - t0:.0f} s")

    over_n1 = np.zeros((len(times), len(branches)), dtype=bool)
    over_n1[:, mon] = n1 > 1
    res = branches[["line_id", "kind", "bus0", "bus1", "voltage", "s_nom", "length"]].copy()
    cl = b.set_index("bus_id")["cluster"]
    res["cluster0"], res["cluster1"] = res["bus0"].map(cl), res["bus1"].map(cl)
    res["n0_70pct_h"] = 0
    res["n0_100pct_h"] = 0
    res["n1_overload_h"] = 0
    res["max_n0_loading"] = np.nan
    res["max_n1_loading"] = np.nan
    res["worst_outage"] = ""
    res.loc[mon, "n0_70pct_h"] = (n0 > 0.7).sum(axis=0)
    res.loc[mon, "n0_100pct_h"] = (n0 > 1).sum(axis=0)
    res.loc[mon, "n1_overload_h"] = (n1 > 1).sum(axis=0)
    res.loc[mon, "max_n0_loading"] = n0.max(axis=0).round(3)
    res.loc[mon, "max_n1_loading"] = n1.max(axis=0).round(3)
    for j, l in enumerate(mon):
        hit = worst[n1[:, j] > 1, j]
        if len(hit):
            res.at[l, "worst_outage"] = branches.at[outages[np.bincount(hit).argmax()], "line_id"]
    res[res["kind"] == "line"].drop(columns="kind").to_csv(GRID / f"n1_lines_2025{sfx}.csv", index=False)

    lines = res[res["kind"] == "line"]
    print(f"real lines with ≥ {FOUND_H} h overloaded: n-0 at 70 % {(lines['n0_70pct_h'] >= FOUND_H).sum()}, "
          f"n-0 at 100 % {(lines['n0_100pct_h'] >= FOUND_H).sum()}, n-1 at 100 % "
          f"{(lines['n1_overload_h'] >= FOUND_H).sum()}")
    print(lines.sort_values("n1_overload_h", ascending=False).head(20)[
        ["line_id", "voltage", "cluster0", "cluster1", "n0_70pct_h", "n1_overload_h", "max_n1_loading"]]
        .to_string(index=False))

    cmp, elements, subs = compare(branches, over_n1, merged, b)
    cmp.to_csv(GRID / f"n1_vs_bnetza_2023{sfx}.csv", index=False)
    print("\n" + cmp.to_string(index=False))
    print("\nBNetzA hours by verdict (n-1):")
    print(cmp.groupby("verdict")["bnetza_h_2023"].agg(["size", "sum"]).assign(
        share=lambda d: (d["sum"] / d["sum"].sum() * 100).round(0)).to_string())
    plot(res, branches, cmp, elements, subs, sfx)
    print(f"done after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
