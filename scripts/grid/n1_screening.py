"""Grid model: n-1 building blocks of the redispatch (n1_redispatch.py) and the bottleneck map.

- Outages: every line whose loss does not split the grid (PTDF of the line on its own transfer < RADIAL). Transformers
  are not taken out. Line outage distribution factors LODF[l, k] = PTDF_l(k) / (1 − PTDF_k(k)), where PTDF_l(k) is the
  flow on l per MW sent from one end of k to the other; flow on l after k fails = f_l + LODF[l, k] f_k (lodf,
  contingencies, screen).
- Curative rule (2026-10-27): for a monitored 220 kV line, outages of 380 kV lines with |LODF| ≥ CURATIVE_LODF = 0.5
  are not counted. Such a weak line parallel to a strong 380 kV line would take a large share of its flow; the TSOs
  relieve it after the outage by switching (curative measure), not by redispatch before it (51 pairs).
- 220 kV loops (2026-10-27, Lukas): 220 kV lines whose market flow without an outage exceeded LOOP_LOADING × rating in
  the screening run are loops parallel to the 380 kV grid that the TSOs operate open; they stay in the grid but are not
  monitored (loop_lines, from the frozen screening output LOOPS_FROM).
- BNetzA 2023 elements (check_bottlenecks.py): hours in which a line on the shortest path between the element's
  substations is overloaded; found when ≥ FOUND_H h (compare), and the map of both (plot).

The screening run itself (phase A, 2026-10-27: n-1 loadings of the old LP market dispatch on the full grid, with the
sensitivities --curative-lodf, --loops, --jao-ratings) was deleted on 2026-12-01 (Lukas; in git at 75f9781b). Its
outputs n1_lines_2025.csv (read by jao_lines.py) and n1_lines_2025_loops_monitored.csv (LOOPS_FROM) stay as frozen
inputs.
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from shapely import wkt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import (FIG, GREY, INK, MUTED, RAMP, WIDTHS, background, draw_bnetza,  # noqa: E402
                               klass, legend, locate, read_elements)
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
    for ext in ("pdf",):
        fig.savefig(FIG / f"{name}{sfx}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
