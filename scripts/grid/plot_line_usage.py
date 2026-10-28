"""Grid model: how much electricity each real line carries over 2025 and how much of its capacity it uses.

Per monitored line (220/380 kV, 1,014 lines) from the hourly loadings of the n-1 run (n1_line_loading_2025*.npz,
flow in % of the rating without an outage, signed bus0 -> bus1; stored as whole percent, so ±0.5 % per hour):
- energy transported = Σ |flow| over the hours [TWh], net energy in the direction bus0 -> bus1
- mean loading = mean |flow| / rating, 95th percentile and maximum; full-load hours = energy / rating
- hours above 70 / 100 % of the rating (n-0, after redispatch) and hours above 100 % before redispatch (n-0 or after
  the worst outage = the bottleneck hours of plot_year_overview.py)
Flows after redispatch = the physical flows; the rating is the thermal rating (s_nom, MVA ≈ MW at cos φ = 1).

Routes (2026-10-28, Lukas: "the same line appears several times"): OpenStreetMap cuts a route into pieces wherever
towers meet or branch, and parallel circuits are separate lines. For the table, lines meeting at a junction (no
substation: unnamed, a number or a line name; any number of lines) form one route, named after the real substations
it ends at (else its regions); its energy and rating are those of its busiest section (parallel circuits summed). The CSV keeps one row per real line
with its route.

Outputs: data/processed/grid/line_usage_2025_<setup>.csv, data/processed/grid/line_routes_2025_<setup>.csv, figures/grid_line_usage_2025_<setup>.pdf (map: width =
energy, colour = mean loading; histogram of the mean loading per voltage level; the 12 lines carrying the most energy)

Run:  .venv/bin/python scripts/grid/plot_line_usage.py [--setup z3_entsoe]   (~5 s, after the n-1 run of that setup)
"""

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import FIG, INK, MUTED  # noqa: E402
from city_zones import REGIONS, STATES  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import grid  # noqa: E402
from network import GRID  # noqa: E402
from plant_connections import model_substations  # noqa: E402
from plot_year_overview import GRIDLINE, LAND, SETUP_TITLE, style, tail  # noqa: E402

BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # sequential blue, validated ordinal steps 250-650
LOAD_BINS = [0.1, 0.2, 0.3, 0.4, 0.5]  # mean loading
LOAD_LABELS = ["< 20 %", "20–30 %", "30–40 %", "40–50 %", "≥ 50 %"]
V380, V220 = "#1c5cab", "#eb6834"


def junction(name) -> bool:
    """A point where line pieces meet, not a substation: no name, a number, or the name of a line."""
    return not isinstance(name, str) or bool(re.match(r"^\d+\b", name)) or bool(re.search(r" - |–|Leitung", name))


def routes(u: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Route per monitored line: lines meeting at a junction (not a substation, any number of lines) form one route;
    a route is named after the real substations it ends at (or its regions)."""
    _, _, merged = grid(buses())
    names = model_substations().assign(bus=lambda d: d["bus_id"].map(lambda x: merged.get(x, x)))\
        .groupby("bus")["osm_name"].first()
    parent = {i: i for i in lines.index}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    at = {}
    for i, (a, b) in lines[["bus0", "bus1"]].iterrows():
        for x in (a, b):
            at.setdefault(x, []).append(i)
    for bus, idx in at.items():
        if junction(names.get(bus)):
            for j in idx[1:]:
                parent[find(j)] = find(idx[0])
    comp = pd.Series({i: find(i) for i in lines.index})

    def label(bus, region):
        n = names.get(bus)
        if not isinstance(n, str) or junction(n):
            return region
        n = re.sub(r"\b(Umspannwerk|UW|Schaltanlage|Umspannanlage|Phasenschieberanlage|Station)\s+", "", n)
        return re.sub(r"\s*\b\d{3}\s?kV\b\s*", " ", n).strip()
    route = {}
    for c, idx in comp.groupby(comp).groups.items():
        real = sorted({x for i in idx for x in lines.loc[i, ["bus0", "bus1"]] if not junction(names.get(x))})
        if real:
            labels = sorted({label(x, "") for x in real})
        else:
            labels = sorted(set(u.loc[idx, "region0"]) | set(u.loc[idx, "region1"]))
        route[c] = " – ".join(labels)
    r = u.assign(component=comp.values)
    r["route"] = r["component"].map(route)
    r["section"] = [tuple(sorted((a, b))) for a, b in zip(lines["bus0"], lines["bus1"])]
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", default="z1", choices=list(SETUP_TITLE))
    setup = ap.parse_args().setup
    sfx = tail(setup)
    lines = pd.read_csv(GRID / f"n1_redispatch_lines_2025{sfx}.csv")
    ld = np.load(GRID / f"n1_line_loading_2025{sfx}.npz")
    assert (ld["line_id"] == lines["line_id"].values).all()
    after = ld["after_n0"].astype(float) / 100  # hours × lines, signed share of the rating
    before = np.maximum(np.abs(ld["market_n0"]), ld["market_n1"]) / 100
    rating = lines["s_nom"].values
    flow = after * rating  # MW
    u = lines[["line_id", "voltage", "s_nom", "cluster0", "cluster1", "bus0", "bus1"]].copy()
    u["region0"], u["region1"] = u["cluster0"].map(REGIONS), u["cluster1"].map(REGIONS)
    u["energy_TWh"] = np.abs(flow).sum(axis=0) / 1e6
    u["net_TWh_bus0_to_bus1"] = flow.sum(axis=0) / 1e6
    u["mean_loading"] = np.abs(after).mean(axis=0)
    u["p95_loading"] = np.quantile(np.abs(after), 0.95, axis=0)
    u["max_loading"] = np.abs(after).max(axis=0)
    u["full_load_h"] = u["energy_TWh"] * 1e6 / rating
    u["h_above_70"] = (np.abs(after) > 0.70).sum(axis=0)
    u["h_above_100"] = (np.abs(after) > 1.01).sum(axis=0)
    u["h_bottleneck_before_redispatch"] = (before > 1.00).sum(axis=0)
    u = routes(u.drop(columns=["bus0", "bus1"]), lines.set_index(u.index)[["bus0", "bus1"]])
    # a route's energy and rating at its busiest section (parallel circuits of one section summed)
    sec = u.groupby(["component", "section"]).agg(route=("route", "first"), voltage=("voltage", "max"),
                                                    energy_TWh=("energy_TWh", "sum"), rating_MVA=("s_nom", "sum"),
                                                    parallel=("line_id", "size"),
                                                    h_bottleneck=("h_bottleneck_before_redispatch", "max"))
    best = sec.reset_index().sort_values("energy_TWh").groupby("component").tail(1).set_index("component")
    best["pieces"] = u.groupby("component").size()
    best["h_bottleneck"] = u.groupby("component")["h_bottleneck_before_redispatch"].max()
    rt = best.drop(columns="section").copy()
    rt["mean_loading"] = rt["energy_TWh"] * 1e6 / (rt["rating_MVA"] * len(after))
    rt = rt.sort_values("energy_TWh", ascending=False).reset_index(drop=True)
    rt.round(4).to_csv(GRID / f"line_routes_2025_{setup}.csv", index=False)
    u.drop(columns=["component", "section"]).round(4).to_csv(GRID / f"line_usage_2025_{setup}.csv", index=False)

    buses = pd.read_csv(GRID / "buses_nodes.csv").set_index("bus_id")
    geom = [LineString([(buses.at[a, "x"], buses.at[a, "y"]), (buses.at[b, "x"], buses.at[b, "y"])])
            for a, b in zip(lines["bus0"], lines["bus1"])]
    g = gpd.GeoDataFrame(u, geometry=geom, crs=4326).to_crs(CRS).sort_values("energy_TWh")
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1.1], hspace=0.35, wspace=0.08)

    ax = fig.add_subplot(gs[:, 0])  # map
    areas.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
    states.boundary.plot(ax=ax, color=MUTED, linewidth=0.4, linestyle=(0, (3, 2)))
    cls = np.digitize(g["mean_loading"], LOAD_BINS[1:])
    width = 0.3 + 3.2 * np.sqrt(g["energy_TWh"] / g["energy_TWh"].max())
    for (_, r), k, w in zip(g.iterrows(), cls, width):
        ax.plot(*r.geometry.xy, color=BLUES[k], lw=w, solid_capstyle="round", zorder=2 + k)
    leg = [Line2D([], [], color=c, lw=3, label=l) for c, l in zip(BLUES, LOAD_LABELS)]
    leg += [Line2D([], [], color=MUTED, lw=0.3 + 3.2 * np.sqrt(t / g["energy_TWh"].max()), label=f"{t:g} TWh")
            for t in (1, 5, 10)]
    ax.legend(handles=leg, loc="upper left", fontsize=8.5, frameon=False, title="mean loading / energy per year",
              title_fontsize=8.5)
    ax.set_axis_off()
    style(ax, "a) Electricity carried per line in 2025", "width = energy (both directions)\ncolour = mean |flow| / "
          "thermal rating, after redispatch")

    ax = fig.add_subplot(gs[0, 1])  # histogram
    bins = np.arange(0, 0.75, 0.05)
    for j, (v, c) in enumerate(((380, V380), (220, V220))):  # side by side within each bin
        x = u.loc[u["voltage"] == v, "mean_loading"].clip(upper=0.7 - 1e-9)
        n, _ = np.histogram(x, bins=bins)
        ax.bar(bins[:-1] + 0.0125 + j * 0.0225, n, width=0.021, color=c, align="edge",
               label=f"{v} kV: {len(x)} lines, median {x.median():.0%}")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], ["0 %", "10 %", "20 %", "30 %", "40 %", "50 %", "60 %",
                                                         "≥ 70 %"])
    ax.set_xlabel("mean loading over the year", fontsize=9, color=MUTED)
    ax.set_ylabel("number of lines", fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRIDLINE, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "b) How much of their capacity the lines use", f"{(u['mean_loading'] < 0.2).sum()} lines below 20 % "
          f"on average, {(u['mean_loading'] >= 0.5).sum()} at 50 % or more")

    ax = fig.add_subplot(gs[1, 1])  # table of the top lines
    ax.set_axis_off()
    top = rt.head(12)
    rows = [[n if len(n) <= 34 else n[:33] + "…", f"{v}", f"{k}", f"{s:,.0f}", f"{e:.1f}", f"{m:.0%}", f"{h:,}"]
            for n, v, k, s, e, m, h in zip(top["route"], top["voltage"], top["parallel"], top["rating_MVA"],
                                           top["energy_TWh"], top["mean_loading"], top["h_bottleneck"])]
    t = ax.table(cellText=rows, colLabels=["route (end substations)", "kV", "lines", "MVA", "TWh", "mean",
                                           "h > 100 %*"], loc="upper left", cellLoc="left", colLoc="left",
                 colWidths=[0.5, 0.06, 0.07, 0.1, 0.07, 0.08, 0.14])
    t.auto_set_font_size(False)
    t.set_fontsize(8.3)
    t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRIDLINE)
        if r == 0:
            cell.set_text_props(color=MUTED)
    style(ax, "c) The 12 routes carrying the most electricity", "pieces of one route and parallel lines combined; "
          "* hours above 100 % before redispatch")

    v = u.groupby("voltage").agg(lines=("line_id", "size"), rating_GW=("s_nom", lambda s: s.sum() / 1e3),
                                 mean_loading=("mean_loading", "mean"))
    fig.suptitle(f"German transmission grid 2025, {SETUP_TITLE[setup]}: line usage (PyPSA model, n-1 on 380 kV)",
                 x=0.01, ha="left", fontsize=14, color=INK, y=1.03)
    fig.text(0.01, 0.01, "Flows from a DC power flow on the model dispatch; ratings from OpenStreetMap / PyPSA-Eur "
             "(10 corrected with TSO data). Mean loading by voltage: " + ", ".join(
                 f"{k} kV {r['mean_loading']:.0%} ({r['lines']:.0f} lines, {r['rating_GW']:,.0f} GW summed rating)"
                 for k, r in v.iterrows()), fontsize=8.5, color=MUTED)
    fig.savefig(FIG / f"grid_line_usage_2025_{setup}.pdf", bbox_inches="tight")
    print(v.round(3).to_string())
    print(f"lines below 20 %: {(u['mean_loading'] < 0.2).sum()}, ≥ 50 %: {(u['mean_loading'] >= 0.5).sum()}")
    print(f"{len(u)} lines in {len(rt)} routes")
    print(top.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
