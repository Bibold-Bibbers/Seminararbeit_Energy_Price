"""Grid model, dashboard: compact data files for dashboard/index.html (Robin 2026-10-28, see TASK.md).

The dashboard shows, for a chosen setup, day and hour, the line loadings before and after the redispatch, the plants
going up and down (by type), zone or node prices, zonal net positions and the cross-border flows.

Setups: z1 (one zone, today), nodal (one price per node: the one-zone n-1 run, whose redispatched dispatch is the
nodal market dispatch), z2, z3_entsoe, z3_tso, z4_entsoe, z4_tso (zonal flow-based market + redispatch).

Outputs in dashboard/data/ (git-ignored, ~100 MB; rerun to recreate)
- meta.json                    setups, nodes (34 clusters with region names), lines (ends, voltage, rating), plant
                               items (pieces and curtailment sites: name, type, position, node), map geometry (states,
                               zone areas per setup, node areas), neighbouring countries, times
- lines_<setup>_<MM>.bin       Uint8 [hour of month][before/after][line]: loading in % of the rating, the larger of
                               n-0 and after the worst outage (capped at 255)
- lines_n0_<setup>_<MM>.bin    the same with the actual flow only (n-0), for the dashboard switch "After the worst
                               outage" (Lukas 2026-11-11: the n-1 value hid that a line at 120 % may carry only 60 %)
- hour_<setup>_<MM>.json       per hour: prices (per zone or node), zonal net positions, load per node [MW] (the
                               model input: SMARD load per TSO area, shared over the clusters by municipality
                               weights), plant moves ≥ MIN_MW ([item, MW], + = up, − = down / curtailed), and the
                               generation per zone and GROUPS before and after the redispatch ("g": [before, after],
                               each zones × groups [MW]; market dispatch from n1_market_dispatch_*.npz, renewables at
                               their feed-in minus curtailment, pumped storage only when generating)
- flow_<setup>_<MM>.bin        flow direction, bits packed per line (numpy packbits, first line = highest bit)
                               [hour of month][before/after][ceil(lines / 8) bytes]: 1 = from the line's first end
                               (bus0, meta.lines[i][0:2]) to its second end, 0 = the other way (sign of the n-0 flow)
- neighbours_<MM>.json         real day-ahead price per neighbour [€/MWh] (data/processed/grid/neighbour_prices_2025.csv,
                               ENTSO-E A44 via scripts/grid/fetch_neighbour_prices.py; keys = price zones as in
                               COUNTRIES: DK1, DK2, NO2, SE4, the other countries, LU = DE-LU); skipped when missing
- nbcurve_<setup>_<MM>.json    each neighbour's price on its curve in that setup's market [€/MWh] (2026-11-20; the
                               dual of its market bus, network.curve_prices; per price zone; LU = the
                               German price, in zone setups the price of the zone LU connects to). The market never
                               imports from a neighbour whose curve price is above the German (zone) price nor exports
                               to one below it; the map colours the neighbours by it, the real price is shown next to it
- borders_<MM>.json            measured cross-border flows per price zone (+ = import; only the country total is
                               measured: DK split into DK1 / DK2 by tie rating, as the model), shown next to the model's
- borders_model_<setup>_<MM>.json  the model's cross-border flows per price zone (+ = import): since 2026-11-09 every
                               market trades with the neighbours at their real price with the price-gap rule; z1 (also
                               the nodal view) = MAIN_MARKET, zone setups = their zone market (zonal_uc.py cache); LU
                               stays measured
- icflow_<setup>_<MM>.json      every setup (2026-11-23; before only zone setups): MW per cross-border line (meta "ic"
                               order) as the redispatch places it: zone setups with the dynamic split (zonal_uc.py) the
                               market's flow per neighbour zone × German zone on that pair's lines; the one-zone run
                               and the other countries the country total by capacity share (so in one zone the DK1 /
                               DK2 lines need not match the zones' market flows)
- actual_<MM>.json             real day-ahead price DE-LU per hour [€/MWh] (data/raw/wholesale_DE-LU.csv, SMARD /
                               Energy-Charts; 15-min products since Oct 2025 averaged to hours), the same in every setup
- wind_<MM>.bin                ERA5 wind at 100 m for the light background arrows (Lukas 2026-11-06), Uint8
                               [hour of month][speed, direction][cell]: speed in 0.1 m/s, direction the wind blows to
                               (0 = north, clockwise, 256 steps = 360°); cells of the ERA5 cutout row by row from the
                               south-west (meta.json "wind": x0, dx, nx, y0, dy, ny); skipped when the cutout is missing
- meta.json "ic"               the interconnectors (cross-border lines) as the model places the measured flows
                               (full_grid_flows.interconnector_buses): country, German substation, kV, AC/DC, capacity,
                               share of the country's flow, route (neighbour -> German substation), model bus position and
                               the monitored German lines that continue from it. Flow per line and hour = measured country
                               flow × share (computed in the browser); only the country total is measured

Times: CET = UTC+1 all year, no summer time (Lukas 2026-11-06). The model runs in UTC; these files are in CET order:
CET hour j of 2025 = UTC hour j − 1, and <MM> is the CET month. CET 1 Jan 00:00 (= 31 Dec 2024 23:00 UTC) lies before
the model year and is an empty placeholder (hour record with "x": 1, prices null, loadings 0); the last UTC hour
(31 Dec 23:00 UTC = 1 Jan 2026 00:00 CET) is dropped.

Run:  .venv/bin/python scripts/grid/dashboard_data.py   (~1 min, after the n-1 runs of all setups)
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from shapely import wkt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS, read_net  # noqa: E402
from check_bottlenecks import buses as model_buses  # noqa: E402
from city_zones import CONFIGS, REGIONS, STATES, substation_cells, substations  # noqa: E402
from zone_pieces import cluster_of as cluster_of_piece  # noqa: E402
from zone_pieces import piece_zone  # noqa: E402
from full_grid_flows import grid, interconnector_buses, zone_flow_placement  # noqa: E402
from network import measured_by_zone  # noqa: E402
from network import GRID, ROOT, neighbour_zones, read_inputs, real_day_ahead  # noqa: E402
from plant_connections import model_substations  # noqa: E402

OUT = ROOT / "dashboard" / "data"
SFX = "_n1lim120_n1v380"  # main case since 2026-11-05: n-1 on 380 kV, 120 % after an outage (before: _n1v380)
MAIN_MARKET = GRID / "market_uc_nbspread_2025.npz"  # the main run's market (n1_redispatch.uc_market, neighbours spread)
SETUPS = {"z1": "1 zone (today)", "nodal": "Nodal (one price per node)", "z2": "2 zones (ENTSO-E DE2)",
          "z3_entsoe": "3 zones (ENTSO-E DE3)", "z3_tso": "3 zones (TSO areas)", "z4_entsoe": "4 zones (ENTSO-E DE4)",
          "z4_tso": "4 zones (TSO areas)", "z5_entsoe": "5 zones (ENTSO-E DE5)"}  # DE5 added 2026-11-23
MIN_MW = 5.0  # smaller plant moves are not shown
# ties missing in the OSM network (border_flows.MANUAL_TIES): a straight route from the neighbour side to the German
# substation (Kriegers Flak CGS, 2026-12-01: from the Kriegers Flak area to Bentwisch; schematic, not the cable route)
MANUAL_ROUTES = pd.DataFrame({"id": ["kriegers_flak_cgs-DC"], "voltage": [380],
                              "geometry": ["LINESTRING (12.93 55.04, 12.21362576 54.09973224)"]})
# generation mix groups, in the stacking order of the validated categorical palette (dashboard/index.html MIX)
GROUPS = ["Wind", "Gas", "Other renewables", "Solar", "Other conventional", "Pumped storage", "Hard coal", "Lignite"]
CONV_GROUP = {"Lignite": "Lignite", "Coal": "Hard coal", "CCGT": "Gas", "OCGT": "Gas", "Oil": "Other conventional",
              "Other": "Other conventional", "Waste": "Other conventional"}
RE_GROUP = {"wind_onshore": "Wind", "wind_offshore": "Wind", "solar": "Solar", "biomass": "Other renewables",
            "hydro": "Other renewables", "other_renewable": "Other renewables", "pumped_storage": "Pumped storage"}
SIMPLIFY_M = 1500  # map geometry tolerance
# neighbours by price zone (Lukas 2026-11-23: DK1 and DK2 as two areas, Norway and Sweden by bidding zone; Germany
# trades with NO2 and SE4 only): arrow positions just outside the border
COUNTRIES = {"DK1": (9.4, 55.25), "DK2": (12.35, 54.75), "NL": (5.6, 52.4), "BE": (5.3, 50.55), "LU": (5.7, 49.55),
             "FR": (6.9, 48.5), "CH": (8.2, 47.35), "AT": (12.6, 47.4), "CZ": (13.6, 49.9), "PL": (15.5, 52.3),
             "SE4": (13.6, 55.15), "NO2": (7.2, 55.4)}
NORDIC_ZONES = ROOT / "data" / "raw" / "grid" / "bidding_zones_nordic.geojson"  # DK1-2, NO1-5, SE1-4 outlines
# (entsoe-py 1.0.0, MIT, entsoe/geo/geojson, simplified to 0.01°; 2026-11-23)


def country_of(zone: str) -> str:
    return {"DK1": "DK", "DK2": "DK", "NO2": "NO", "SE4": "SE"}.get(zone, zone)
CET = pd.date_range("2025-01-01 00:00", periods=8760, freq="h")  # display time (UTC+1), see the docstring
SRC = np.clip(np.arange(8760) - 1, 0, None)  # CET hour j -> UTC hour j - 1 (j = 0: placeholder, overwritten)


def interconnectors(lines: pd.DataFrame) -> tuple[list, pd.DataFrame]:
    """meta "ic": one entry per cross-border line, placed as in the model (full_grid_flows.interconnector_buses):
    [price zone (DK1 / DK2, NO2, SE4, else the country), German substation, kV, "AC"/"DC", capacity MW, share of the
    zone's capacity, route [[lon, lat], ...]
    from the neighbour to Germany, [lon, lat] of the model bus, indices of the monitored German lines that continue
    from it (at the bus, else up to 3 steps over transformers / unmonitored branches)]."""
    b = model_buses()
    branches, bus_list, merged = grid(b)
    ic = interconnector_buses(b, merged, bus_list)
    bb = b.set_index("bus_id")
    net = pd.concat([read_net("lines.csv").rename(columns={"line_id": "id"})[["id", "voltage", "geometry"]],
                     read_net("links.csv").rename(columns={"link_id": "id"})[["id", "voltage", "geometry"]],
                     MANUAL_ROUTES]).set_index("id")
    subs = model_substations()
    real = subs[subs["osm_name"].notna() & ~subs["bus_id"].str.startswith("virtual")]
    name_of = subs.set_index("bus_id")["osm_name"]

    def name(bus):  # OSM name, else the nearest named substation (virtual border points, junctions)
        n = name_of.get(bus)
        if isinstance(n, str) and not bus.startswith("virtual"):
            return n
        d = np.hypot(real["x"] - bb.at[bus, "x"], real["y"] - bb.at[bus, "y"])
        return f"near {real['osm_name'].iloc[int(np.argmin(d.values))]}"

    monitored = {}
    for i, (a, c) in enumerate(zip(lines["bus0"], lines["bus1"])):
        monitored.setdefault(a, []).append(i)
        monitored.setdefault(c, []).append(i)
    adj = {}
    for a, c in zip(branches["bus0"], branches["bus1"]):
        adj.setdefault(a, set()).add(c)
        adj.setdefault(c, set()).add(a)

    def continuing(bus):
        seen, front = {bus}, [bus]
        for _ in range(4):
            hit = sorted({i for x in front for i in monitored.get(x, [])})
            if hit:
                return hit
            front = [y for x in front for y in adj.get(x, ()) if y not in seen]
            seen.update(front)
        return []

    ic["zone_share"] = ic["capacity_MW"] / ic.groupby("nb_zone")["capacity_MW"].transform("sum")  # within the price zone
    out = []
    for _, r in ic.iterrows():
        geom = wkt.loads(net.at[r["id"], "geometry"]).simplify(0.003)
        pts = list(geom.coords) if geom.geom_type == "LineString" else [p for g in geom.geoms for p in g.coords]
        x, y = bb.at[r["bus"], "x"], bb.at[r["bus"], "y"]
        if np.hypot(pts[0][0] - x, pts[0][1] - y) < np.hypot(pts[-1][0] - x, pts[-1][1] - y):
            pts = pts[::-1]  # neighbour first, German substation last
        out.append([r["nb_zone"], name(r["bus"]), int(net.at[r["id"], "voltage"]),
                    r["kind"], round(float(r["capacity_MW"])), round(float(r["zone_share"]), 4),
                    [[round(p[0], 3), round(p[1], 3)] for p in pts], [round(x, 4), round(y, 4)], continuing(r["bus"])])
    return out, ic


def orient_cw(geom):
    if isinstance(geom, Polygon):
        return orient(geom, sign=-1.0)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([orient(p, sign=-1.0) for p in geom.geoms])
    return geom


def drop_slivers(geom, min_m2: float = 1e6):
    """Remove polygon parts and holes below 1 km² (islets, simplification remnants): d3-geo reads a near-zero ring
    as covering the globe."""
    parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    keep = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= min_m2]) for p in parts
            if p.area >= min_m2]
    return MultiPolygon(keep) if len(keep) > 1 else keep[0]


def geo(gdf: gpd.GeoDataFrame, key: str) -> dict:
    g = gdf[[key, "geometry"]].copy()
    simple = g.to_crs(CRS).geometry.simplify(SIMPLIFY_M)
    simple = gpd.GeoSeries([drop_slivers(x) for x in simple], index=g.index, crs=CRS)
    g["geometry"] = simple.to_crs(4326)
    g["geometry"] = [orient_cw(x) for x in g.geometry]  # d3-geo wants clockwise outer rings (GeoJSON spec: anticlockwise)
    return json.loads(g.to_json(drop_id=True, to_wgs84=True))


def round_geo(obj, nd: int = 3):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, list):
        return [round_geo(x, nd) for x in obj]
    if isinstance(obj, dict):
        return {k: round_geo(v, nd) for k, v in obj.items()}
    return obj


def generation_mix(setup: str, series: pd.DataFrame, pieces: pd.DataFrame, plants: dict, bz: pd.DataFrame,
                   series_p: pd.DataFrame | None = None) -> np.ndarray:
    """[before/after, hour, zone, group] generation [MW]; one zone ('Germany') for z1 and nodal. Zone runs on zone
    pieces (2026-11-23): every block, piece and substation counts in its own zone (a cut cluster in two zones)."""
    gi = {g: i for i, g in enumerate(GROUPS)}
    mk = np.load(run_file(setup, "n1_market_dispatch_2025").with_suffix(".npz"))
    assert len(mk["hour"]) == 8760
    col = "z1" if setup in ("z1", "nodal") else setup
    if col == "z1":
        zones, node_zone, bus_zone = ["Germany"], (lambda name: "Germany"), (lambda bus: "Germany")
    else:
        zones, pz, bzc = sorted(bz[col].unique()), piece_zone(col), bz[col]
        node_zone, bus_zone = (lambda name: pz[name]), (lambda bus: bzc[bus])
    zi = {z: i for i, z in enumerate(zones)}
    x = np.zeros((8760, len(zones), len(GROUPS)))
    for typ, grp in CONV_GROUP.items():  # conventional market dispatch per block (node = cluster or piece)
        sel = mk["block_type"] == typ
        np.add.at(x[:, :, gi[grp]].T, [zi[node_zone(str(c))] for c in mk["block_node"][sel]], mk["p"][:, sel].T)
    src = series if col == "z1" else series_p
    for tech, grp in RE_GROUP.items():  # renewables and pumped storage at their actual feed-in
        if tech in src:
            for node in src[tech].columns:
                x[:, zi[node_zone(node)], gi[grp]] += src[tech][node].values.clip(min=0)
    names, cm = (mk["pieces"], mk["curt_piece"]) if "curt_piece" in mk else (mk["clusters"], mk["curt"])
    for k, tech in enumerate(mk["tech"]):  # minus market curtailment
        for j, node in enumerate(names):
            x[:, zi[node_zone(str(node))], gi[RE_GROUP[str(tech)]]] -= cm[:, j, k]
    after = x.copy()  # plus all redispatch moves (also those below MIN_MW)
    m = pieces[pieces["role"] == "market"].set_index("piece")
    r = pieces[pieces["role"] == "grid_reserve"].set_index("piece")
    # zone of a redispatch piece = zone of its substation (2026-11-25: the piece's cluster column holds the cut
    # cluster's name, e.g. "TenneT_North_4", which has no zone of its own; zones are per substation since 2026-11-23)
    np.add.at(after, (plants["hour"], [zi[bus_zone(str(b))] for b in m.loc[plants["piece"], "bus"]],
                      [gi[CONV_GROUP[t]] for t in m.loc[plants["piece"], "type"]]), plants["up"] - plants["down"])
    np.add.at(after, (plants["r_hour"], [zi[bus_zone(str(b))] for b in r.loc[plants["r_piece"], "bus"]],
                      [gi[CONV_GROUP[t]] for t in r.loc[plants["r_piece"], "type"]]), plants["r_mw"])
    np.add.at(after, (plants["c_hour"], [zi[bus_zone(str(plants["bus"][b]))] for b in plants["c_bus"]],
                      [gi[RE_GROUP[str(plants["tech"][t])]] for t in plants["c_tech"]]), -plants["c_mw"])
    return np.stack([x, after]).clip(min=0)


def run_file(setup: str, kind: str) -> Path:
    base = "z1" if setup in ("z1", "nodal") else setup
    return GRID / f"{kind}{SFX}{'' if base == 'z1' else '_' + base}"


ERA5_WIND = [ROOT / "data" / "raw" / "grid" / "era5" / "de-2025-wind.nc"]  # re_era5_profiles.py input (made for the twin)


def wind_files(month: np.ndarray) -> dict | None:
    """ERA5 100 m wind speed and direction per cell and CET hour (wind_<MM>.bin) and the grid for meta.json."""
    path = next((f for f in ERA5_WIND if f.exists()), None)
    if path is None:
        print("note: ERA5 wind cutout missing (data/raw/grid/era5/de-2025-wind.nc): no wind background")
        return None
    import xarray as xr
    ds = xr.open_dataset(path)
    t = pd.DatetimeIndex(ds["time"].values)
    assert len(t) == 8760 and t[0] == pd.Timestamp("2025-01-01 00:00"), "ERA5 wind: one value per UTC hour of 2025"
    x, y = ds["x"].values, ds["y"].values
    assert (np.diff(x) > 0).all() and (np.diff(y) > 0).all(), "ERA5 grid must run west->east and south->north"
    speed = ds["wnd100m"].transpose("time", "y", "x").values.reshape(8760, -1)[SRC]
    to = ds["wnd_azimuth"].transpose("time", "y", "x").values.reshape(8760, -1)[SRC]  # atlite: 0 = north, clockwise
    sp_b = np.clip(np.round(speed * 10), 0, 255).astype(np.uint8)
    dir_b = (np.round(to / (2 * np.pi) * 256) % 256).astype(np.uint8)
    sp_b[0], dir_b[0] = 0, 0  # CET placeholder hour
    for m in range(1, 13):
        hs = np.where(month == m)[0]
        (OUT / f"wind_{m:02d}.bin").write_bytes(np.stack([sp_b[hs], dir_b[hs]], axis=1).tobytes())
    return dict(x0=round(float(x[0]), 4), dx=round(float(x[1] - x[0]), 4), nx=len(x),
                y0=round(float(y[0]), 4), dy=round(float(y[1] - y[0]), 4), ny=len(y))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clusters = pd.read_csv(GRID / "clusters.csv")
    # zones per substation (2026-11-23): bz = zone of every substation; zc = zone shown for a cluster (the zone of its
    # piece with the most load; a cut cluster lies in two zones, see cut_nodes); series_p = inputs per zone piece
    bz = pd.read_csv(GRID / "zone_configs.csv").set_index("bus_id")[list(CONFIGS)]
    series_p = {s: read_inputs(zones=s)[0] for s in CONFIGS if s != "z1"}
    zc = pd.DataFrame({"z1": "Germany"}, index=clusters["cluster"])
    cut_nodes = {}

    def setup_zones(setup: str) -> list:
        """Zones of a setup, sorted (the order of the zone prices and net positions)."""
        return ["Germany"] if setup in ("z1", "nodal") else sorted(bz[setup].unique())

    for s_, sp in series_p.items():
        pl = sp["load"].sum()
        top = pl.groupby(cluster_of_piece(pl.index)).idxmax()
        zc[s_] = piece_zone(s_)[top.reindex(zc.index).values].values
        cut_nodes[s_] = sorted({c for c in cluster_of_piece(pl.index[pl.index.str.contains("|", regex=False)])})
    buses = pd.read_csv(GRID / "buses_nodes.csv").set_index("bus_id")
    cluster_of = pd.read_csv(GRID / "buses_clusters.csv").set_index("bus_id")["cluster"]

    # lines (monitored, same order in every run)
    lines = pd.read_csv(GRID / f"n1_redispatch_lines_2025{SFX}.csv")
    ld = np.load(GRID / f"n1_line_loading_2025{SFX}.npz")
    assert (ld["line_id"] == lines["line_id"].values).all()
    line_meta = [[round(buses.at[a, "x"], 4), round(buses.at[a, "y"], 4), round(buses.at[b, "x"], 4),
                  round(buses.at[b, "y"], 4), int(v), round(float(s))]
                 for a, b, v, s in zip(lines["bus0"], lines["bus1"], lines["voltage"], lines["s_nom"])]

    # plant items: market and reserve pieces, then curtailment sites (substation × technology)
    pieces = pd.read_csv(GRID / f"n1_plant_pieces_2025{SFX}.csv")  # the run's own table (2026-11-05)
    items, key = [], {}
    for i, r in pieces.iterrows():
        units = r["units"] if isinstance(r["units"], str) and r["units"] else f"small units, {REGIONS[r['cluster']]}"
        name = ("Grid reserve: " if r["role"] == "grid_reserve" else "") + units
        key[(r["role"], int(r["piece"]))] = len(items)
        items.append([name, r["type"], round(r["lon"], 4), round(r["lat"], 4), r["cluster"]])
    plants = {s: np.load(GRID / f"n1_redispatch_plants_2025{SFX}{'' if s == 'z1' else '_' + s}.npz")
              for s in SETUPS if s != "nodal"}
    # each zone run numbers its pieces in its own table, with the blocks of a cut cluster renamed per zone piece
    # ("TenneT_North_4|North CCGT 88.21"); same pieces as one zone, other order (2026-11-25: the dashboard had used the
    # one-zone numbers for every setup). Map each run's (role, piece) to the shared item by (role, block, substation).
    def base_block(b: str) -> str:
        head, _, rest = b.partition(" ")
        return f"{cluster_of_piece([head])[0]} {rest}"

    item_by = {(r["role"], base_block(r["block"]), r["bus"]): key[(r["role"], int(r["piece"]))]
               for _, r in pieces.iterrows()}
    run_pieces = {s: pieces if s == "z1" else pd.read_csv(run_file(s, "n1_plant_pieces_2025").with_suffix(".csv"))
                  for s in plants}
    item_of = {s: {(r["role"], int(r["piece"])): item_by[(r["role"], base_block(r["block"]), r["bus"])]
                   for _, r in t.iterrows()} for s, t in run_pieces.items()}
    tech_name = {"wind_onshore": "Wind onshore", "wind_offshore": "Wind offshore", "solar": "Solar"}
    for d in plants.values():
        for bi, ti in set(zip(d["c_bus"].tolist(), d["c_tech"].tolist())):
            bus, tech = str(d["bus"][bi]), str(d["tech"][ti])
            if ("curtail", bus, tech) not in key:
                cl = cluster_of.get(bus, "")
                key[("curtail", bus, tech)] = len(items)
                items.append([f"{tech_name[tech]} curtailed, {REGIONS.get(cl, '')}", tech,
                              round(buses.at[bus, "x"], 4), round(buses.at[bus, "y"], 4), cl])

    times = pd.date_range("2025-01-01", periods=8760, freq="h")  # UTC
    assert len(times) == 8760 and times[0] == pd.Timestamp("2025-01-01 00:00") and times[-1] == pd.Timestamp("2025-12-31 23:00")
    month = CET.month.values  # files per CET month

    # map geometry
    states = gpd.read_file(STATES / "vg250_lan.gpkg")
    areas = gpd.read_file(GRID / "cluster_areas.gpkg")
    cells = substation_cells(substations())  # zones per substation: zone areas from the substation cells
    zone_geo = {}
    for s in SETUPS:
        col = "z1" if s in ("z1", "nodal") else s
        a = cells.assign(zone=cells["bus_id"].map(bz[col])).dissolve("zone").reset_index()
        zone_geo[s] = geo(a, "zone")
    ic_meta, ic_df = interconnectors(lines)
    meta = dict(
        setups=[{"id": s, "title": t, "zones": setup_zones(s)
                 if s != "nodal" else list(clusters["cluster"])} for s, t in SETUPS.items()],
        zone_of={s: zc[s].to_dict() for s in CONFIGS}, cut_nodes=cut_nodes,
        nodes=[[c, REGIONS[c], round(x, 4), round(y, 4)] for c, x, y in
               zip(clusters["cluster"], clusters["lon"], clusters["lat"])],
        lines=line_meta, line_id=lines["line_id"].tolist(), items=items,
        countries={k: list(v) for k, v in COUNTRIES.items()}, ic=ic_meta,
        start="2025-01-01 00:00 CET", tz="CET (UTC+1, no summer time)", missing=[0],
        hours=len(CET), months=[int((month == m).sum()) for m in range(1, 13)],
        geo=round_geo(dict(states=geo(states, "state"), zones=zone_geo, nodes=geo(areas, "cluster"),
                           nbzones=json.loads(gpd.read_file(NORDIC_ZONES).to_json(drop_id=True)))),
        min_mw=MIN_MW, groups=GROUPS, wind=wind_files(month))
    (OUT / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    # prices
    # every hourly series below is reordered from UTC to CET with [SRC]; CET hour 0 is the placeholder
    # one zone: the main model's market (unit commitment, neighbours on their curves), the same market that sets the
    # border flows and the curve prices; until 2026-11-20 this read the old LP market (market_run_hourly_2025_clusters
    # .csv, mean 87.8, std 14.5 €/MWh), so flows looked as if they ran against the German price
    one_zone = np.asarray(np.load(MAIN_MARKET, allow_pickle=True)["price"], dtype=float)
    assert one_zone.shape == (8760,), "main market cache: one price per hour of 2025"
    one_zone = one_zone[SRC]
    nodal = pd.read_csv(GRID / f"n1_nodal_prices_2025{SFX}.csv").pivot(
        index="time_utc", columns="cluster", values="price_no_slack_EUR_MWh")[clusters["cluster"]].values[SRC]
    zonal = {s: pd.read_csv(GRID / f"zonal_fb_market_2025{SFX}_{s}.csv") for s in CONFIGS if s != "z1"}

    series = read_inputs()[0]
    load = series["load"][clusters["cluster"]].values  # hours × nodes [MW]
    assert load.shape == (8760, len(clusters))
    load = load[SRC]
    actual = real_day_ahead(times).values[SRC]
    country_flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv")
    nbz_share = neighbour_zones()["share"]  # a price zone's share of its country's measured flow (DK1 / DK2 by rating)
    # measured flow per price zone (only the country total is measured: DK split by tie rating, as the model does)
    mzd = measured_by_zone().reset_index(drop=True)  # DK1 / DK2 measured per zone (ENTSO-E) since 2026-11-23
    borders = pd.DataFrame({z: mzd[z] if z in mzd else country_flows[country_of(z)] * float(nbz_share.get(z, 1.0))
                            for z in COUNTRIES})
    model_borders, ic_flows, nb_curve = {}, {}, {}
    icc = pd.read_csv(GRID / "interconnectors_clusters.csv")
    lu_bus = icc[icc["country"] == "LU"].groupby("de_bus")["capacity_MW"].sum().idxmax()  # LU's main tie
    for s in [x for x in SETUPS if x != "nodal"]:  # the nodal view shows the one-zone run's market
        mk = np.load(MAIN_MARKET if s == "z1" else GRID / f"market_uc_nbspread_{s}_2025.npz", allow_pickle=True)
        assert len(mk["exchange"]) == 8760
        # the market's exchange per price zone (+ = import); LU stays measured
        if "nb_exchange" in mk:
            xz = pd.DataFrame(mk["nb_exchange"], columns=mk["nb_zones"])
        elif "exchange_zone" in mk:
            ez = pd.DataFrame(mk["exchange_zone"], columns=mk["zone_links"])
            xz = ez.T.groupby([c.split("|")[0] for c in ez.columns]).sum().T
        else:  # old cache: per country only, split by tie rating
            xc = pd.DataFrame(mk["exchange"], columns=mk["countries"])
            xz = pd.DataFrame({z: xc[country_of(z)] * float(nbz_share.get(z, 1.0)) for z in COUNTRIES if z != "LU"})
        mb = borders.copy()
        mb[list(xz.columns)] = xz.values
        model_borders[s] = mb[list(COUNTRIES)].iloc[SRC]
        if "nb_price" in mk:  # each neighbour's price on its curve (2026-11-20): the price Lukas's rule compares with
            cp = pd.DataFrame(mk["nb_price"], columns=mk["nb_zones"])
            pz = np.asarray(mk["price"], dtype=float)
            if pz.ndim == 2:  # zone setups: LU trades in the zone it connects to
                pz = pz[:, list(mk["zones"]).index(bz.at[lu_bus, s])]
            cp["LU"] = pz  # LU is in the German bidding zone: the German (zone) price
            nb_curve[s] = cp[list(COUNTRIES)].iloc[SRC]
        else:
            print(f"note: {s}: market from before 2026-11-20 (no curve prices), the dashboard shows real prices only")
        # MW per cross-border line as the redispatch places it: zone runs with the dynamic split by neighbour zone ×
        # German zone (zone_flow_placement); the one-zone run (and the other countries) by the country total ×
        # capacity share (full_grid_flows.injections: the market's DK1 / DK2 split is not kept there)
        xc = pd.DataFrame(mk["exchange"], columns=mk["countries"])
        mc = country_flows.copy()
        mc[list(xc.columns)] = xc.values
        flows = mc[ic_df["country"].values].values * ic_df["share"].values
        if "nb_exchange" in mk:  # one zone: each price zone's exchange on its own ties (DK1 / DK2, 2026-11-23)
            nbx = pd.DataFrame(mk["nb_exchange"], columns=mk["nb_zones"])
            zs = ic_df["capacity_MW"] / ic_df.groupby("nb_zone")["capacity_MW"].transform("sum")
            own = ic_df["nb_zone"].isin(nbx.columns).values
            flows[:, own] = nbx[ic_df.loc[own, "nb_zone"]].values * zs[own].values
        if "exchange_zone" in mk:
            zf = pd.DataFrame(mk["exchange_zone"], columns=mk["zone_links"])
            placed = zone_flow_placement(ic_df, zf, bz[s]).values  # zone of each tie's German substation
            dyn = ic_df["nb_zone"].isin({c.split("|")[0] for c in zf.columns}).values
            flows = np.where(dyn, placed, flows)
        ic_flows[s] = flows[SRC]
    borders = borders.iloc[SRC]
    nb_file = GRID / "neighbour_prices_2025.csv"
    nb = pd.read_csv(nb_file) if nb_file.exists() else None
    if nb is not None:
        assert len(nb) == 8760, "neighbour prices: one row per hour of 2025"
        nb = nb.rename(columns={"DE_LU": "LU"}).iloc[SRC]
    else:
        print(f"note: {nb_file} missing (run scripts/grid/fetch_neighbour_prices.py): no neighbour prices")
    first = lambda vals, hs: [None if j == 0 else v for j, v in zip(hs, vals)]  # placeholder hour -> null
    for m in range(1, 13):
        hs = np.where(month == m)[0]
        b = borders.iloc[hs]
        (OUT / f"actual_{m:02d}.json").write_text(json.dumps(first(np.round(actual[hs], 2).tolist(), hs)))
        if nb is not None:
            (OUT / f"neighbours_{m:02d}.json").write_text(json.dumps(
                {c: first(nb[c].iloc[hs].round(1).tolist(), hs) for c in COUNTRIES}, separators=(",", ":")))
        (OUT / f"borders_{m:02d}.json").write_text(json.dumps(
            {c: first(b[c].round(0).astype(int).tolist(), hs) for c in COUNTRIES}, separators=(",", ":")))
        for s, f in ic_flows.items():
            (OUT / f"icflow_{s}_{m:02d}.json").write_text(json.dumps(
                first(np.round(f[hs]).astype(int).tolist(), hs), separators=(",", ":")))
        for s, cp in nb_curve.items():
            (OUT / f"nbcurve_{s}_{m:02d}.json").write_text(json.dumps(
                {c: first(cp[c].iloc[hs].round(1).tolist(), hs) for c in COUNTRIES}, separators=(",", ":")))
        for s, mb in model_borders.items():
            bm = mb.iloc[hs]
            (OUT / f"borders_model_{s}_{m:02d}.json").write_text(json.dumps(
                {c: first(bm[c].round(0).astype(int).tolist(), hs) for c in COUNTRIES}, separators=(",", ":")))

    for s in SETUPS:
        lf = np.load(run_file(s, "n1_line_loading_2025").with_suffix(".npz"))
        before = np.maximum(np.abs(lf["market_n0"]), lf["market_n1"])[SRC]
        after = np.maximum(np.abs(lf["after_n0"]), lf["after_n1"])[SRC]
        before0, after0 = np.abs(lf["market_n0"])[SRC], np.abs(lf["after_n0"])[SRC]  # actual flow only (n-0)
        dir_b, dir_a = (lf["market_n0"] >= 0)[SRC], (lf["after_n0"] >= 0)[SRC]  # flow direction bus0 -> bus1
        before[0], after[0], before0[0], after0[0], dir_b[0], dir_a[0] = 0, 0, 0, 0, False, False  # placeholder hour
        if s == "nodal":  # the nodal market already respects the grid: no redispatch afterwards
            before, before0, dir_b = after, after0, dir_a
        d = plants["z1" if s == "nodal" else s]
        io = item_of["z1" if s == "nodal" else s]
        moves = [pd.DataFrame({"h": d["hour"], "i": [io[("market", int(p))] for p in d["piece"]],
                               "mw": d["up"] - d["down"]}),
                 pd.DataFrame({"h": d["r_hour"], "i": [io[("grid_reserve", int(p))] for p in d["r_piece"]],
                               "mw": d["r_mw"]}),
                 pd.DataFrame({"h": d["c_hour"], "i": [key[("curtail", str(d["bus"][b]), str(d["tech"][t]))]
                                                       for b, t in zip(d["c_bus"], d["c_tech"])], "mw": -d["c_mw"]})]
        mv = pd.concat(moves).groupby(["h", "i"], as_index=False)["mw"].sum()
        mv = mv[mv["mw"].abs() >= MIN_MW]
        mv = mv.assign(h=mv["h"] + 1)  # UTC hour -> CET hour
        mv = mv[mv["h"] < 8760]  # the last UTC hour is 1 Jan 2026 in CET
        by_hour = {h: g for h, g in mv.groupby("h")}
        if s == "z1":
            price = one_zone[:, None]
        elif s == "nodal":
            price = nodal
        else:
            z = zonal[s]
            price = z.pivot(index="time_utc", columns="zone", values="price_EUR_MWh").values[SRC]
            netpos = z.pivot(index="time_utc", columns="zone", values="net_position_MW").values[SRC]
        mix = generation_mix(s, series, run_pieces["z1" if s == "nodal" else s], d, bz, series_p.get(s))[:, SRC]
        zload = None
        if s not in ("z1", "nodal"):  # load per zone, from the pieces (a cut cluster's load in two zones)
            lp = series_p[s]["load"]
            zload = lp.T.groupby(piece_zone(s)[lp.columns].values).sum().T[setup_zones(s)].values[SRC]
        for m in range(1, 13):
            hs = np.where(month == m)[0]
            arr = np.stack([before[hs], after[hs]], axis=1).clip(0, 255).astype(np.uint8)
            (OUT / f"lines_{s}_{m:02d}.bin").write_bytes(arr.tobytes())
            arr0 = np.stack([before0[hs], after0[hs]], axis=1).clip(0, 255).astype(np.uint8)
            (OUT / f"lines_n0_{s}_{m:02d}.bin").write_bytes(arr0.tobytes())
            bits = np.packbits(np.stack([dir_b[hs], dir_a[hs]], axis=1), axis=2)  # hours × 2 × ceil(n / 8)
            (OUT / f"flow_{s}_{m:02d}.bin").write_bytes(bits.tobytes())
            hours = []
            for h in hs:
                if h == 0:  # CET 1 Jan 00:00 = 31 Dec 2024 23:00 UTC: before the model year
                    rec = {"x": 1, "p": [None] * price.shape[1], "l": [0] * load.shape[1], "m": [],
                           "g": np.zeros_like(mix[:, 0]).astype(int).tolist()}
                    if s not in ("z1", "nodal"):
                        rec["n"] = [0] * netpos.shape[1]
                    hours.append(rec)
                    continue
                g = by_hour.get(h)
                rec = {"p": np.round(price[h], 1).tolist(), "l": np.round(load[h]).astype(int).tolist(),
                       "m": [] if g is None else [[int(i), int(round(w))] for i, w in zip(g["i"], g["mw"])]}
                rec["g"] = np.round(mix[:, h]).astype(int).tolist()
                if s not in ("z1", "nodal"):
                    rec["n"] = np.round(netpos[h]).astype(int).tolist()
                    rec["zl"] = np.round(zload[h]).astype(int).tolist()  # load per zone [MW]
                hours.append(rec)
            (OUT / f"hour_{s}_{m:02d}.json").write_text(json.dumps(hours, separators=(",", ":")))
        print(f"{s}: {len(mv):,} plant moves ≥ {MIN_MW:.0f} MW")
    size = sum(f.stat().st_size for f in OUT.iterdir()) / 1e6
    print(f"{len(items):,} plant items, {len(line_meta)} lines; {len(list(OUT.iterdir()))} files, {size:.0f} MB in {OUT}")


if __name__ == "__main__":
    main()
