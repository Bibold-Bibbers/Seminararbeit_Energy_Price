"""Digital twin, step 2: German 220/380 kV network with transformers from PyPSA-Eur, injections from the thesis inputs.

Decided by Lukas 2026-11-03: PyPSA-Eur base network (both voltage levels, transformers, every line, unclustered);
load, wind, PV and small plants only on real substations (A1 rule, exported by export_thesis_inputs.py); line and
transformer limit s_max_pu = 0.7; Gurobi.

Step-2 scope (later steps replace parts):
- abroad (step 4, decided by Lukas 2026-11-03, option B): one node per neighbour zone that sells imports and buys
  exports at its real 2025 day-ahead price (fetch_neighbour_prices.py). Every real cross-border AC line keeps its
  German end and is reconnected to that node, limited at S_MAX_PU of its thermal rating also in the market; the four
  HVDC links (NordLink NO2, Baltic Cable SE4, Kontek DK2, ALEGrO BE) at their full rating, both directions.
  Luxembourg (same price zone as DE) keeps its measured flow. --neighbours fixed = the thesis treatment (all
  measured flows fixed); --neighbours price = flat price (unlimited supply at the real price).
- price curve (default --neighbours curve, decided by Lukas 2026-11-03: step function): per neighbour and hour the
  measured flow is the fixed starting point at the real price; around it STEPS steps of STEP_MW each way, step k
  more import at price + s × (k − 0.5) × STEP_MW / 1000, step k less import at price − s × (k − 0.5) × STEP_MW /
  1000 (s in €/MWh per GW; 40 on every border, set by Lukas). DK: measured flow split by line capacity.
- onshore wind, PV, offshore, biomass, hydro, other RE, pumped storage: actual 2025 feed-in (SMARD) per substation;
  wind/PV may be curtailed at CURTAIL_COST. Step 3 replaces the onshore wind split, step 5 makes pumped storage a store.
- conventional plants: the thesis blocks (EWI/MaStR), each split over the substations of its units ("pieces"), with
  hourly availability, must-run floor and monthly marginal cost. Grid reserve only with --limits. No UC yet (step 5).
- slack at every substation at SHED_COST: "shed" adds, "spill" removes injection. With must-run floors and fixed
  feed-in, some branches cannot be kept ≤ 70 % otherwise (the thesis model uses a line slack for the same reason).

Run (PyPSA-Eur env):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/twin_network.py \
      [--start 2025-01-13 --end 2025-01-20]
Solves (a) market: no line limits, (b) with every line and transformer ≤ 70 %, and prints balance, loadings, times.
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LINE_CORRECTIONS = HERE.parent / "data" / "raw" / "grid" / "line_corrections.csv"
PYPSA_EUR = HERE.parents[1] / "pypsa-eur"
BASE = PYPSA_EUR / "resources" / "twin-test" / "networks" / "base.nc"
THESIS_GRID = HERE.parent / "data" / "processed" / "grid"
STEPS, STEP_MW = 12, 500.0
SLOPE = 40.0  # €/MWh per GW on every border, set by Lukas 2026-11-03 (the RMSE calibration is degenerate: a curve
              # centred on the measured flow always fits best when steepest); sensitivity on s to do
SLOPES = DATA / "border_curve_slopes.csv"   # optional per-country override (country, slope)
ZONE_OF = {("DK", "AC"): "DK1", ("DK", "DC"): "DK2", ("NO", "DC"): "NO2", ("SE", "DC"): "SE4"}  # else = country
S_MAX_PU = 0.7
# Which branches get the limit (decided by Lukas 2026-11-03: a setting, default "all"; decide on the 5 loop lines
# after step 4 with a JAO/OSM check of those lines):
#   all         every line and transformer ≤ S_MAX_PU
#   thesis      as the thesis model: the 5 220 kV loop lines (n1_screening.loop_lines) and transformers unlimited
#   loops_open  the 5 loop lines removed (operated open), everything else limited
MONITORING = ("all", "thesis", "loops_open")
SHED_COST = 10_000.0     # €/MWh, as the thesis model
CURTAIL_COST = 0.0       # €/MWh in this step; the redispatch pricing (EEG compensation) comes in step 6
CURTAILABLE = ["wind_onshore", "wind_offshore", "solar"]
UC_PARAMS = HERE.parent / "data" / "raw" / "grid" / "unit_commitment_params.csv"  # thesis placeholders (Lukas)
UNIT_BUS_FILE = HERE / "unit_bus_overrides.csv"  # documented placement fixes (mastr_id, bus, note, source)
UNIT_BUS: dict[str, str] = (dict(pd.read_csv(UNIT_BUS_FILE)[["mastr_id", "bus"]].values) if UNIT_BUS_FILE.exists()
                            else {})  # mastr_id -> bus; callers may add more (twin_redispatch --unit-bus)
JAO_RATINGS = False  # option B test: JAO ratings on all same-circuit matched lines (set by twin_redispatch --jao-ratings)
LINE_FIX_FILE = HERE / "line_overrides.csv"  # documented twin-only line fixes (line_id, circuits, s_nom_MVA, x_ohm, ...)
LINE_FIX: dict[str, tuple] = ({r.line_id: (r.circuits, r.s_nom_MVA, r.x_ohm) for r in pd.read_csv(LINE_FIX_FILE).itertuples()}
                              if LINE_FIX_FILE.exists() else {})  # callers may add more (twin_redispatch --line-fix)
FIXED_MOVE: dict[tuple[str, str], str] = {}  # (series, from_bus) -> to_bus: placement test (twin_redispatch --move-fixed)
# test A (Lukas 2026-11-05): split a neighbour node into sub-nodes so it is no copper-plate bypass between distant
# German tie points; zone -> {suffix: German end buses}; ties not listed stay on the main node. Only with
# --neighbours measured: the measured flow is split over the sub-nodes by tie capacity (set by twin_redispatch --nb-split)
NB_SPLIT: dict[str, dict[str, list[str]]] = {}
MUSTRUN: dict[int, tuple[pd.DataFrame, pd.Series]] = {}  # id(network) -> (MW floor per hour × block, unit -> block)


def read(name: str, start: str, end: str) -> pd.DataFrame:
    """Hours from start (incl.) to end (excl.), dates as YYYY-MM-DD."""
    df = pd.read_parquet(DATA / name)
    t = df.index.tz_localize(None) if df.index.tz is not None else df.index
    return df[(t >= pd.Timestamp(start)) & (t < pd.Timestamp(end))]


def build(start: str, end: str, limits: bool, monitoring: str = "all", wind: str = "era5",
          neighbours: str = "curve", slope: float | dict | None = None, plants: str = "units",
          uc: bool = True, reserve: bool | None = None) -> pypsa.Network:
    """plants: "units" = every plant unit on its own substation (step 5; UC for the types in UC_PARAMS if uc),
    "blocks" = the thesis blocks split over their units' substations (steps 2-4)."""
    """slope: s for every border (float) or per country (dict); None = SLOPE (40) on every border."""
    """wind: "era5" = onshore wind per substation from wind_era5.py (step 3) if its file exists, "thesis" = thesis split."""
    assert monitoring in MONITORING
    base = pypsa.Network(BASE)
    buses = pd.read_csv(DATA / "buses_thesis.csv")
    load = read("fixed_load_2025.parquet", start, end)
    bus_list = list(load.columns)                     # the 780 connected German substations
    n = pypsa.Network()
    n.set_snapshots(load.index)
    b = base.buses.loc[bus_list]
    n.add("Bus", bus_list, v_nom=b["v_nom"], x=b["x"], y=b["y"], carrier="AC")
    n.buses["real"] = n.buses.index.isin(buses.loc[buses["kind"] == "real", "bus_id"])

    # lines and transformers between German substations, JAO corrections as in the thesis model
    lines = base.lines[base.lines["bus0"].isin(bus_list) & base.lines["bus1"].isin(bus_list)].copy()
    corr = pd.read_csv(LINE_CORRECTIONS).set_index("line_id")
    hit = lines.index.intersection(corr.index)
    lines.loc[hit, "s_nom"] = corr.loc[hit, "s_nom_MVA"]
    lines.loc[hit, "x"] = corr.loc[hit, "x_ohm"]
    lines.loc[hit, "num_parallel"] = corr.loc[hit, "circuits"]
    if JAO_RATINGS:  # option B (Lukas 2026-11-04, test): JAO rating where OSM and JAO agree on the circuits
        j = pd.read_csv(THESIS_GRID / "jao_vs_osm_lines.csv").set_index("line_id")
        j = j[(j["circuits"] == j["jao_circuits"]) & j["jao_rating_MVA"].notna()]
        j = j[~j.index.isin(corr.index) & ~j.index.isin(list(LINE_FIX)) & j.index.isin(lines.index)]
        ok = j["rating_ratio"].between(0.5, 2.0)
        lines.loc[j.index[ok], "s_nom"] = j.loc[ok, "jao_rating_MVA"]
        logging.warning("JAO ratings: %d lines set (%d higher, %d lower), %d skipped (ratio outside 0.5-2)", ok.sum(),
                        (j.loc[ok, "rating_ratio"] > 1).sum(), (j.loc[ok, "rating_ratio"] < 1).sum(), (~ok).sum())
    if LINE_FIX:  # twin-only line fixes / tests: line_id -> (circuits, s_nom_MVA, x_ohm)
        for lid, (c, sn, x) in LINE_FIX.items():
            lines.loc[lid, ["num_parallel", "s_nom", "x"]] = [c, sn, x]
    trafos = base.transformers[base.transformers["bus0"].isin(bus_list) & base.transformers["bus1"].isin(bus_list)]
    loops = set(pd.read_csv(DATA / "loop_lines_thesis.csv")["line_id"])
    if monitoring == "loops_open":
        lines = lines[~lines.index.isin(loops)]
    smax = S_MAX_PU if limits else 1e4  # (a) market: limits off
    smax_line = pd.Series(smax, index=lines.index)
    if monitoring == "thesis":
        smax_line[smax_line.index.isin(loops)] = 1e4
    smax_trafo = 1e4 if monitoring == "thesis" else smax
    n.add("Line", lines.index, bus0=lines["bus0"], bus1=lines["bus1"], x=lines["x"], r=lines["r"],
          s_nom=lines["s_nom"], s_max_pu=smax_line, length=lines["length"], num_parallel=lines["num_parallel"],
          carrier="AC")
    n.add("Transformer", trafos.index, bus0=trafos["bus0"], bus1=trafos["bus1"], x=trafos["x"], r=trafos["r"],
          s_nom=trafos["s_nom"], s_max_pu=smax_trafo, model=trafos["model"])
    logging.info("%d JAO line corrections applied", len(hit))

    # load and fixed exchange
    nz = load.columns[load.sum() > 0]
    n.add("Load", nz, suffix=" load", bus=nz, p_set=load[nz])
    if neighbours == "fixed":
        border = read("fixed_border_2025.parquet", start, end)
        bz = border.columns[border.abs().sum() > 0]
        n.add("Load", bz, suffix=" border", bus=bz, p_set=-border[bz])  # import = negative load
    else:
        add_neighbours(n, base, bus_list, curve=neighbours in ("curve", "measured"), slope=slope,
                       steps=neighbours != "measured")
    n.add("Generator", bus_list, suffix=" shed", bus=bus_list, p_nom=1e4, marginal_cost=SHED_COST, carrier="shed")
    n.add("Generator", bus_list, suffix=" spill", bus=bus_list, p_nom=1e4, p_min_pu=-1, p_max_pu=0,
          marginal_cost=-SHED_COST, carrier="spill")

    # renewables and pumped storage at their actual feed-in
    for s in ["wind_onshore", "wind_offshore", "solar", "biomass", "hydro", "other_renewable", "pumped_storage"]:
        f = DATA / f"fixed_{s}_2025.parquet"
        if s == "wind_onshore" and wind == "era5" and (DATA / "fixed_wind_onshore_era5_2025.parquet").exists():
            f = DATA / "fixed_wind_onshore_era5_2025.parquet"
        if not f.exists():
            continue
        x = read(f.name, start, end)
        for (series, src), dst in FIXED_MOVE.items():
            if series == s and src in x.columns:
                x[dst] = (x[dst] if dst in x.columns else 0.0) + x[src]
                x[src] = 0.0
        x = x.loc[:, x.abs().sum() > 0]
        if s == "pumped_storage":  # net feed-in can be negative (pumping): fixed until step 5
            n.add("Load", x.columns, suffix=f" {s}", bus=x.columns, p_set=-x)
            continue
        p_nom = x.max().clip(lower=1e-3)
        pu = (x / p_nom).clip(0, 1)
        n.add("Generator", x.columns, suffix=f" {s}", bus=x.columns, p_nom=p_nom, p_max_pu=pu,
              p_min_pu=0.0 if s in CURTAILABLE else pu, marginal_cost=CURTAIL_COST, carrier=s)

    # conventional plants
    blocks = pd.read_csv(DATA / "blocks_2025.csv", index_col="block")
    shares = pd.read_csv(DATA / "block_bus_shares.csv")
    shares = shares[shares["bus"].isin(bus_list)]
    pmax, pmin, cost = (read(f"block_{a}_2025.parquet", start, end) for a in ("p_max_pu", "p_min_pu", "marginal_cost"))
    r_cost = read("block_reserve_cost_2025.parquet", start, end)
    roles = ["market", "grid_reserve"] if (limits if reserve is None else reserve) else ["market"]  # reserve: default
    # = with limits (redispatch); the nodal market of twin_zones.py has limits but no reserve
    pieces = shares[shares["block"].map(blocks["role"]).isin(roles)].reset_index(drop=True)
    pieces["p_nom"] = pieces["share"] * pieces["block"].map(blocks["p_nom_MW"])
    if plants == "units":
        pieces = add_units(n, blocks, pieces, pmax, pmin, cost, r_cost, roles, uc, bus_list)
    add_block_pieces(n, blocks, pieces, pmax, pmin, cost, r_cost)
    return n


def add_block_pieces(n, blocks, pieces, pmax, pmin, cost, r_cost) -> None:
    """One continuous generator per block piece (block × substation), with the block's hourly bounds and cost."""
    if pieces.empty:
        return
    names = pieces["block"] + " @ " + pieces["bus"]
    blk = pieces["block"].values
    is_res = blocks.loc[blk, "role"].values == "grid_reserve"
    mc = pd.DataFrame({nm: (r_cost[bk] if res else cost[bk]).values for nm, bk, res in zip(names, blk, is_res)},
                      index=n.snapshots)
    pu_max = pd.DataFrame({nm: (1.0 if res else pmax[bk].values) for nm, bk, res in zip(names, blk, is_res)},
                          index=n.snapshots)
    pu_min = pd.DataFrame({nm: (0.0 if res else pmin[bk].values) for nm, bk, res in zip(names, blk, is_res)},
                          index=n.snapshots)
    n.add("Generator", names.values, bus=pieces["bus"].values, p_nom=pieces["p_nom"].values,
          p_max_pu=pu_max, p_min_pu=pu_min, marginal_cost=mc, carrier=blocks.loc[blk, "type"].values)
    n.generators.loc[names.values, "block"] = blk


def add_units(n, blocks, pieces, pmax, pmin, cost, r_cost, roles, uc, bus_list) -> pd.DataFrame:
    """Every plant unit as its own generator (decided by Lukas 2026-11-03: UC for every single unit). Units of a type
    with UC parameters are committable (min load, min up/down time, start-up cost); the other types stay continuous.
    The block's must-run floor becomes a sum rule over its units (mustrun_rule). Returns the block pieces still
    needed: the aggregates of < 10 MW plants (block capacity not covered by units), continuous as before."""
    units = pd.read_csv(DATA / "units_2025.csv")
    units = units[units["role"].isin(roles)]
    if UNIT_BUS:  # placement test / override: MaStR unit id -> substation (set by the caller, e.g. --unit-bus)
        units = units.assign(bus=units["mastr_id"].map(UNIT_BUS).fillna(units["bus"]))
    assert units["bus"].isin(bus_list).all(), "unit substation not in the grid"
    par = pd.read_csv(UC_PARAMS, index_col="type")
    names = "unit " + units["unit"].astype(str) + " " + units["type"]
    blk = units["block"].values
    res = units["role"].values == "grid_reserve"
    mc = pd.DataFrame({nm: (r_cost[b] if r else cost[b]).values for nm, b, r in zip(names, blk, res)},
                      index=n.snapshots)
    pu_max = pd.DataFrame({nm: (1.0 if r else pmax[b].values) for nm, b, r in zip(names, blk, res)},
                          index=n.snapshots)
    com = uc & units["type"].isin(par.index).values & ~res
    t = units["type"].where(com)
    n.add("Generator", names.values, bus=units["bus"].values, p_nom=units["p_nom_MW"].values, p_max_pu=pu_max,
          marginal_cost=mc, carrier=units["type"].values, committable=com,
          p_min_pu=t.map(par["min_load_pu"]).fillna(0.0).values,
          min_up_time=t.map(par["min_up_h"]).fillna(0).astype(int).values,
          min_down_time=t.map(par["min_down_h"]).fillna(0).astype(int).values,
          start_up_cost=(t.map(par["start_up_cost_EUR_per_MW"]).fillna(0.0) * units["p_nom_MW"]).values)
    n.generators.loc[names.values, "block"] = blk

    # must-run floor of each block as a sum over its units (market units only; reserve has no floor)
    mk = ~res
    unit_block = pd.Series(blk[mk], index=names.values[mk])
    cap = units.loc[mk].groupby("block")["p_nom_MW"].sum()
    floor = pmin[cap.index].mul(cap, axis=1)
    floor = floor.loc[:, floor.max() > 1e-6]
    floor.index = n.snapshots
    MUSTRUN[id(n)] = (floor, unit_block[unit_block.isin(floor.columns)])

    # what the units do not cover: the aggregates of < 10 MW plants, spread as before
    covered = units.groupby("block")["p_nom_MW"].sum()
    rest = (blocks["p_nom_MW"] - covered.reindex(blocks.index, fill_value=0)).clip(lower=0)
    out = pieces[pieces["block"].map(rest) > 1.0].copy()
    out["p_nom"] = out["share"] * out["block"].map(rest)
    logging.warning("%d units (%d committable, %.1f GW), %d aggregate pieces (%.1f GW)", len(units), com.sum(),
                    units.loc[com, "p_nom_MW"].sum() / 1e3, len(out), out["p_nom"].sum() / 1e3)
    return out


def mustrun_rule(n: pypsa.Network, snapshots) -> None:
    """extra_functionality: Σ output of a block's units ≥ the block's must-run floor (CHP sum rule)."""
    if id(n) not in MUSTRUN:
        return
    floor, unit_block = MUSTRUN[id(n)]
    p = n.model["Generator-p"].sel(name=list(unit_block.index), snapshot=snapshots)
    grp = xr.DataArray(unit_block.values, coords={"name": list(unit_block.index)}, dims="name", name="block")
    lhs = p.groupby(grp).sum()
    rhs = xr.DataArray(floor.loc[snapshots].values, dims=("snapshot", "block"),
                       coords={"snapshot": snapshots, "block": floor.columns})
    n.model.add_constraints(lhs >= rhs, name="Block-mustrun")


def slopes(slope: float | dict | None) -> dict:
    if isinstance(slope, dict):
        return slope
    if slope is not None:
        return dict.fromkeys(["AT", "BE", "CH", "CZ", "DK", "FR", "NL", "NO", "PL", "SE"], float(slope))
    return slopes(SLOPE)


def add_neighbours(n: pypsa.Network, base: pypsa.Network, bus_list: list[str], curve: bool = True,
                   slope: float | dict | None = None, steps: bool = True) -> None:
    """Option B: one priced node per neighbour zone, real cross-border lines and HVDC links; LU fixed.
    steps=False (--neighbours measured, Lukas 2026-11-05): the node injects exactly the measured flow, which then
    splits physically over the zone's lines (instead of the capacity split of --neighbours fixed)."""
    ic = pd.read_csv(THESIS_GRID / "interconnectors_DE.csv")
    ic["zone"] = [ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    tb = pd.read_csv(DATA / "buses_thesis.csv")
    merged = dict(zip(tb.loc[tb["merged_to"].notna(), "bus_id"], tb.loc[tb["merged_to"].notna(), "merged_to"]))
    ic["de_bus"] = ic["de_bus"].map(lambda x: merged.get(x, x))  # isolated German end -> nearest connected (thesis)
    snaps = n.snapshots.tz_localize(None) if n.snapshots.tz is not None else n.snapshots
    prices = pd.read_csv(DATA / "neighbour_prices_2025.csv", index_col="time_utc", parse_dates=True).reindex(snaps)
    assert prices.notna().all().all(), "neighbour prices missing for some hours"
    prices.index = n.snapshots

    # Luxembourg: measured flow, split over its lines by capacity (as full_grid_flows.injections)
    flows = pd.read_csv(THESIS_GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=True)
    # measured mode (Lukas 2026-11-05, option A): LU gets its own node like every neighbour (physical split over its
    # ties); the capacity split put ¼ of the LU export on the Quint – Heisdorf line (Trier), a redispatch driver
    lu = ic[ic["zone"] == "LU"]
    if steps:
        for bus, cap in lu.groupby("de_bus")["capacity_MW"].sum().items():
            n.add("Load", f"{bus} border LU", bus=bus,
                  p_set=-flows["LU"].reindex(snaps).values * cap / lu["capacity_MW"].sum())

    for zone, g in ic[(ic["zone"] != "LU") | (not steps)].groupby("zone"):
        node = f"NB {zone}"
        ac = base.lines.loc[g.loc[g["kind"] == "AC", "id"]]
        foreign = [b1 if base.buses.at[b0, "country"] == "DE" else b0 for b0, b1 in zip(ac["bus0"], ac["bus1"])]
        far = base.buses.loc[foreign] if foreign else base.buses.loc[[]]
        xy = far[["x", "y"]].mean() if len(far) else base.buses.loc[g["de_bus"], ["x", "y"]].mean()
        n.add("Bus", node, v_nom=380.0, x=xy["x"], y=xy["y"], carrier="AC", country=zone)
        split = NB_SPLIT.get(zone, {})
        assert not (split and steps), "NB_SPLIT only with --neighbours measured"
        sub_of = {b: f"{node}-{sfx}" for sfx, bl in split.items() for b in bl}
        for sn in set(sub_of.values()):
            n.add("Bus", sn, v_nom=380.0, x=xy["x"], y=xy["y"], carrier="AC", country=zone)
        tie_cap: dict[str, float] = {}
        for (lid, r), fb in zip(ac.iterrows(), foreign):
            de = merged.get(r["bus1"] if r["bus0"] == fb else r["bus0"], r["bus1"] if r["bus0"] == fb else r["bus0"])
            nd = sub_of.get(de, node)
            tie_cap[nd] = tie_cap.get(nd, 0.0) + r["s_nom"]
            b0, b1 = (nd, de) if r["bus0"] == fb else (de, nd)
            assert {b0, b1} - {nd} <= set(bus_list), f"{lid}: German end not in the grid"
            n.add("Line", lid, bus0=b0, bus1=b1, x=r["x"], r=r["r"], s_nom=r["s_nom"], s_max_pu=S_MAX_PU if steps else 1e4,  # measured: exchange fixed, no limit (as fixed)
                  length=r["length"], num_parallel=r["num_parallel"], carrier="AC")
        for _, r in g[g["kind"] == "DC"].iterrows():
            n.add("Link", r["id"], bus0=r["de_bus"], bus1=node, p_nom=r["capacity_MW"], p_min_pu=-1.0, carrier="DC")
        if not curve:  # flat: unlimited at the real price
            n.add("Generator", f"{node} import", bus=node, p_nom=1e5, marginal_cost=prices[zone], carrier="import")
            n.add("Generator", f"{node} export", bus=node, p_nom=1e5, p_min_pu=-1.0, p_max_pu=0.0,
                  marginal_cost=prices[zone], carrier="export")
            continue
        country = zone[:2]
        share = 1.0
        if country == "DK":  # measured flow only for DK as a whole: split by line capacity
            dk = ic[ic["country"] == "DK"]
            share = dk.loc[dk["zone"] == zone, "capacity_MW"].sum() / dk["capacity_MW"].sum()
        real = flows[country].reindex(snaps).values * share
        if split:  # measured flow split over the sub-nodes by tie capacity
            tot = sum(tie_cap.values())
            for nd, c in tie_cap.items():
                n.add("Load", f"{nd} measured", bus=nd, p_set=-real * c / tot)
            continue
        n.add("Load", f"{node} measured", bus=node, p_set=-real)  # measured import = fixed injection
        if not steps:
            # measured flow can exceed the HVDC rating by a few MW (BE 1,002 / 1,000, NO2 1,404 / 1,400, SE4 617 / 600
            # in Jan 2025): only-DC zones get at least the measured peak, else the fixed exchange is infeasible
            lk = n.links.index[n.links["bus1"] == node]
            if len(lk) and not (g["kind"] == "AC").any():
                need = np.abs(real).max()
                cap = n.links.loc[lk, "p_nom"]
                n.links.loc[lk, "p_nom"] = cap * max(1.0, need / cap.sum())
            continue
        s_zone = slopes(slope)[country]
        for k in range(1, STEPS + 1):
            d = s_zone * (k - 0.5) * STEP_MW / 1000
            n.add("Generator", f"{node} up{k}", bus=node, p_nom=STEP_MW, marginal_cost=prices[zone] + d,
                  carrier="nb_step")
            n.add("Generator", f"{node} down{k}", bus=node, p_nom=STEP_MW, p_min_pu=-1.0, p_max_pu=0.0,
                  marginal_cost=prices[zone] - d, carrier="nb_step")


def net_import(n: pypsa.Network) -> pd.DataFrame:
    """Hourly net import per country [MW] = everything the neighbour nodes inject (DK = DK1 + DK2)."""
    gen = n.generators[n.generators.bus.str.startswith("NB ")]
    load = n.loads[n.loads.bus.str.startswith("NB ")]
    g = n.generators_t.p[gen.index].T.groupby(gen["bus"].str[3:5]).sum().T
    lo = n.loads_t.p[load.index].T.groupby(load["bus"].str[3:5]).sum().T if len(load) else 0 * g
    return g.sub(lo, fill_value=0)


def neighbour_check(n: pypsa.Network, label: str) -> None:
    """Model net import per country vs. the measured flows (DK = DK1 + DK2)."""
    if not n.buses.index.str.startswith("NB ").any():
        return
    net = net_import(n)
    snaps = n.snapshots.tz_localize(None) if n.snapshots.tz is not None else n.snapshots
    real = pd.read_csv(THESIS_GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=True)\
        .reindex(snaps)
    rows = []
    for c in net.columns:
        m, r = net[c].values, real[c].values
        rows.append(dict(country=c, model_GWh=m.sum() / 1e3, real_GWh=r.sum() / 1e3,
                         corr=pd.Series(m).corr(pd.Series(r)), rmse_MW=float(np.sqrt(np.mean((m - r) ** 2))),
                         model_max_MW=m.max(), model_min_MW=m.min(),
                         real_max_MW=r.max(), real_min_MW=r.min()))
    df = pd.DataFrame(rows).round(2)
    print(f"[{label}] net import per country (positive = import), model vs. measured:\n" + df.to_string(index=False))
    print(f"[{label}] total net import model {net.values.sum() / 1e3:,.0f} GWh, measured "
          f"{real[net.columns].values.sum() / 1e3:,.0f} GWh (+ LU fixed)")


def report(n: pypsa.Network, label: str, seconds: float) -> None:
    g = n.generators_t.p
    shed = g.loc[:, n.generators.carrier == "shed"].sum().sum()
    spill = -g.loc[:, n.generators.carrier == "spill"].sum().sum()
    re = n.generators.index[n.generators.carrier.isin(CURTAILABLE)]
    curt = (n.get_switchable_as_dense("Generator", "p_max_pu")[re] * n.generators.p_nom[re] - g[re]).sum().sum()
    inj = g.sum(axis=1) - n.loads_t.p.sum(axis=1)
    load_pu = pd.concat([n.lines_t.p0.abs() / n.lines.s_nom, n.transformers_t.p0.abs() / n.transformers.s_nom], axis=1)
    lines_with_flow = (load_pu.max() > 1e-6).sum()
    print(f"[{label}] solved in {seconds:.0f} s, objective {n.objective / 1e6:,.1f} m€; balance max |gen − load| "
          f"{inj.abs().max():.3f} MW; shed {shed / 1e3:,.1f} GWh, spill {spill / 1e3:,.1f} GWh; curtailed {curt / 1e3:,.1f} GWh")
    print(f"[{label}] branches with flow {lines_with_flow} of {load_pu.shape[1]}; loading mean "
          f"{load_pu.values.mean():.0%}, max {load_pu.values.max():.0%}; branch-hours above 70 % "
          f"{(load_pu > S_MAX_PU + 1e-4).sum().sum():,}, branches ever above 70 % {(load_pu > S_MAX_PU + 1e-4).any().sum()}")
    if "marginal_price" in n.buses_t and not n.buses_t.marginal_price.empty:
        p = n.buses_t.marginal_price
        print(f"[{label}] price mean {p.values.mean():.1f} €/MWh, spread across substations (mean hourly max − min) "
              f"{(p.max(axis=1) - p.min(axis=1)).mean():.1f} €/MWh")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-13")
    ap.add_argument("--end", default="2025-01-20")
    ap.add_argument("--monitoring", choices=MONITORING, default="all")
    ap.add_argument("--wind", choices=["era5", "thesis"], default="era5")
    ap.add_argument("--neighbours", choices=["curve", "price", "fixed", "measured"], default="curve")
    ap.add_argument("--slope", type=float, help="s for every border [€/MWh per GW]; default: calibrated file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for label, limits in (("a: market, no line limits", False), ("b: every branch ≤ 70 %", True)):
        t0 = time.time()
        n = build(args.start, args.end, limits, args.monitoring, args.wind, args.neighbours, args.slope)
        t1 = time.time()
        print(f"[{label}] built in {t1 - t0:.0f} s: {len(n.buses)} buses ({n.buses.real.sum()} real), "
              f"{len(n.lines)} lines, {len(n.transformers)} transformers, {len(n.generators)} generators, "
              f"{len(n.snapshots)} hours")
        status, cond = n.optimize(solver_name="gurobi", solver_options={"OutputFlag": 0, "Threads": 4})
        if status != "ok":
            raise SystemExit(f"[{label}] solver: {status} / {cond}")
        report(n, label, time.time() - t1)
        neighbour_check(n, label)


if __name__ == "__main__":
    main()
