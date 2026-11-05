"""Digital twin, step 6a: one-zone market with unit commitment, then redispatch on the full grid.

Decided by Lukas 2026-11-04:
- market: as uc_market_test.py (one zone: German lines and transformers unlimited, cross-border lines at 70 %; UC per
  unit, rolling 1 week + 1 day; price by fix-and-resolve). Its hourly output per generator is the fixed starting
  point of the redispatch.
- redispatch: LP on the same grid with every line and transformer ≤ 70 %. Per generator an "up" and a "down"
  generator around the market output (output = market + up − down), so the result reads directly as redispatch:
    committable units (lignite, coal, CCGT): on in the market -> up to availability, down to min load; off -> stay
      off ... changed 2026-11-04 (A, Lukas): units off may start, 0 .. availability without min load, ranked at
      max(cost, market price) (--keep-off = old rule; the full MILP redispatch is a later step)
    other conventional (OCGT, oil, other, waste, < 10 MW aggregates): 0 .. availability (they can start), the
      block must-run floor (CHP sum rule) is kept on market + up − down
    wind/PV: down = curtailment, up = undo curtailment of the market (cost 0)
    grid reserve: up only (not in the market), ranked at max(real cost, market price) (C, Lukas 2026-11-04;
      replaced the thesis markup of +200 €/MWh, which made it the last resort: real TSOs used it for ~40 % of the
      up-moves in the test week), real cost in the report
    countertrading DK1/DK2/NO2 at the neighbour's day-ahead price, per border, direction and hour at most the real
      2025 countertrading of that hour (Netztransparenz; option B, Lukas 2026-11-04: the model overused it ~3× and
      in the wrong direction with only the yearly maxima), capped at the config.yaml maxima
    neighbour price steps and HVDC links: fixed at the market result
- curtailment ranking, two variants on the same market:
    paid = 46 €/MWh, the average compensation paid 2025 (BNetzA 433 m€ / 9,379 GWh; thesis value)
    calc = the TSOs' calculatory price for renewables (Redispatch 2.0, netztransparenz.de "Kalkulatorische Preise",
           data/raw/grid/redispatch_calculatory_prices.csv): 325.8 €/MWh until 2025-09-30, 942.8 from 2025-10-01
  The ranking price only decides what is moved; costs are always reported with 46 €/MWh for curtailment.

Outputs (pypsa_twin/data/results/, git-ignored): rd_summary_<start>_<end>.csv (one row per variant),
rd_<variant>_<start>_<end>.parquet (hourly up/down per generator, MW; down negative).

Run (PyPSA-Eur env, ~4 min for the test week):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/twin_redispatch.py \
      [--start 2025-01-13 --end 2025-01-20] [--variants paid calc]
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import twin_network
from twin_network import CURTAILABLE, DATA, MONITORING, MUSTRUN, S_MAX_PU, build, mustrun_rule
from uc_market_test import fix_and_resolve, initial_state, rolling

HERE = Path(__file__).resolve().parent
CALC = HERE.parent / "data" / "raw" / "grid" / "redispatch_calculatory_prices.csv"
NTP = HERE.parent / "data" / "raw" / "grid" / "netztransparenz_redispatch_2025.csv"  # fetch_redispatch_ntp.py
OUT = DATA / "results"
PAID = 46.0             # €/MWh, compensation per MWh curtailed 2025 (BNetzA), as the thesis model
LP = {"OutputFlag": 0, "Threads": 4}
RESERVE_MARKUP = 200.0  # €/MWh, objective only, thesis rule (redispatch.py); --reserve-rank markup
UP_EPS = 0.1            # €/MWh on every up move, objective only: stops zero-cost up + down of the same unit
VARIANTS = ("paid", "calc")


def naive(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_localize(None) if idx.tz is not None else idx


def curtail_rank(snapshots: pd.DatetimeIndex, variant: str) -> pd.Series:
    """€/MWh per hour at which curtailment enters the objective."""
    if variant == "paid":
        return pd.Series(PAID, index=snapshots)
    return calc_price(snapshots, "price_re")


def calc_price(snapshots: pd.DatetimeIndex, column: str) -> pd.Series:
    """TSOs' calculatory price valid in each hour (column of redispatch_calculatory_prices.csv)."""
    c = pd.read_csv(CALC, parse_dates=["valid_from"]).sort_values("valid_from")
    i = np.searchsorted(c["valid_from"].values, naive(snapshots).values, side="right") - 1
    assert (i >= 0).all(), "no calculatory price for some hours"
    return pd.Series(c[column].values[i], index=snapshots)


def real_countertrade(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    """Real current-related countertrading 2025 per hour [MW], columns (zone, export|import) (Lukas 2026-11-04,
    option B: the model may use at most this per border, direction and hour). Netztransparenz measures with reason
    "Strombedingter Countertrade DE-<zone>"; "Wirkleistungseinspeisung erhöhen" = TSO buys in DE and sells abroad =
    export, "reduzieren" = import. Energy / duration spread evenly over each measure's interval (15-min grid; the
    published mean power is the mean over the active quarter-hours only and gives 1.2× the reported energy for DK1),
    summed over overlapping measures, averaged to hours (UTC)."""
    d = pd.read_csv(NTP, sep=";", decimal=",")
    d = d[d["GRUND_DER_MASSNAHME"].str.startswith("Strombedingter Countertrade DE-")]
    assert (d["ZEITZONE_VON"] == "UTC").all() and (d["ZEITZONE_BIS"] == "UTC").all()
    a = pd.to_datetime(d["BEGINN_DATUM"] + " " + d["BEGINN_UHRZEIT"], format="%d.%m.%Y %H:%M")
    b = pd.to_datetime(d["ENDE_DATUM"] + " " + d["ENDE_UHRZEIT"], format="%d.%m.%Y %H:%M")
    zone = d["GRUND_DER_MASSNAHME"].str.removeprefix("Strombedingter Countertrade DE-")
    way = d["RICHTUNG"].map({"Wirkleistungseinspeisung erhöhen": "export", "Wirkleistungseinspeisung reduzieren": "import"})
    t = naive(snapshots)
    q = pd.date_range(t[0], t[-1] + pd.Timedelta(minutes=45), freq="15min")
    out = {}
    for key in set(zip(zone, way)):
        sel = (zone == key[0]).values & (way == key[1]).values
        mw = np.zeros(len(q))
        for s0, s1, e in zip(a[sel], b[sel], d.loc[sel, "GESAMTE_ARBEIT_MWH"]):
            mw[(q >= s0) & (q < s1)] += e / ((s1 - s0).total_seconds() / 3600)
        out[key] = pd.Series(mw, index=q).resample("1h").mean().reindex(t).fillna(0.0).set_axis(snapshots)
    return pd.DataFrame(out)


def border_buses(zone: str) -> pd.Series:
    """German end buses of a neighbour zone's interconnectors -> share of the zone's capacity (as add_neighbours)."""
    ic = pd.read_csv(twin_network.THESIS_GRID / "interconnectors_DE.csv")
    ic["zone"] = [twin_network.ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    tb = pd.read_csv(DATA / "buses_thesis.csv")
    merged = dict(zip(tb.loc[tb["merged_to"].notna(), "bus_id"], tb.loc[tb["merged_to"].notna(), "merged_to"]))
    g = ic[ic["zone"] == zone].assign(de_bus=lambda d: d["de_bus"].map(lambda x: merged.get(x, x)))
    assert len(g), f"no interconnector for {zone}"
    cap = g.groupby("de_bus")["capacity_MW"].sum()
    return cap / cap.sum()


def loading(n) -> pd.DataFrame:
    return pd.concat([n.lines_t.p0.abs() / n.lines.s_nom, n.transformers_t.p0.abs() / n.transformers.s_nom], axis=1)


def set_t(n, component: str, attr: str, df: pd.DataFrame) -> None:
    """Replace the time series attr of the columns in df (other columns kept)."""
    store = getattr(n, f"{component}_t")
    store[attr] = pd.concat([store[attr].drop(columns=df.columns, errors="ignore"), df], axis=1)


def market(start: str, end: str, neighbours: str = "curve"):
    """UC market as uc_market_test.py: returns the network (dispatch after fix-and-resolve), the UC status and the
    min load (pu) of the committable units, and the hourly price."""
    n = build(start, end, limits=False, uc=False, neighbours=neighbours)
    n.optimize(solver_name="gurobi", solver_options=LP, extra_functionality=mustrun_rule)
    p_first = n.generators_t.p.iloc[0]
    n = build(start, end, limits=False, uc=True, neighbours=neighbours)
    com = n.generators.index[n.generators.committable]
    min_load = n.generators.loc[com, "p_min_pu"].copy()
    initial_state(n, p_first)
    rolling(n, "market UC")
    status = n.generators_t.status[com].round().copy()
    price = fix_and_resolve(n)
    return n, status, min_load, price


def build_redispatch(start: str, end: str, m, status: pd.DataFrame, min_load: pd.Series, price: pd.Series,
                     start_off: bool = True, reserve_rank: str = "markup", monitoring: str = "all",
                     neighbours: str = "curve"):
    """Network with line limits, every market generator fixed at its market output, up/down generators around it."""
    rd = build(start, end, limits=True, uc=False, monitoring=monitoring, neighbours=neighbours)
    g = rd.generators
    p0 = m.generators_t.p
    pnom = g["p_nom"]
    avail = rd.get_switchable_as_dense("Generator", "p_max_pu") * pnom
    floor = rd.get_switchable_as_dense("Generator", "p_min_pu") * pnom
    mc = rd.get_switchable_as_dense("Generator", "marginal_cost")
    in_market = g.index.isin(p0.columns)
    conv = g.index[g["block"].notna() & in_market]
    reserve = g.index[g["block"].notna() & ~in_market]
    re = g.index[g["carrier"].isin(CURTAILABLE)]
    nb = g.index[g["carrier"] == "nb_step"]
    assert re.isin(p0.columns).all() and nb.isin(p0.columns).all()
    assert status.columns.isin(conv).all(), "committable unit missing in the redispatch network"

    # bounds of the moves
    com = status.columns
    on = pd.DataFrame(1.0, index=rd.snapshots, columns=conv)
    on[com] = status.values
    lower = floor[conv].copy()
    lower[com] = (status * (min_load[com] * pnom[com])).values
    # A (Lukas 2026-11-04): units off in the market may start (LP: 0 .. availability, no min load), as the TSOs plan
    # a day ahead; start_off=False = the old rule (units off stay off)
    up = ((avail[conv] - p0[conv]) * (1.0 if start_off else on)).clip(lower=0)
    # C (Lukas 2026-11-04): ranking of started units and grid reserve = max(own cost, market price of the hour), so
    # neither can replace market plants without a bottleneck (never saves money), but both come before plants dearer
    # than the market; the report uses the real cost
    def price_of(names):  # market price at each generator's bus: one series (one zone) or hours × buses (zones, nodal)
        if isinstance(price, pd.DataFrame):
            return price[g.loc[names, "bus"]].set_axis(names, axis=1).set_axis(rd.snapshots)
        return pd.DataFrame(np.outer(price.values, np.ones(len(names))), index=rd.snapshots, columns=names)

    px = price_of(conv)
    rank_up = mc[conv].where(on > 0.5, np.maximum(mc[conv], px)) + UP_EPS
    down = (p0[conv] - lower).clip(lower=0)

    # fix the market result
    fixed = conv.union(re).union(nb)
    pu = p0[fixed] / pnom[fixed]
    pu[conv.union(re)] = pu[conv.union(re)].clip(lower=0)
    set_t(rd, "generators", "p_max_pu", pu)
    set_t(rd, "generators", "p_min_pu", pu)
    if len(rd.links):
        lp = m.links_t.p0[rd.links.index] / rd.links["p_nom"]
        set_t(rd, "links", "p_max_pu", lp)
        set_t(rd, "links", "p_min_pu", lp)

    def add(names, suffix, p_min, p_max, cost, carrier):
        nm = names + suffix
        rd.add("Generator", nm, bus=g.loc[names, "bus"].values, p_nom=pnom[names].values,
               p_min_pu=(p_min / pnom[names]).set_axis(nm, axis=1), p_max_pu=(p_max / pnom[names]).set_axis(nm, axis=1),
               marginal_cost=cost.set_axis(nm, axis=1), carrier=carrier)

    zero = lambda names: pd.DataFrame(0.0, index=rd.snapshots, columns=names)  # noqa: E731
    add(conv, " up", zero(conv), up, rank_up, "rd_up")
    add(conv, " down", -down, zero(conv), mc[conv], "rd_down")            # p < 0 saves the marginal cost
    add(re, " up", zero(re), (avail[re] - p0[re]).clip(lower=0), zero(re), "rd_re_up")
    add(re, " down", -p0[re].clip(lower=0), zero(re), zero(re), "rd_curtail")  # cost set per variant
    if reserve_rank == "price":
        r_rank = np.maximum(mc[reserve], price_of(reserve))
    elif reserve_rank == "calc":   # TSOs' calculatory price for grid reserve (same file as the renewables price)
        r_rank = pd.DataFrame(np.outer(calc_price(rd.snapshots, "price_grid_reserve").values, np.ones(len(reserve))),
                              index=rd.snapshots, columns=reserve)
    else:                          # thesis rule: real cost + RESERVE_MARKUP
        r_rank = mc[reserve] + RESERVE_MARKUP
    set_t(rd, "generators", "marginal_cost", r_rank)

    # countertrading (config.yaml: only where it happened in 2025)
    ct = yaml.safe_load((HERE / "config.yaml").read_text())["neighbours"]["countertrading"]
    if ct.get("enabled"):
        prices = pd.read_csv(DATA / "neighbour_prices_2025.csv", index_col="time_utc", parse_dates=True)\
            .reindex(naive(rd.snapshots))
        prices.index = rd.snapshots
        real = real_countertrade(rd.snapshots)
        for zone, lim in ct["limits_MW"].items():
            exp = real.get((zone, "export"), pd.Series(0.0, index=rd.snapshots)).clip(upper=lim)
            imp = real.get((zone, "import"), pd.Series(0.0, index=rd.snapshots)).clip(upper=lim)
            if neighbours == "fixed":
                # (a) Lukas 2026-11-05: exchange fixed at the measured flow, no neighbour nodes; the real countertrading
                # enters at the German end of the zone's interconnectors (split by capacity), at the zone's price
                ic = border_buses(zone)
                for bus, sh in ic.items():
                    rd.add("Generator", f"CT {zone} {bus}", bus=bus, p_nom=lim * sh, p_min_pu=-exp / lim,
                           p_max_pu=imp / lim, marginal_cost=prices[zone], carrier="countertrade")
                continue
            # HVDC-only neighbours (DK2 Kontek, NO2 NordLink): the link may move by the real countertrading
            lk = rd.links.index[rd.links["bus1"] == f"NB {zone}"]   # p0 > 0 = Germany -> neighbour
            if len(lk):
                cap = rd.links.loc[lk, "p_nom"]
                share = cap / cap.sum()
                up = pd.DataFrame(np.outer(exp, share / cap), index=rd.snapshots, columns=lk)
                dn = pd.DataFrame(np.outer(imp, share / cap), index=rd.snapshots, columns=lk)
                set_t(rd, "links", "p_max_pu", (rd.links_t.p_max_pu[lk] + up).clip(upper=1.0))
                set_t(rd, "links", "p_min_pu", (rd.links_t.p_min_pu[lk] - dn).clip(lower=-1.0))
            rd.add("Generator", f"NB {zone} ct", bus=f"NB {zone}", p_nom=lim, p_min_pu=-exp / lim, p_max_pu=imp / lim,
                   marginal_cost=prices[zone], carrier="countertrade")  # > 0 = TSO buys there, < 0 = sells there

    # must-run floor of a block on market + up − down of its units
    fl, ub = MUSTRUN[id(rd)]
    ext = ub[ub.index.isin(conv)]
    MUSTRUN[id(rd)] = (fl, pd.concat([ub, ext.set_axis(ext.index + " up"), ext.set_axis(ext.index + " down")]))
    return rd, dict(conv=conv, reserve=reserve, re=re, mc=mc)


def summarize(rd, parts: dict, variant: str, rank: pd.Series, market_load: pd.DataFrame, seconds: float) -> dict:
    p = rd.generators_t.p
    gen = rd.generators
    conv, reserve, re, mc = parts["conv"], parts["reserve"], parts["re"], parts["mc"]
    up, down = p[conv + " up"].set_axis(conv, axis=1), -p[conv + " down"].set_axis(conv, axis=1)
    curt, re_up = -p[re + " down"].set_axis(re, axis=1), p[re + " up"].set_axis(re, axis=1)
    res = p[reserve]
    ctn = gen.index[gen["carrier"] == "countertrade"]
    ct = p[ctn]
    ct_cost = (ct * rd.get_switchable_as_dense("Generator", "marginal_cost")[ctn]).sum().sum()
    shed = p.loc[:, gen["carrier"] == "shed"].sum().sum()
    spill = -p.loc[:, gen["carrier"] == "spill"].sum().sum()
    cost_up = (up * mc[conv]).sum().sum()
    saved = (down * mc[conv]).sum().sum()
    cost_res = (res * mc[reserve]).sum().sum()
    cost_curt = curt.sum().sum() * PAID
    after = loading(rd)
    lim = S_MAX_PU - 1e-3
    typ = gen.loc[conv, "carrier"]
    by_type = pd.DataFrame({"up": up.sum().groupby(typ).sum(), "down": down.sum().groupby(typ).sum()}) / 1e3
    re_typ = gen.loc[re, "carrier"]
    print(f"\n[{variant}] solved in {seconds:.0f} s; curtailment ranked at {rank.mean():.1f} €/MWh (mean)")
    print(f"[{variant}] by type [GWh]:\n" + by_type[(by_type.abs() > 0.05).any(axis=1)].round(1).to_string())
    print(f"[{variant}] curtailed [GWh]: " + ", ".join(f"{k} {v / 1e3:.1f}"
                                                         for k, v in curt.sum().groupby(re_typ).sum().items()))
    out = dict(variant=variant, rank_EUR_MWh=rank.mean(),
               up_GWh=up.sum().sum() / 1e3, down_GWh=down.sum().sum() / 1e3,
               curtail_GWh=curt.sum().sum() / 1e3, re_up_GWh=re_up.sum().sum() / 1e3,
               reserve_GWh=res.sum().sum() / 1e3,
               ct_import_GWh=ct.clip(lower=0).sum().sum() / 1e3, ct_export_GWh=-ct.clip(upper=0).sum().sum() / 1e3,
               shed_GWh=shed / 1e3, spill_GWh=spill / 1e3,
               cost_up_m=cost_up / 1e6, saved_down_m=saved / 1e6, cost_reserve_m=cost_res / 1e6,
               cost_curtail_m=cost_curt / 1e6, cost_ct_m=ct_cost / 1e6,
               net_cost_m=(cost_up - saved + cost_res + cost_curt + ct_cost) / 1e6,
               market_branch_hours_above70=int((market_load > lim + 2e-3).sum().sum()),
               market_branches_above70=int((market_load > lim + 2e-3).any().sum()),
               binding_branch_hours=int((after > lim).sum().sum()), binding_branches=int((after > lim).any().sum()),
               max_loading=float(after.values.max()), seconds=seconds)
    return out


def binding_table(rd) -> pd.DataFrame:
    """Per branch: hours at the limit, summed |shadow price| (€/MW over the period, = cost cut by 1 MW more capacity in
    every hour), kind (line / transformer / cross-border line), voltage, rating, end buses."""
    lim = S_MAX_PU - 1e-3
    rows = []
    for comp, df, mu_u, mu_l in (("line", rd.lines, rd.lines_t.mu_upper, rd.lines_t.mu_lower),
                                 ("transformer", rd.transformers, rd.transformers_t.mu_upper, rd.transformers_t.mu_lower)):
        p0 = getattr(rd, f"{comp}s_t").p0
        ld = p0.abs() / df["s_nom"]
        mu = (mu_u.abs() + mu_l.abs()).reindex(columns=df.index, fill_value=0.0)
        hrs = (ld > lim).sum()
        t = pd.DataFrame({"comp": comp, "hours_binding": hrs, "shadow_EUR_per_MW": mu.sum(),
                          "s_nom_MVA": df["s_nom"], "bus0": df["bus0"], "bus1": df["bus1"]})
        if comp == "line":
            t["v_nom"] = rd.buses.loc[df["bus0"], "v_nom"].values
            t.loc[df["bus0"].str.startswith("NB ") | df["bus1"].str.startswith("NB "), "comp"] = "cross-border"
        else:
            t["v_nom"] = "380/220"
        rows.append(t[t["hours_binding"] > 0])
    b = pd.concat(rows)
    cl = pd.read_csv(DATA / "buses_thesis.csv").set_index("bus_id")["cluster"]
    b["cluster0"], b["cluster1"] = b["bus0"].map(cl), b["bus1"].map(cl)
    return b.sort_values("shadow_EUR_per_MW", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-13")
    ap.add_argument("--end", default="2025-01-20")
    ap.add_argument("--reserve-rank", choices=["markup", "price", "calc"], default="markup",
                    help="grid reserve in the objective: cost + 200 / max(cost, market price) / TSO calculatory price")
    ap.add_argument("--monitoring", choices=MONITORING, default="all", help="which branches are limited (twin_network)")
    ap.add_argument("--unit-bus", help="CSV mastr_id,bus: move these units to another substation (placement test)")
    ap.add_argument("--jao-ratings", action="store_true", help="JAO rating on every line where OSM and JAO agree on circuits")
    ap.add_argument("--line-fix", help="CSV line_id,circuits,s_nom_MVA,x_ohm,note: twin-only line overrides (test)")
    ap.add_argument("--keep-off", action="store_true", help="units off in the market stay off (old rule)")
    ap.add_argument("--neighbours", choices=["curve", "price", "fixed", "measured"], default="measured",
                    help="neighbour treatment (twin_network); fixed: measured flows, countertrading at the German border buses")
    ap.add_argument("--nb-split", default=str(HERE / "neighbour_split.csv"),
                    help="CSV zone,suffix,bus: split neighbour nodes (only --neighbours measured; default NL north/south "
                         "(Lukas 2026-11-05); 'none' = one node per zone)")
    ap.add_argument("--market-only", action="store_true", help="stop after the market (market_over_<tag>.csv)")
    ap.add_argument("--move-fixed", help="CSV series,from_bus,to_bus,note: move a fixed feed-in series (placement test)")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    twin_network.JAO_RATINGS = args.jao_ratings
    if args.line_fix:
        lf = pd.read_csv(args.line_fix)
        twin_network.LINE_FIX.update({r.line_id: (r.circuits, r.s_nom_MVA, r.x_ohm) for r in lf.itertuples()})
        print(f"[lines] {len(lf)} lines changed: " + ", ".join(lf["note"].astype(str)))
    if args.unit_bus:
        ov = pd.read_csv(args.unit_bus)
        twin_network.UNIT_BUS.update(dict(zip(ov["mastr_id"], ov["bus"])))
        print(f"[placement] {len(ov)} units moved: " + ", ".join(ov.get("note", ov["mastr_id"]).astype(str)))
    if args.nb_split == "none" or args.neighbours != "measured":
        args.nb_split = None
    if args.nb_split:
        sp = pd.read_csv(args.nb_split)
        for r in sp.itertuples():
            twin_network.NB_SPLIT.setdefault(r.zone, {}).setdefault(r.suffix, []).append(r.bus)
        print(f"[neighbours] split: {twin_network.NB_SPLIT}")
    if args.move_fixed:
        mv = pd.read_csv(args.move_fixed)
        twin_network.FIXED_MOVE.update({(r.series, r.from_bus): r.to_bus for r in mv.itertuples()})
        print(f"[placement] {len(mv)} fixed series moved: " + ", ".join(mv["note"].astype(str)))
    tag = f"{args.start}_{args.end}_res{args.reserve_rank}" + ("" if args.monitoring == "all" else f"_{args.monitoring}") + ("_keepoff" if args.keep_off else "") \
        + (f"_{Path(args.unit_bus).stem}" if args.unit_bus else "") + (f"_{Path(args.line_fix).stem}" if args.line_fix else "") \
        + ("_jao" if args.jao_ratings else "") + ("" if args.neighbours == "curve" else "_nbmeasLU" if args.neighbours == "measured" else f"_nb{args.neighbours}") \
        + (f"_{Path(args.move_fixed).stem}" if args.move_fixed else "") + ("_split" + "".join(sorted(twin_network.NB_SPLIT)) if args.nb_split and Path(args.nb_split).stem == "neighbour_split" else
           f"_{Path(args.nb_split).stem}" if args.nb_split else "")

    t0 = time.time()
    m, status, min_load, price = market(args.start, args.end, args.neighbours)
    market_load = loading(m)
    m.generators_t.p.astype("float32").to_parquet(OUT / f"market_p_{tag}.parquet")
    # hours each branch is above the 70 % limit in the market (the thesis model's rule for the BNetzA comparison)
    (market_load > S_MAX_PU + 1e-3).sum().rename("market_over_h").to_csv(OUT / f"market_over_{tag}.csv")
    status.astype("int8").to_parquet(OUT / f"market_status_{tag}.parquet")
    print(f"[market] done in {time.time() - t0:.0f} s; price mean {price.mean():.1f} €/MWh; "
          f"{int(status.sum().sum()):,} unit-hours on")
    if args.market_only:
        return

    t0 = time.time()
    rd, parts = build_redispatch(args.start, args.end, m, status, min_load, price, start_off=not args.keep_off,
                                   reserve_rank=args.reserve_rank, monitoring=args.monitoring,
                                   neighbours=args.neighbours)
    print(f"[redispatch] built in {time.time() - t0:.0f} s: {len(rd.generators)} generators")
    curt_names = parts["re"] + " down"
    rows = []
    for v in args.variants:
        rank = curtail_rank(rd.snapshots, v)
        set_t(rd, "generators", "marginal_cost",
              pd.DataFrame(np.outer(-rank.values, np.ones(len(curt_names))), index=rd.snapshots, columns=curt_names))
        t1 = time.time()
        status_, cond = rd.optimize(solver_name="gurobi", solver_options=LP, extra_functionality=mustrun_rule,
                                    assign_all_duals=True)
        if status_ != "ok":
            raise SystemExit(f"[{v}] solver: {status_} / {cond}")
        rows.append(summarize(rd, parts, v, rank, market_load, time.time() - t1))
        bt = binding_table(rd)
        bt.to_csv(OUT / f"rd_binding_{v}_{tag}.csv")
        ld = loading(rd)[bt.index]   # hourly loading of the branches that bind at least once
        ld.astype("float32").to_parquet(OUT / f"rd_binding_load_{v}_{tag}.parquet")
        g = bt.groupby(["comp", "v_nom"]).agg(branches=("hours_binding", "size"), hours=("hours_binding", "sum"),
                                               shadow_kEUR_per_MW=("shadow_EUR_per_MW", lambda x: x.sum() / 1e3))
        print(f"[{v}] binding branches by kind:\n" + g.round(1).to_string())
        print(f"[{v}] top 15:\n" + bt.head(15)[["comp", "v_nom", "hours_binding", "shadow_EUR_per_MW", "s_nom_MVA",
                                                  "cluster0", "cluster1"]].round(0).to_string())
        moves = rd.generators.index[rd.generators["carrier"].str.startswith(("rd_", "countertrade"))]
        rd.generators_t.p[moves].astype("float32").to_parquet(OUT / f"rd_{v}_{tag}.parquet")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"rd_summary_{tag}.csv", index=False)
    print("\n" + df.set_index("variant").T.round(2).to_string())


if __name__ == "__main__":
    main()
