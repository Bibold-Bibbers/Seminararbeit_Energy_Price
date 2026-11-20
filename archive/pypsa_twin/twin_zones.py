"""Digital twin, step 6b: German bidding zones with a flow-based zonal market, then redispatch; nodal as benchmark.

Decided by Lukas 2026-11-04: the existing zone borders of the thesis (scripts/grid/city_zones.py ->
data/processed/grid/zone_configs.csv, per substation): 1 zone, DE2 (north / south), DE3 and DE4 (ENTSO-E versions;
the TSO versions via --configs); DE5 left out for now; nodal as benchmark. Exchange between zones flow-based, as the
thesis (zonal_fb.py) and the EU method; redispatch with countertrading between zones.

Per run (one window of snapshots, e.g. the test week):
1. One-zone market (twin_redispatch.market: UC per unit, rolling 1 week + 1 day, price by fix-and-resolve) and its
   redispatch (curtailment ranked at 46 €/MWh). The one-zone redispatch gives the CNECs and the reference flows.
2. Flow-based parameters (as zonal_fb.py, adapted to the twin's 70 % flat limit):
   - PTDF of the full AC grid (PyPSA, 787 buses incl. the AC-connected neighbour nodes).
   - GSK per zone: conventional capacity + mean available wind/PV per substation, normalised within the zone.
   - zonal PTDF of branch c and zone z = Σ_b∈z PTDF[c, b] × GSK[b]; only zone-to-zone differences matter, so the
     constraint uses D[c, z] = zonal PTDF[c, z] − zonal PTDF[c, reference zone].
   - CNECs: the lines and transformers that bind in the one-zone redispatch (shadow price > 0, cross-border lines
     excluded: they stay physically limited in the market) and react to some zone-to-zone exchange by ≥ 5 %
     (CNE_THRESHOLD, Core).
   - Flow without exchange F0 = one-zone market flow − D × one-zone net positions; Fmax = rating × 0.7 (the twin's
     limit); remaining available margin RAM = max(Fmax − F0, MIN_RAM × Fmax) in each direction (EU 2019/943 Art.
     16(8): at least 70 % of the capacity for cross-zonal trade).
3. Zonal market: the one-zone market network (German lines unlimited = copper plate inside each zone, cross-border
   lines physical at 70 %, neighbours on their price curves) plus per hour and CNEC −RAM⁻ ≤ Σ_z D[c, z] NP_z ≤ RAM⁺,
   with NP_z = generation − load of zone z (auxiliary variable). Same UC, rolling horizon and fix-and-resolve; zone
   price = mean dual of the zone's substations (equal within a zone).
4. Redispatch around the zonal market (twin_redispatch.build_redispatch, all its rules), with countertrading
   (thesis default since 2026-10-28): every move at a German substation is valued at its cost minus the zone price
   of the hour (a MW more in zone z earns −price_z), so the redispatch does not buy back the zonal price difference.
   Costs are reported at the real cost as in 6a.
5. Nodal: market with every monitored branch at 70 % (no grid reserve), nodal prices = bus duals; redispatch after it
   (should be close to 0), moves valued at the nodal price.

Outputs (pypsa_twin/data/results/, git-ignored): zones_summary_<tag>.csv (one row per configuration),
zones_prices_<config>_<tag>.csv (hourly zone prices), zones_np_<config>_<tag>.csv (hourly net positions),
plus the redispatch files of twin_redispatch with the configuration in the tag.

Run (PyPSA-Eur env, test week ~25 min for 1 zone + DE2 + DE3 + DE4 + nodal):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/twin_zones.py \
      --monitoring thesis [--start 2025-01-13 --end 2025-01-20] [--configs DE2 DE3 DE4 nodal]
"""
import argparse
import logging
import time

import numpy as np
import pandas as pd
import xarray as xr

from twin_network import CURTAILABLE, MONITORING, THESIS_GRID, build, mustrun_rule
from twin_redispatch import (LP, OUT, binding_table, build_redispatch, curtail_rank, loading, market, set_t,
                             summarize)
from uc_market_test import GUROBI, HORIZON, OVERLAP, initial_state

CONFIGS = {"DE2": "z2", "DE3": "z3_entsoe", "DE4": "z4_entsoe", "DE3_tso": "z3_tso", "DE4_tso": "z4_tso"}
CNE_THRESHOLD = 0.05  # zone-to-zone sensitivity for a CNEC (Core)
MIN_RAM = 0.7         # share of Fmax always left for cross-zonal trade
FB: dict[int, dict] = {}  # id(network) -> flow-based data for fb_rule
RD_CARRIERS = ("rd_up", "rd_down", "rd_re_up", "rd_curtail")
CT_EPS = 1.0          # €/MWh, transaction cost of countertrading with neighbours in the zone / nodal redispatch


# ---------- flow-based market ----------

def fb_rule(n, snapshots) -> None:
    """extra_functionality: CHP sum rule + flow-based constraints on the zonal net positions."""
    mustrun_rule(n, snapshots)
    if id(n) not in FB:
        return
    f = FB[id(n)]
    zones = list(f["D"].columns)
    p = n.model["Generator-p"].sel(name=list(f["gen_zone"].index), snapshot=snapshots)
    grp = xr.DataArray(f["gen_zone"].values, coords={"name": list(f["gen_zone"].index)}, dims="name", name="zone")
    gen_z = p.groupby(grp).sum()
    load_z = xr.DataArray(f["load_zone"].loc[snapshots, zones].values, dims=("snapshot", "zone"),
                          coords={"snapshot": snapshots, "zone": zones})
    npz = n.model.add_variables(coords=[snapshots, pd.Index(zones, name="zone")], name="Zone-NP")
    n.model.add_constraints(npz - gen_z == -load_z, name="Zone-NP-def")
    d = xr.DataArray(f["D"].values, dims=("cnec", "zone"), coords={"cnec": f["D"].index, "zone": zones})
    lhs = (npz * d).sum("zone")
    rp = xr.DataArray(f["ram_pos"].loc[snapshots].values, dims=("snapshot", "cnec"),
                      coords={"snapshot": snapshots, "cnec": f["D"].index})
    rn = xr.DataArray(f["ram_neg"].loc[snapshots].values, dims=("snapshot", "cnec"),
                      coords={"snapshot": snapshots, "cnec": f["D"].index})
    n.model.add_constraints(lhs <= rp, name="FB-pos")
    n.model.add_constraints(lhs >= -rn, name="FB-neg")


def rolling(n, label: str, ef) -> None:
    for start in range(0, len(n.snapshots), HORIZON - OVERLAP):
        sns = n.snapshots[start:start + HORIZON]
        t0 = time.time()
        status, cond = n.optimize(sns, solver_name="gurobi", solver_options=GUROBI, extra_functionality=ef)
        print(f"[{label}] window {sns[0]:%m-%d %H} – {sns[-1]:%m-%d %H}: {status}/{cond}, {time.time() - t0:.0f} s")
        if status != "ok":
            raise SystemExit(f"[{label}] window failed")
        if start + HORIZON >= len(n.snapshots):
            break


def fix_and_resolve(n, ef) -> tuple[pd.DataFrame, float]:
    """UC status fixed, LP, duals -> marginal price per bus; also returns the start-up cost of the UC solution."""
    com = n.generators.index[n.generators.committable]
    st = n.generators_t.status[com]
    starts = (st.diff() > 0.5).mul(n.generators.loc[com, "start_up_cost"]).sum().sum()
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")[com]
    n.generators_t.p_max_pu[com] = pmax * st
    n.generators_t.p_min_pu[com] = st.mul(n.generators.loc[com, "p_min_pu"], axis=1)
    n.generators.loc[com, ["committable", "start_up_cost"]] = [False, 0.0]
    n.optimize(solver_name="gurobi", solver_options=LP, extra_functionality=ef)
    return n.buses_t.marginal_price.copy(), starts


def market_cost(n, starts: float) -> float:
    """Generation cost in Germany + net cost of the neighbour price steps (imports − exports) + start-ups, €."""
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")
    g = n.generators.carrier.isin(["shed", "spill"])
    return float((n.generators_t.p.loc[:, ~g] * mc.loc[:, ~g]).sum().sum() + starts)


def zone_market(start, end, zone: pd.Series | None, p_first, monitoring, fb: dict | None, label: str):
    """Zonal market (zone = substation -> zone, with fb data) or nodal market (zone None: every branch limited)."""
    nodal = zone is None
    n = build(start, end, limits=nodal, uc=True, monitoring=monitoring, reserve=False)
    com = n.generators.index[n.generators.committable]
    min_load = n.generators.loc[com, "p_min_pu"].copy()
    ef = mustrun_rule
    if fb is not None:
        gz = n.generators.bus.map(zone).dropna()
        loads = n.loads_t.p_set
        lz = loads.T.groupby(n.loads.loc[loads.columns, "bus"].map(zone)).sum().T.reindex(columns=fb["D"].columns,
                                                                                            fill_value=0.0)
        FB[id(n)] = dict(fb, gen_zone=gz, load_zone=lz)
        ef = fb_rule
    initial_state(n, p_first)
    rolling(n, label, ef)
    status = n.generators_t.status[com].round().copy()
    bus_price, starts = fix_and_resolve(n, ef)
    return n, status, min_load, bus_price, starts


# ---------- flow-based parameters ----------

def ptdf(n) -> pd.DataFrame:
    """PTDF of the largest AC sub-network: branch name × bus."""
    n.determine_network_topology()
    subs = n.sub_networks.obj if hasattr(n.sub_networks, "obj") else n.sub_networks["obj"]
    sn = max(subs, key=lambda s: len(s.buses_o))
    sn.calculate_PTDF()
    return pd.DataFrame(sn.PTDF, index=[b[1] for b in sn.branches_i()], columns=list(sn.buses_o))


def gsk(m, zone: pd.Series) -> pd.Series:
    """Per German substation: conventional capacity + mean available wind/PV, normalised within its zone."""
    g = m.generators
    avail = m.get_switchable_as_dense("Generator", "p_max_pu").mean() * g["p_nom"]
    w = pd.concat([g.loc[g["block"].notna(), "p_nom"].groupby(g["bus"]).sum(),
                   avail[g["carrier"].isin(CURTAILABLE)].groupby(g.loc[g["carrier"].isin(CURTAILABLE), "bus"]).sum()],
                  axis=1).sum(axis=1)
    w = w[w.index.isin(zone.index)]
    w = w.reindex(zone.index, fill_value=0.0) + 1e-6  # every substation a tiny weight (zones without plants)
    return w / w.groupby(zone).transform("sum")


def net_positions(m, zone: pd.Series) -> pd.DataFrame:
    g = m.generators_t.p.T.groupby(m.generators["bus"].map(zone)).sum().T
    lo = m.loads_t.p.T.groupby(m.loads.loc[m.loads_t.p.columns, "bus"].map(zone)).sum().T
    return g.sub(lo.reindex(columns=g.columns, fill_value=0.0), fill_value=0.0)


def fb_params(m1, rd1, bt1: pd.DataFrame, zone: pd.Series) -> dict:
    """D (CNEC × zone), RAM⁺ / RAM⁻ (hour × CNEC) from the one-zone market m1 and its redispatch rd1."""
    P = ptdf(m1)
    w = gsk(m1, zone)
    zones = sorted(zone.unique())
    common = [b for b in w.index if b in P.columns]
    pz = pd.DataFrame({z: P[[b for b in common if zone[b] == z]].mul(w[[b for b in common if zone[b] == z]], axis=1)
                       .sum(axis=1) for z in zones})
    cand = bt1[(bt1["shadow_EUR_per_MW"] > 0) & bt1["comp"].isin(["line", "transformer"])].index
    cand = [c for c in cand if c in pz.index]
    spread = pz.loc[cand].max(axis=1) - pz.loc[cand].min(axis=1)
    cnec = spread.index[spread >= CNE_THRESHOLD]
    D = pz.loc[cnec].sub(pz.loc[cnec, zones[0]], axis=0)
    br = pd.concat([rd1.lines[["s_nom", "s_max_pu"]], rd1.transformers[["s_nom", "s_max_pu"]]])
    fmax = (br.loc[cnec, "s_nom"] * br.loc[cnec, "s_max_pu"]).values
    f1 = pd.concat([m1.lines_t.p0, m1.transformers_t.p0], axis=1)[cnec]
    np1 = net_positions(m1, zone)[zones]
    f0 = f1 - np1.values @ D.values.T
    ram_pos = np.maximum(fmax - f0, MIN_RAM * fmax)
    ram_neg = np.maximum(fmax + f0, MIN_RAM * fmax)
    print(f"[fb] {len(cand)} binding branches, {len(cnec)} CNECs (zone-to-zone sensitivity ≥ {CNE_THRESHOLD:.0%}); "
          f"hours × CNECs at minRAM: {(ram_pos.values <= MIN_RAM * fmax + 1e-6).mean():.0%} (+) / "
          f"{(ram_neg.values <= MIN_RAM * fmax + 1e-6).mean():.0%} (−)")
    return dict(D=D, ram_pos=pd.DataFrame(ram_pos, index=f1.index, columns=cnec),
                ram_neg=pd.DataFrame(ram_neg, index=f1.index, columns=cnec), zones=zones)


# ---------- redispatch with countertrading ----------

def redispatch(start, end, m, status, min_load, bus_price, monitoring, countertrade: bool, label: str, tag: str):
    """Redispatch around market m; with countertrade every move at a German substation is valued at cost − price."""
    de = [b for b in bus_price.columns if not str(b).startswith("NB ")]
    price = bus_price if countertrade else bus_price[de].mean(axis=1)
    rd, parts = build_redispatch(start, end, m, status, min_load, price, monitoring=monitoring)
    rank = curtail_rank(rd.snapshots, "paid")
    curt = parts["re"] + " down"
    set_t(rd, "generators", "marginal_cost",
          pd.DataFrame(np.outer(-rank.values, np.ones(len(curt))), index=rd.snapshots, columns=curt))
    real_ct = {}  # countertrading generator -> neighbour price (€/MWh), for the report at real money
    if countertrade:
        g = rd.generators
        moves = g.index[(g["carrier"].isin(RD_CARRIERS) | g.index.isin(parts["reserve"])) & g["bus"].isin(de)]
        mc = rd.get_switchable_as_dense("Generator", "marginal_cost")[moves]
        bp = bus_price[g.loc[moves, "bus"]].set_axis(moves, axis=1).set_axis(rd.snapshots)
        set_t(rd, "generators", "marginal_cost", mc - bp)
        # countertrading with neighbours, consistently: a MW exported to the neighbour leaves the German zone at the
        # border, so it costs that zone's price minus the neighbour price (without this the MW was sold twice: at the
        # zone price by the up move and at the neighbour price by the export; found 2026-11-04, nodal redispatch 51 GWh)
        ct = g.index[g["carrier"] == "countertrade"]
        for c in ct:
            nb = g.at[c, "bus"]
            ends = pd.concat([rd.lines.loc[rd.lines.bus1 == nb, "bus0"], rd.lines.loc[rd.lines.bus0 == nb, "bus1"],
                              rd.links.loc[rd.links.bus1 == nb, "bus0"]])
            de_end = ends[ends.isin(de)].iloc[0]
            # and it may never earn money (else it is arbitrage between a cheap northern zone/node and the neighbour,
            # which TSOs do not do: nodal redispatch still 30 GWh): cost per MW floored at 0 + CT_EPS, per direction
            p_nb = rd.get_switchable_as_dense("Generator", "marginal_cost")[c]   # neighbour day-ahead price
            real_ct[c] = real_ct[f"{c} import"] = p_nb
            p_de = bus_price[de_end].set_axis(rd.snapshots)
            pmax = rd.get_switchable_as_dense("Generator", "p_max_pu")[c]
            pmin = rd.get_switchable_as_dense("Generator", "p_min_pu")[c]
            pnom = g.at[c, "p_nom"]
            rd.add("Generator", f"{c} import", bus=nb, p_nom=pnom, p_min_pu=0.0, p_max_pu=pmax.clip(lower=0),
                   marginal_cost=(p_nb - p_de).clip(lower=0) + CT_EPS, carrier="countertrade")
            set_t(rd, "generators", "p_max_pu", pd.Series(0.0, index=rd.snapshots).to_frame(c))
            set_t(rd, "generators", "p_min_pu", pmin.clip(upper=0).to_frame(c))
            # export (p < 0): cost = −mc × |p| -> mc = −(max(p_de − p_nb, 0) + CT_EPS)
            set_t(rd, "generators", "marginal_cost", (-((p_de - p_nb).clip(lower=0) + CT_EPS)).to_frame(c))
    t0 = time.time()
    status_, cond = rd.optimize(solver_name="gurobi", solver_options=LP, extra_functionality=mustrun_rule,
                                assign_all_duals=True)
    if status_ != "ok":
        raise SystemExit(f"[{label}] redispatch: {status_} / {cond}")
    row = summarize(rd, parts, label, rank, loading(m), time.time() - t0)
    if real_ct:  # report countertrading at the neighbour price actually paid / received, not at its valuation
        p = rd.generators_t.p
        ct_real = sum((p[c] * real_ct[c]).sum() for c in real_ct) / 1e6
        row["net_cost_m"] += ct_real - row["cost_ct_m"]
        row["cost_ct_m"] = ct_real
        ctp = p[list(real_ct)]
        row["ct_import_GWh"] = ctp.clip(lower=0).sum().sum() / 1e3
        row["ct_export_GWh"] = -ctp.clip(upper=0).sum().sum() / 1e3
    bt = binding_table(rd)
    bt.to_csv(OUT / f"rd_binding_{label}_{tag}.csv")
    moves = rd.generators.index[rd.generators["carrier"].str.startswith(("rd_", "countertrade"))]
    rd.generators_t.p[moves].astype("float32").to_parquet(OUT / f"rd_{label}_{tag}.parquet")
    return rd, row, bt


def market_curtailment(m) -> float:
    g = m.generators
    re = g.index[g["carrier"].isin(CURTAILABLE)]
    avail = m.get_switchable_as_dense("Generator", "p_max_pu")[re] * g.loc[re, "p_nom"]
    return float((avail - m.generators_t.p[re]).clip(lower=0).sum().sum() / 1e3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-13")
    ap.add_argument("--end", default="2025-01-20")
    ap.add_argument("--monitoring", choices=MONITORING, default="all")
    ap.add_argument("--configs", nargs="+", default=["DE2", "DE3", "DE4", "nodal"],
                    choices=list(CONFIGS) + ["nodal"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.start}_{args.end}_{args.monitoring}"
    zc = pd.read_csv(THESIS_GRID / "zone_configs.csv").set_index("bus_id")
    rows = []

    # 1. one zone: market + redispatch (reference flows and CNECs)
    t0 = time.time()
    m1, st1, ml1, price1 = market(args.start, args.end)
    p_first = build(args.start, args.end, limits=False, uc=False)
    p_first.optimize(solver_name="gurobi", solver_options=LP, extra_functionality=mustrun_rule)
    p_first = p_first.generators_t.p.iloc[0]
    de = [b for b in m1.buses.index if not b.startswith("NB ")]
    bp1 = pd.DataFrame(np.outer(price1.values, np.ones(len(m1.buses))), index=m1.snapshots, columns=m1.buses.index)
    rd1, row, bt1 = redispatch(args.start, args.end, m1, st1, ml1, bp1, args.monitoring, False, "Z1", tag)
    # market cost without start-ups in every configuration (the one-zone fix-and-resolve zeroes them; ~0.5 m€/week)
    row.update(config="Z1", zones="Germany", price_mean=float(price1.mean()), market_cost_m=market_cost(m1, 0.0) / 1e6,
               market_curtail_GWh=market_curtailment(m1), cnecs=0, minutes=(time.time() - t0) / 60)
    rows.append(row)

    # 2.-4. zonal configurations, 5. nodal
    for cfg in args.configs:
        t0 = time.time()
        if cfg == "nodal":
            m, st, ml, bp, starts = zone_market(args.start, args.end, None, p_first, args.monitoring, None, cfg)
            zone_price = bp[de].mean(axis=1).to_frame("nodal mean")
            ncnec, npz = np.nan, None
        else:
            zone = zc[CONFIGS[cfg]]
            zone = zone[zone.index.isin(de)]
            fb = fb_params(m1, rd1, bt1, zone)
            m, st, ml, bp, starts = zone_market(args.start, args.end, zone, p_first, args.monitoring, fb, cfg)
            zone_price = pd.DataFrame({z: bp[zone.index[zone == z]].mean(axis=1) for z in fb["zones"]})
            npz = net_positions(m, zone)[fb["zones"]]
            ncnec = len(fb["D"])
            npz.to_csv(OUT / f"zones_np_{cfg}_{tag}.csv")
        zone_price.to_csv(OUT / f"zones_prices_{cfg}_{tag}.csv")
        rd, row, bt = redispatch(args.start, args.end, m, st, ml, bp, args.monitoring, True, cfg, tag)
        row.update(config=cfg, zones=", ".join(f"{z} {zone_price[z].mean():.1f}" for z in zone_price.columns),
                   price_mean=float(bp[de].mean(axis=1).mean()), market_cost_m=market_cost(m, 0.0) / 1e6, starts_m=starts / 1e6,
                   market_curtail_GWh=market_curtailment(m), cnecs=ncnec, minutes=(time.time() - t0) / 60)
        if npz is not None:
            row["np_mean_MW"] = ", ".join(f"{z} {npz[z].mean():.0f}" for z in npz.columns)
        rows.append(row)
        print(f"[{cfg}] done in {row['minutes']:.1f} min: prices {row['zones']} €/MWh")

    df = pd.DataFrame(rows).set_index("config")
    df["total_cost_m"] = df["market_cost_m"] + df["net_cost_m"]
    df.to_csv(OUT / f"zones_summary_{tag}.csv")
    keep = ["zones", "np_mean_MW", "cnecs", "market_curtail_GWh", "up_GWh", "down_GWh", "curtail_GWh", "reserve_GWh",
            "ct_export_GWh", "spill_GWh", "market_cost_m", "net_cost_m", "total_cost_m",
            "market_branches_above70", "binding_branches", "minutes"]
    print("\n" + df[[c for c in keep if c in df.columns]].T.to_string())


if __name__ == "__main__":
    main()
