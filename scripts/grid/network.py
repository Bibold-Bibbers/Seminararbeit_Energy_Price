"""Build the day-ahead market network of Germany for 2025 (used by every market run and, as the starting dispatch, by
the redispatch).

One node (Lukas 2026-12-01): Germany is one bidding zone, so the market ignores the grid inside it; the network has one
German bus GERMAN_BUS and no lines. Every load, feed-in, net import and plant block still carries its cluster (the 34
clusters of cluster_network.py; with zones its zone piece) in the column "location": the redispatch puts each block's
output on its own units' substations and the inputs on the cluster's substations (n1_redispatch.py), and the CHP floor
and lignite cap work per TSO node. Zone splits (zonal_uc.py) keep the one German bus and add one net-position row per
zone with the flow-based limits; a zone's price is the bus price minus the dual of its row. (Until 2026-12-01 the market
ran on the 34 clusters with lines of unlimited capacity, the same market written with more buses.)

Inputs per TSO node (the TSO control areas, TenneT split into North and South), shared over the node's clusters
(read_inputs; wind and solar hour by hour from ERA5). Per cluster and hour:
- Load: SMARD load (TenneT split by population × consumption per head, split_tennet.py)
- Fixed feed-in: SMARD actual generation of wind on/offshore, solar, biomass, hydro, other RE and pumped storage,
  as generators fixed at the actual value (marginal cost 0); wind and solar may stop in the market (UC_CURTAIL_BID).
- Net import: load − all actual German generation, every hour. The measured physical cross-border flows of LU (and,
  with neighbours="measured", of every country) enter at the cluster of their interconnector (border_flows.py); the
  rest (losses, unmetered generation, about 10 TWh) is spread over the clusters by load share. With
  neighbours="spread" (main model since 2026-11-09) each neighbour price zone except LU trades at its real day-ahead
  price with a price curve (NB_SLOPE) and the price-gap rule (NB_SPREAD_TOL) instead.
- Conventional plants: the EWI market blocks (mean available capacity, EWI marginal cost), one generator per
  cluster × type × marginal cost (blocks with identical cost in one cluster are merged, which does not change the LP).
  The six aggregated "< 10 MW" rows have no location and are spread by load share. The model dispatches these to
  cover what remains (= actual conventional generation, because feed-in and net import are fixed).
- CHP must-run (decided 2026-10-25, option B; tightened 2026-10-26): heat-driven CHP plants run whatever the power
  price (43 % of 2025 gas generation ran below gas cost, ~2 GW even at negative prices). Per node, the gas blocks
  (CCGT, OCGT) and the hard-coal blocks must produce at least the rolling minimum of the node's actual SMARD gas /
  hard-coal generation over MUSTRUN_WINDOW = 24 h (centred), shared over the blocks in proportion to capacity
  (hard coal clipped to the market capacity, because SMARD includes grid-reserve plants). 2025: gas 38.4 of
  60.5 TWh, hard coal 16.8 of 28.2 TWh. The floor is never above what actually ran in an hour and only binds where
  the plant would otherwise be switched off (hours with much wind and solar). Uses generation only, no prices, so
  the price backtest stays independent. Until 2026-10-26 the floor was gas only over 7 days (23.9 TWh): the model
  then ran 11 TWh too much lignite in place of gas and coal CHP (lignite diagnosis, mainly in hours with much RE).
- Lignite availability (added 2026-10-26): each TSO node's lignite blocks are capped at the highest hourly SMARD
  lignite output of the node in that month (maintenance in spring/summer, outages), as a share of the node's EWI
  lignite capacity (never above 1).
- Monthly fuel and CO2 prices (added 2026-10-25): EWI uses one fuel and CO2 price for the whole year. Here every
  block's marginal cost is recomputed per month of 2025 with the EWI formula
  MC = fuel / efficiency + EUA × emission factor / efficiency + other variable cost, using the real monthly TTF gas
  price (× 1.11 Hs→Hi, + 0.50 transport, as EWI), South African coal scaled to the API2 level (× 14.30 / 13.44,
  + 1.25 transport) and the monthly EUA auction price (data/processed/fuel_co2_prices_monthly.csv). Each block's
  efficiency is recovered from its EWI cost (each EWI plant type has exactly one fuel). Lignite, oil, other and
  waste keep the EWI fuel price (no monthly market price).
- Unit commitment (2026-11-06): lignite plants and coal / CCGT blocks switch on and off (UC_TYPES, uc_params), with
  part-load costs; the CHP floor is a sum rule per TSO node and fuel.

Grid reserve and capacity reserve are not in the market (they are added for upward redispatch in n1_redispatch.py).

Sources: data/processed/grid/{smard_nodes_hourly_2025, plants_clusters_2025, cluster_shares}.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

pypsa.options.api.legacy_string_dtype = False

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"

FIXED = ["wind_onshore", "wind_offshore", "solar", "biomass", "hydro", "other_renewable", "pumped_storage"]
CONVENTIONAL = ["lignite", "hard_coal", "gas", "other_conventional"]  # SMARD series the model replaces
GERMAN_BUS = "DE"  # the market's one German node (see the module docstring)
MUSTRUN_WINDOW = 24  # hours; CHP must-run floor = rolling minimum of actual generation over this window (was 168)
GAS_TYPES = ["CCGT", "OCGT"]
MUSTRUN_TYPES = {"gas": GAS_TYPES, "hard_coal": ["Coal"]}  # SMARD series -> EWI plant types with a CHP floor
UC_TYPES = ["Lignite", "Coal", "CCGT"]  # unit commitment (2026-11-02, Lukas): OCGT and oil stay flexible
CURTAILABLE = ["wind_onshore", "wind_offshore", "solar"]  # curtailable in the redispatch; under unit commitment
# also in the market, where they stop on their own at UC_CURTAIL_BID (Lukas 2026-11-06: "wind and solar should stop
# on their own in the market at -1 euro"; real 2025: 576 negative hours, only 43 below -40 €/MWh); 0 €/MWh since
# 2026-12-03 (Lukas: "change to 0", with the rerun of the 2026-12-01 batch)
UC_CURTAIL_BID = 0.0  # €/MWh
# Extra wind/solar offer of the unit-commitment market (Lukas 2026-11-06: "when I only have what was fed in I don't
# have what was bid"): SMARD is what the market accepted; in hours with negative prices part of the offer stopped on
# its own. Estimated from the TSOs' day-ahead forecast (fetch_entsoe_forecast.py), calibrated per TSO area, month and
# technology in hours with real price > OFFER_CALIB_PRICE, and added only in hours with real price <= OFFER_PRICE_MAX
# (Lukas chose this rule: precise, but the low prices are then partly built into the input, so the price check is
# not independent there; at normal prices the forecast is only noise, ±2 GW)
OFFER_PRICE_MAX = 0.0  # €/MWh
OFFER_CALIB_PRICE = 20.0  # €/MWh

# Neighbour price curves (Lukas 2026-11-08; with the price-gap rule below since 2026-11-09 = neighbours="spread"; git
# tag before-dynamic-borders = the model with fixed flows only): every neighbour price zone except LU (same bidding
# zone as Germany) sells imports and buys exports at its real day-ahead price instead of injecting its measured flow.
# The curve is anchored at the real hour: at the measured flow the zone's price is its real price; each NB_STEP_MW more
# import costs NB_SLOPE €/MWh per GW more, each NB_STEP_MW less import (or more export) earns that much less. Exchange
# limit per zone: AC tie rating × NB_AC_LIMIT + HVDC rating, never below the hour's measured flow. The residual
# (losses, unmetered generation) and LU stay fixed
NB_PRICES = GRID / "neighbour_prices_2025.csv"  # fetch_neighbour_prices.py (ENTSO-E A44, SDAC auction)
NB_SLOPE = 40.0  # €/MWh per GW, every border (Lukas set it for the twin 2026-11-03; per-country slopes open)
NB_STEPS, NB_STEP_MW = 12, 500.0  # ±6 GW around the measured flow
NB_AC_LIMIT = 0.7  # usable share of the AC tie rating (as the grid's 70 %); HVDC links at their full rating
NB_ZONE_OF = {("DK", "AC"): "DK1", ("DK", "DC"): "DK2", ("NO", "DC"): "NO2", ("SE", "DC"): "SE4"}  # else = country
NB_FIXED = ["LU"]
# Price-gap rule (neighbours="spread", Lukas 2026-11-09, option A): in the coupled day-ahead market two zones only end
# with different prices when the capacity between them is used up, so a real price gap marks the measured flow as the
# most that went in the gap's direction. Where the neighbour was dearer than DE_LU by more than NB_SPREAD_TOL, Germany
# may export at most the measured flow (it may import more); where it was cheaper, Germany may import at most the
# measured flow. Hours with equal prices keep the full curve. Where the measured physical flow ran against the gap
# (loop flows, flow-based coupling), the cap in the gap's direction is 0 (Lukas 2026-11-20: the rule caps, it never
# forces a flow; until then it fixed the exchange at the measured flow there, so the model imported from neighbours
# dearer than Germany and exported to cheaper ones). With nothing forcing a flow, the market only imports where the
# neighbour's curve price is at most the German price and only exports where it is at least the German price
NB_SPREAD_TOL = 0.01  # €/MWh: any gap at the published two-decimal precision
NB_CARRIERS = ["nb_step"]  # generators that are no German plants (left out of the conventional dispatch)

# EWI Merit-Order Tool 2025 defaults (documentation tables 1-6, as in plot_merit_order.py), per EWI plant type
EWI_EUA = 69.35  # €/t CO2
EWI_FUEL = {"Lignite": 3.10, "Coal": 14.30 + 1.25, "CCGT": 40.19 + 0.50, "OCGT": 40.19 + 0.50, "Oil": 95.59 + 0.30,
            "Other": 95.59, "Waste": 0.0}  # €/MWh_th incl. transport
EMISSION = {"Lignite": 0.404, "Coal": 0.337, "CCGT": 0.201, "OCGT": 0.201, "Oil": 0.28, "Other": 0.214, "Waste": 0.0}
OTHER_VAR = {"Lignite": 1.7, "Coal": 1.3, "CCGT": 1.5, "OCGT": 1.0, "Oil": 1.0, "Other": 1.0, "Waste": 1.0}
HS_TO_HI = 1.11  # TTF is quoted on the gross calorific value; EWI's gas price = 2025 TTF mean × 1.11
COAL_TO_API2 = 14.30 / 13.44  # EWI API2 vs. World Bank South African coal, H2 2024 - H1 2025 (fetch_fuel_co2_prices.py)
GAS_TRANSPORT, COAL_TRANSPORT = 0.50, 1.25


def monthly_fuel_prices(year: int = 2025) -> pd.DataFrame:
    """Fuel incl. transport (€/MWh_th) and EUA (€/t) per month 1-12, from fetch_fuel_co2_prices.py."""
    m = pd.read_csv(ROOT / "data" / "processed" / "fuel_co2_prices_monthly.csv", index_col="month")
    m = m[m.index.str.startswith(str(year))]
    assert len(m) == 12 and m.notna().all().all(), f"monthly fuel prices for {year} incomplete"
    m.index = m.index.str[5:].astype(int)
    return pd.DataFrame({"gas": m["gas_ttf_eur_mwh"] * HS_TO_HI + GAS_TRANSPORT,
                         "coal": m["coal_sa_eur_mwh"] * COAL_TO_API2 + COAL_TRANSPORT,
                         "eua": m["eua_eur_t"]})


def monthly_costs(blocks: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Marginal cost (€/MWh) per month (rows) and block (columns), with each block's efficiency taken from its EWI
    cost: efficiency = (fuel + EUA × emission factor) / (cost − other variable cost)."""
    kind = blocks["type"]
    fuel, ef, ov = kind.map(EWI_FUEL), kind.map(EMISSION), kind.map(OTHER_VAR)
    eta = (fuel + EWI_EUA * ef) / (blocks["marginal_cost_EUR_MWh"] - ov)
    month_fuel = pd.DataFrame({b: fuel[b] for b in blocks.index}, index=prices.index)
    month_fuel.loc[:, kind.isin(GAS_TYPES).values] = prices[["gas"]].values
    month_fuel.loc[:, (kind == "Coal").values] = prices[["coal"]].values
    cost = (month_fuel + prices["eua"].values[:, None] * ef.values) / eta.values + ov.values
    waste = (kind == "Waste").values  # no fuel cost and no CO2 in EWI: cost = other variable cost
    cost.loc[:, waste] = blocks.loc[waste, "marginal_cost_EUR_MWh"].values
    return cost


def node_series() -> pd.DataFrame:
    """SMARD hourly series per TSO node, columns (series, node)."""
    smard = pd.read_csv(GRID / "smard_nodes_hourly_2025.csv", parse_dates=["time"])
    smard["time"] = smard["time"].dt.tz_localize(None)  # PyPSA needs naive timestamps; all times are UTC
    return smard.pivot_table(index="time", columns=["series", "node"], values="MW")


def bus_nodes() -> pd.Series:
    """Cluster or zone piece -> TSO node it lies in."""
    node = pd.read_csv(GRID / "clusters.csv").set_index("cluster")["node"]
    pieces = GRID / "zone_piece_shares.csv"  # zone pieces "<cluster>|<zone>" (zone_pieces.py): node of their cluster
    if pieces.exists():
        p = pd.Index(pd.read_csv(pieces, usecols=["piece"])["piece"].unique())
        node = pd.concat([node, pd.Series(node[p.str.split("|", regex=False).str[0]].values, index=p)])
    return node


CURTAILMENT_NTP = GRID / "re_curtailment_ntp_hourly_2025.csv"  # re_curtailment_ntp.py
# ERA5 output per cluster (re_era5_profiles.py), used for the hourly split of wind/solar within each TSO area
RE_ERA5 = GRID / "re_era5_clusters_2025.csv"
RE_ERA5_MIN = 0.01  # an hour uses the ERA5 split only where ERA5 has >= 1 % of the area's capacity, else fixed shares


def era5_split(clusters: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """Wind/solar per cluster with an hourly split from ERA5 (Lukas 2026-11-06: "more there where they are produced";
    ERA5 for onshore, offshore and solar, SMARD totals fixed): in every hour and TSO area (TenneT as a whole, so
    North/South follows the weather too) each cluster gets its share of the area's unscaled ERA5 output times the
    area's SMARD value. Hours where ERA5 has less than RE_ERA5_MIN of the area's capacity (dawn, dusk, calm) keep the
    fixed capacity shares. The area totals are unchanged in every hour."""
    era5 = pd.read_csv(RE_ERA5, index_col=0, parse_dates=True).reindex(clusters.index)
    cap = pd.read_csv(GRID / "re_capacity_clusters_2025.csv").set_index(["technology", "cluster"])["MW"]
    out = clusters.copy()
    for tech in CURTAILABLE:
        cols = clusters[tech].columns
        node_area = tso_of(series[tech].columns)
        for a, cl in cols.groupby(tso_of(cols)).items():
            total = series[tech][node_area.index[node_area == a]].sum(axis=1)
            e = era5.reindex(columns=[f"{tech} {c}" for c in cl]).fillna(0.0).set_axis(cl, axis=1)
            esum = e.sum(axis=1)
            ok = esum >= RE_ERA5_MIN * cap.reindex([(tech, c) for c in cl]).fillna(0.0).sum()
            split = e.div(esum.where(ok), axis=0).mul(total, axis=0)
            fixed = clusters[tech][cl]
            out[[(tech, c) for c in cl]] = np.where(ok.values[:, None], split.values, fixed.values)
    return out


def read_inputs(add_back: bool = True, era5: bool = True, zones: str | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hourly series per cluster (columns series, cluster), plants with their cluster in column node, and the
    cluster borders (used by zone_pieces.py).

    With add_back (default since 2026-10-28, decided by Lukas), the real renewable curtailment of
    the TSOs (Netztransparenz, re_curtailment_ntp.py) is added back onto the SMARD wind and solar feed-in, which is
    after curtailment: the market then sees the feed-in before redispatch. With era5 (default since 2026-11-06,
    decided by Lukas) wind and solar are split over the clusters hour by hour from ERA5 weather (era5_split) instead of
    one fixed capacity share; the curtailment added back stays on its own clusters. With zones (a zone configuration,
    ) the clusters cut by a zone border are split into zone pieces (zone_pieces.py): series,
    plants and lines per piece."""
    series = node_series()
    # every node series shared over the node's clusters with one fixed share (assign_clusters.py)
    shares = pd.read_csv(GRID / "cluster_shares.csv")
    shares = shares[[(s, nd) in series.columns for s, nd in zip(shares["series"], shares["node"])]]
    values = series[list(zip(shares["series"], shares["node"]))].values * shares["share"].values
    clusters = pd.DataFrame(values, index=series.index,
                            columns=pd.MultiIndex.from_arrays([shares["series"], shares["cluster"]],
                                                              names=["series", "node"]))
    if era5:
        if RE_ERA5.exists():
            clusters = era5_split(clusters, series)
        else:
            print(f"WARNING: {RE_ERA5.name} missing (re_era5_profiles.py): wind/solar with fixed cluster shares")
    if add_back and CURTAILMENT_NTP.exists():
        c = pd.read_csv(CURTAILMENT_NTP, parse_dates=["time_utc"]).pivot_table(
            index="time_utc", columns=["tech", "cluster"], values="MW", aggfunc="sum")
        c = c.reindex(clusters.index, fill_value=0.0).fillna(0.0)
        c.columns = c.columns.set_names(["series", "node"])
        clusters = clusters.add(c, fill_value=0.0)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    plants = plants.assign(tso_node=plants["node"], node=plants["cluster"])
    borders = pd.read_csv(GRID / "border_capacities_clusters.csv")
    if zones is not None:
        from zone_pieces import split_borders, split_plants, split_series
        clusters = split_series(clusters, zones)
        plants = split_plants(plants, zones)
        borders = split_borders(borders, zones, clusters["load"])
    return clusters, plants, borders


def chp_floor(series: pd.DataFrame, window: int = MUSTRUN_WINDOW, fuel: str = "gas") -> pd.DataFrame:
    """Must-run generation of one fuel per node and hour [MW]: rolling minimum of its actual SMARD generation."""
    return series[fuel].rolling(window, center=True, min_periods=1).min()


def block_label(units: pd.DataFrame, split_lignite: bool = False) -> pd.Series:
    """Block name without the bus: "<type> <cost>"; with split_lignite (unit commitment) located lignite units get
    their own block "<type> <cost> | <unit>", so each lignite plant has its own on/off status. Used by
    conventional_blocks and by n1_redispatch.py, which must name the blocks the same way."""
    label = units["type"] + " " + units["marginal_cost_EUR_MWh"].round(2).astype(str)
    if split_lignite:
        own = (units["type"] == "Lignite") & (units["node"] != "unlocated")
        label = label.where(~own, label + " | " + units["unit"].astype(str))
    return label


def conventional_blocks(plants: pd.DataFrame, role: str, load_share: pd.Series,
                        split_lignite: bool = False) -> pd.DataFrame:
    """EWI plants of one role per bus × type × cost; units without location spread by load share.
    split_lignite: one block per located lignite unit (unit commitment)."""
    units = plants[plants["role"] == role]
    units = units.assign(label=block_label(units, split_lignite))
    located = units[units["node"] != "unlocated"]
    spread = units[units["node"] == "unlocated"]
    spread = pd.concat([spread.assign(node=bus, p_nom_MW=spread["p_nom_MW"] * share)
                        for bus, share in load_share.items()])
    blocks = (pd.concat([located, spread])
              .groupby(["node", "type", "marginal_cost_EUR_MWh", "label"], as_index=False)["p_nom_MW"].sum())
    blocks.index = blocks["node"] + " " + blocks["label"]
    return blocks.drop(columns="label")


def real_day_ahead(snapshots: pd.DatetimeIndex) -> pd.Series:
    """Real day-ahead price DE-LU 2025 [€/MWh] per hour (UTC; 15-min products since Oct 2025 averaged to hours)."""
    s = pd.read_csv(ROOT / "data" / "raw" / "wholesale_DE-LU.csv", index_col=0).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True).tz_localize(None)
    return s.resample("h").mean().reindex(snapshots)


def tso_of(buses: pd.Index) -> pd.Series:
    """TSO control area of a node or cluster name (TenneT_North_3 -> TenneT, Amprion_4 -> Amprion)."""
    return pd.Series(buses.str.replace(r"_(North|South)", "", regex=True).str.split("_").str[0], index=buses)


def re_offer_extra(series: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Wind/solar offered but not fed in, MW per hour and bus, per technology (see OFFER_PRICE_MAX): per TSO area,
    max(0, calibrated day-ahead forecast - feed-in) in hours with real price <= OFFER_PRICE_MAX, else 0; clipped per
    area and technology (Lukas 2026-11-06: less than the feed-in cannot have been offered, more can have been offered
    and declined; an upper estimate, since upward forecast errors count too: 2.6 TWh in 2025, netted 1.8). Feed-in =
    the model's input (SMARD + the TSOs' grid curtailment added back), so nothing is counted twice. Shared over the
    area's buses in proportion to their feed-in in that hour (their yearly feed-in where the hour has none)."""
    fc = pd.read_csv(GRID / "entsoe_re_forecast_2025.csv", index_col=0, parse_dates=True).reindex(series.index)
    price = real_day_ahead(series.index)
    calib, offer = (price > OFFER_CALIB_PRICE).values, (price <= OFFER_PRICE_MAX).values
    month = series.index.month
    out = {}
    for tech in CURTAILABLE:
        feed = series[tech].clip(lower=0)
        area = tso_of(feed.columns)
        extra = pd.DataFrame(0.0, index=series.index, columns=feed.columns)
        for a, cols in feed.columns.groupby(area).items():
            if f"{a} {tech}" not in fc:
                continue
            f, v = fc[f"{a} {tech}"], feed[cols].sum(axis=1)
            ok = calib & (f > 0).values
            ratio = (v[ok].groupby(month[ok]).sum() / f[ok].groupby(month[ok]).sum()).reindex(range(1, 13)).fillna(1.0)
            gap = (f * ratio.loc[month].values - v).clip(lower=0).where(offer, 0.0)
            share = feed[cols].div(v.where(v > 1), axis=0)
            share = share.fillna(feed[cols].sum() / max(feed[cols].sum().sum(), 1.0))
            extra[cols] = share.mul(gap, axis=0).values
        out[tech] = extra
    return out


def uc_params() -> pd.DataFrame:
    """Unit-commitment parameters per plant type (data/raw/grid/unit_commitment_params.csv): minimum load, minimum up
    and down times and start-up cost from PyPSA-Eur's data/unit_commitment.csv (sources DIW Discussion Paper 1540,
    IRENA 2019, Agora Energiewende 2017; Lukas 2026-11-06: per type from the literature for now); the part-load share
    is still a placeholder."""
    return pd.read_csv(ROOT / "data" / "raw" / "grid" / "unit_commitment_params.csv", index_col="type")


def neighbour_zones(zones: str | None = None) -> pd.DataFrame:
    """Per neighbour price zone (index = zone as in NB_PRICES): its country, its share of the country's measured flow
    (DK1 / DK2 by tie rating), tie rating, exchange limit [MW] and the cluster with its largest ties (bookkeeping; with
    zones: the zone piece of the ties' German substations, zone_pieces.interconnectors)."""
    from zone_pieces import interconnectors
    ic = interconnectors(zones)
    ic = ic[~ic["country"].isin(NB_FIXED)].copy()
    ic["zone"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    ic["limit"] = ic["capacity_MW"] * np.where(ic["kind"] == "AC", NB_AC_LIMIT, 1.0)
    z = ic.groupby("zone").agg(country=("country", "first"), capacity_MW=("capacity_MW", "sum"),
                               limit_MW=("limit", "sum"))
    z["share"] = z["capacity_MW"] / z.groupby("country")["capacity_MW"].transform("sum")
    z["cluster"] = ic.groupby(["zone", "cluster"])["capacity_MW"].sum().groupby(level="zone").idxmax().str[1]
    return z


ZONE_FLOWS = GRID / "border_flows_zone_hourly_2025.csv"  # measured flow per Danish zone (fetch_entsoe_physical_flows.py)


def measured_by_zone(index: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Measured exchange per neighbour price zone [MW, + = import to Germany] (columns = neighbour_zones().index): the
    country's measured flow times the zone's tie share, except where it is measured per zone: DK1 / DK2 since
    2026-11-23 (Lukas: Denmark's two zones as two countries; DK2 = ENTSO-E Kontek flow, DK1 = Danish total - DK2)."""
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    nbz = neighbour_zones()
    out = pd.DataFrame({z: flows[r["country"]] * r["share"] for z, r in nbz.iterrows()})
    if ZONE_FLOWS.exists():
        zf = pd.read_csv(ZONE_FLOWS, index_col="time", parse_dates=["time"])
        for z in ("DK1", "DK2"):
            if z in out:
                out[z] = zf[z].reindex(out.index).values
    return out.reindex(index) if index is not None else out


def add_neighbour_curves(n: pypsa.Network, zones: str | None = None) -> None:
    """neighbours="spread" (see NB_SLOPE, NB_SPREAD_TOL): per neighbour price zone a bus with the measured import
    injected (a negative load), price steps around it and a link to Germany that carries the exchange (p0 > 0 = import
    to Germany), never more than the measured flow in the direction of the real price gap."""
    zones = neighbour_zones(zones)
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    flows = flows.reindex(n.snapshots)
    mz = measured_by_zone(n.snapshots)  # per price zone (DK1 / DK2 measured separately)
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=["time_utc"]).reindex(n.snapshots)
    assert flows[zones["country"].unique()].notna().all().all(), "measured flows missing for some hours"
    assert prices[[*zones.index, "DE_LU"]].notna().all().all(), "neighbour prices missing for some hours"
    for zone, z in zones.iterrows():
        node = f"NB {zone}"
        measured = mz[zone]  # MW, + = import to Germany
        n.add("Bus", node, v_nom=380, carrier="AC")
        n.add("Load", f"{node} measured", bus=node, carrier="nb_measured", p_set=-measured)
        limit = np.maximum(z["limit_MW"], measured.abs())  # the real flow always stays possible
        p_nom = float(limit.max())
        lo, hi = -limit, limit  # MW, + = import to Germany
        gap = prices[zone] - prices["DE_LU"]
        # neighbour dearer: export at most the measured export (0 if the measured flow was an import);
        # neighbour cheaper: import at most the measured import (0 if it was an export). Caps only, never forces
        lo = lo.where(gap <= NB_SPREAD_TOL, np.minimum(measured, 0.0))
        hi = hi.where(gap >= -NB_SPREAD_TOL, np.maximum(measured, 0.0))
        n.add("Link", f"{node} exchange", bus0=node, bus1=GERMAN_BUS, carrier="nb_exchange", p_nom=p_nom,
              p_max_pu=hi / p_nom, p_min_pu=lo / p_nom)
        for k in range(1, NB_STEPS + 1):
            d = NB_SLOPE * (k - 0.5) * NB_STEP_MW / 1000  # €/MWh above / below the real price
            n.add("Generator", f"{node} up{k}", bus=node, carrier="nb_step", p_nom=NB_STEP_MW,
                  marginal_cost=prices[zone] + d)
            n.add("Generator", f"{node} down{k}", bus=node, carrier="nb_step", p_nom=NB_STEP_MW, p_min_pu=-1.0,
                  p_max_pu=0.0, marginal_cost=prices[zone] - d)
    n.add("Carrier", ["nb_measured", "nb_exchange", "nb_step"])


def market_exchange(n: pypsa.Network, by: str = "country") -> pd.DataFrame:
    """Exchange chosen by the market [MW, + = import to Germany] (neighbours="spread"), per price zone (by="zone") or
    per country in the columns of border_flows_country_hourly_2025.csv (by="country": DK = DK1 + DK2)."""
    lk = n.links.index[n.links["carrier"] == "nb_exchange"]
    x = n.links_t.p0[lk]
    x.columns = [name[len("NB "):-len(" exchange")] for name in lk]
    if by == "zone":
        return x
    return x.T.groupby(neighbour_zones()["country"].loc[x.columns].values).sum().T


def curve_prices(n: pypsa.Network) -> pd.DataFrame:
    """Each neighbour price zone's price on its curve [€/MWh] (the dual of its market bus "NB <zone>"; columns = zones
    as in market_exchange(by="zone")): the price the neighbour reaches at the model's exchange. Lukas's rule
    (2026-11-20): no import where it is above the German (zone) price, no export where it is below."""
    lk = n.links.index[n.links["carrier"] == "nb_exchange"]
    zones = [name[len("NB "):-len(" exchange")] for name in lk]
    p = n.buses_t.marginal_price[[f"NB {z}" for z in zones]].copy()
    p.columns = zones
    return p


def node_imports(series: pd.DataFrame, exclude: tuple = (), zones: str | None = None) -> pd.DataFrame:
    """Net import per cluster (zones: zone piece) and hour [MW]: measured border flows where the interconnectors are
    + residual by load. exclude: countries whose measured flow is left out (neighbours="spread": the market chooses
    it)."""
    f = pd.read_csv(GRID / "border_flows_nodes_hourly_2025.csv", parse_dates=["time"])
    f["time"] = f["time"].dt.tz_localize(None)
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    from zone_pieces import interconnectors
    ic = interconnectors(zones)  # with zones: the piece of each tie's German substation
    cap = ic.groupby(["country", "cluster"])["capacity_MW"].sum()
    share = (cap / cap.groupby(level="country").transform("sum")).unstack("cluster", fill_value=0)
    buses = series["load"].columns
    measured = (flows @ share.loc[flows.columns]).reindex(columns=buses, fill_value=0)
    residual = f.pivot(index="time", columns="node", values="residual_MW").loc[measured.index]
    node_of = bus_nodes()
    load = series["load"].sum()
    within = load / load.groupby(node_of[load.index].values).transform("sum")
    imports = measured + residual[node_of[buses].values].values * within[buses].values
    raw = node_series()  # SMARD as published: the measured flows balance it (the added-back curtailment is not imported)
    generation = raw.drop(columns="load", level="series").T.groupby(level="node").sum().T
    total = raw["load"].sum(axis=1) - generation.sum(axis=1)
    assert np.allclose(imports.sum(axis=1).loc[total.index], total, atol=1), "border flows do not add up"
    if exclude:
        ex = list(exclude)
        imports = imports - (flows[ex] @ share.loc[ex]).reindex(columns=buses, fill_value=0)
    return imports.loc[series.index]


def build_network(neighbours: str = "spread", zones: str | None = None) -> pypsa.Network:
    """The market network (see the module docstring): one German node GERMAN_BUS with every load, feed-in, net import
    and plant block of the 34 clusters on it (zones: of the zone pieces); each keeps its cluster / piece in the column
    "location". neighbours: "spread" = the neighbour price zones except LU trade at their real price with the price-gap
    rule (main model); "measured" = every cross-border flow fixed at its measured value (comparison, suffix _nbfixed)."""
    assert neighbours in ("measured", "spread"), neighbours
    series, plants, _ = read_inputs(zones=zones)  # zones: clusters cut by a zone border in pieces
    locs = list(series["load"].columns)
    n = pypsa.Network()
    n.set_snapshots(series.index)
    n.add("Bus", GERMAN_BUS, x=10.45, y=51.16, v_nom=380, carrier="AC")
    where = {}  # component -> cluster / zone piece

    load = series["load"][locs]
    load_share = load.sum() / load.sum().sum()
    names = [f"{loc} load" for loc in locs]
    n.add("Load", names, bus=GERMAN_BUS, p_set=load.set_axis(names, axis=1))
    n.loads["location"] = pd.Series(locs, index=names)

    def add_fixed(name: str, carrier: str, loc: str, profile: pd.Series) -> None:
        p_nom = max(profile.abs().max(), 1.0)
        n.add("Generator", name, bus=GERMAN_BUS, carrier=carrier, p_nom=p_nom, marginal_cost=0.0,
              p_max_pu=profile / p_nom, p_min_pu=profile / p_nom)
        where[name] = loc

    for tech in FIXED:
        for loc in series[tech].columns:  # only where the series exists (e.g. no offshore wind in Amprion)
            if series[tech][loc].abs().max() > 0:
                add_fixed(f"{loc} {tech}", tech, loc, series[tech][loc])

    curve_countries = tuple(neighbour_zones()["country"].unique()) if neighbours != "measured" else ()
    imports = node_imports(series, exclude=curve_countries, zones=zones)
    for loc in locs:
        add_fixed(f"{loc} net_import", "net_import", loc, imports[loc])

    blocks = conventional_blocks(plants, "market", load_share, split_lignite=True)
    n.add("Generator", blocks.index, bus=GERMAN_BUS, carrier=blocks["type"], p_nom=blocks["p_nom_MW"],
          marginal_cost=blocks["marginal_cost_EUR_MWh"])
    where.update(blocks["node"].to_dict())
    n.generators["location"] = n.generators.index.map(where)
    # unit commitment (MILP, decided by Lukas 2026-11-02) for lignite plants and coal / CCGT blocks: on/off status,
    # minimum load when on, minimum up and down times, start-up cost. Solved day by day with the next day as
    # look-ahead (market_run.solve_uc); each plant starts the year (or a test month) free: off long enough, may start
    # at once; later days carry the on/off history of the days before
    par = uc_params()
    uc = blocks[blocks["type"].isin(UC_TYPES)]
    g = n.generators
    g.loc[uc.index, "committable"] = True
    g.loc[uc.index, "p_min_pu"] = uc["type"].map(par["min_load_pu"]).values
    g.loc[uc.index, "min_up_time"] = uc["type"].map(par["min_up_h"]).values
    g.loc[uc.index, "min_down_time"] = uc["type"].map(par["min_down_h"]).values
    g.loc[uc.index, "start_up_cost"] = (uc["type"].map(par["start_up_cost_EUR_per_MW"]) * uc["p_nom_MW"]).values
    g.loc[uc.index, "up_time_before"] = 0
    g.loc[uc.index, "down_time_before"] = 10_000
    n.meta["chp_floor"] = []  # sum rules, added in market_run.solve_uc
    # wind and solar may stop in the market at UC_CURTAIL_BID (output between 0 and the measured feed-in, at a cost of
    # the bid per MWh produced): with plants held at minimum load, a surplus is curtailed and the bid sets the price.
    # All of them bid the same, so where the solver curtails is arbitrary; n1_redispatch shares the hourly total out in
    # proportion to the feed-in. SMARD feed-in is already after the real market curtailment, so the model curtails
    # only on top of it
    re = g.index[g["carrier"].isin(CURTAILABLE)]
    n.generators_t.p_min_pu[re] = n.generators_t.p_min_pu[re].clip(upper=0.0)
    g.loc[re, "marginal_cost"] = UC_CURTAIL_BID
    # offer = feed-in + what stopped at low prices (re_offer_extra): the market may produce up to the offer
    extra = re_offer_extra(series)
    offer = {name: series[tech][loc].clip(lower=0) + extra[tech][loc]
             for name, loc, tech in zip(re, g.loc[re, "location"], g.loc[re, "carrier"])}
    offer = pd.DataFrame(offer)
    g.loc[re, "p_nom"] = offer.max().clip(lower=1.0).values
    n.generators_t.p_max_pu[re] = offer / g.loc[re, "p_nom"]
    n.meta["re_offer_extra"] = sum(e.sum(axis=1) for e in extra.values())  # MW per hour, Germany

    cost = monthly_costs(blocks, monthly_fuel_prices())
    n.generators_t.marginal_cost[blocks.index] = cost.loc[n.snapshots.month].values
    # part-load costs (Lukas 2026-11-05: "less output -> each MWh dearer, near full load cheaper"): a share s of the
    # full-load fuel + CO2 cost is a stand-by cost per hour while on (no-load fuel), the rest the marginal cost. Full
    # load costs the same as before; at minimum load the cost per MWh is higher by s / min load − s.
    s = uc["type"].map(par["no_load_share"]).values
    full = n.generators_t.marginal_cost[uc.index]
    n.generators_t.stand_by_cost[uc.index] = full * (s * uc["p_nom_MW"].values)  # €/h while on
    n.generators_t.marginal_cost[uc.index] = full * (1 - s)  # €/MWh

    node_of_loc = bus_nodes()
    for fuel in ("gas", "hard_coal"):
        # CHP floor per TSO node from its SMARD series (option b, Lukas 2026-11-02, "CHP plants have to run for heat"):
        # a sum rule per TSO node and fuel over its blocks of that fuel; which blocks stay on to cover it is the
        # model's choice (each block keeps its own status). SMARD hard coal includes plants outside the market (grid
        # reserve), so the floor is never above the node's market capacity
        floor_node = chp_floor(node_series(), MUSTRUN_WINDOW, fuel)
        units = blocks[blocks["type"].isin(MUSTRUN_TYPES[fuel])]
        cap = units.groupby("node")["p_nom_MW"].sum()
        node_of = node_of_loc[cap.index]
        floor = floor_node[node_of.values] * (cap / cap.groupby(node_of.values).transform("sum")).values
        floor.columns = cap.index
        if fuel != "gas":
            floor = floor.clip(upper=cap, axis=1)
        assert (floor.max() <= cap + 1e-6).all(), f"must-run floor above the {fuel} capacity of a location"
        node_floor = floor.T.groupby(node_of.values).sum().T
        node_of_block = node_of_loc[units["node"]].values
        for node in node_floor.columns:
            gens = list(units.index[node_of_block == node])
            n.meta["chp_floor"].append((f"chp_floor {fuel} {node}", gens, node_floor[node]))

    # lignite availability: each TSO node's lignite blocks capped at the node's highest hourly SMARD lignite output in
    # that month (maintenance, outages), as a share of its lignite capacity (never above 1)
    smard = node_series()["lignite"]
    top = smard.groupby(smard.index.month).transform("max")
    lig = blocks[blocks["type"] == "Lignite"]
    node_of = node_of_loc[lig["node"]].values
    cap_node = lig.groupby(node_of)["p_nom_MW"].sum()
    ratio = (top.reindex(columns=cap_node.index, fill_value=0) / cap_node).clip(upper=1)  # no SMARD lignite -> 0
    n.generators_t.p_max_pu[lig.index] = ratio[node_of].values

    n.add("Carrier", ["AC", *FIXED, "net_import", *blocks["type"].unique()])
    if neighbours != "measured":
        add_neighbour_curves(n, zones=zones)
    return n


if __name__ == "__main__":
    n = build_network()
    gen = n.generators
    conv = gen[~gen.carrier.isin(FIXED + ["net_import"] + NB_CARRIERS)]
    print(f"{len(n.buses)} buses, {len(gen)} generators ({len(conv)} conventional), {len(n.snapshots)} hours")
    print(f"conventional market capacity {conv.p_nom.sum() / 1e3:.2f} GW")
    print(conv.pivot_table(index="location", columns="carrier", values="p_nom", aggfunc="sum").div(1e3).round(2))
