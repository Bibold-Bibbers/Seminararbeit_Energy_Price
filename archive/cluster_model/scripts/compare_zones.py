"""Grid model step 5: compare the status quo (one zone), two zones (DE2) and the nodal benchmark.

Per case (critical-line limit --margin, default 80 %):
- market: load-weighted price north / south, hours with different prices, generation cost (fuel + CO₂), market
  curtailment (zonal and nodal: wind and solar bid at −46 €/MWh)
- redispatch afterwards (none for nodal): volumes and cost at the model's fuel prices and at the TSOs' calculatory
  prices (as validate_bnetza.py); compensation for curtailed wind and solar
- total cost = generation cost + market curtailment + redispatch (demand is fixed, so a lower total cost is a
  welfare gain; the difference between zonal and status quo is the efficiency effect of the split)
- who pays: consumers' cost of energy = Σ price × load per zone (excl. redispatch, which reaches consumers via grid
  fees); congestion rent of the zonal case = transfer × (price south − price north), collected by the TSOs

Outputs: data/processed/grid/zones_comparison_2025{_margin70}.csv and a printed table.

Run:  .venv/bin/python scripts/grid/compare_zones.py [--margin 0.7]   (after zones.py zonal / nodal and
      redispatch.py --level clusters --critical-lines at the same margin)
"""

import argparse
import logging

import pandas as pd
from market_run import solve
from network import FIXED, GRID, build_network
from redispatch import CRITICAL_MARGIN, CURTAIL_COST
from validate_bnetza import calculatory_prices
from zones import suffix_for, zones

PERIOD = "2026-10-01"  # TSO calculatory prices 2026/27 (newest; see validate_bnetza.py)


def status_quo_market() -> pd.DataFrame:
    n = build_network(level="clusters")
    solve(n)
    gen = n.generators
    conv = gen.index[~gen["carrier"].isin(FIXED + ["net_import"])]
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")[conv]
    price = n.buses_t.marginal_price.iloc[:, 0]
    load = n.loads_t.p_set.T.groupby(n.loads["bus"].map(zones())).sum().T
    return pd.DataFrame({"price_north": price, "price_south": price, "load_north_MW": load["north"],
                         "load_south_MW": load["south"],
                         "generation_cost_EUR": (n.generators_t.p[conv] * mc).sum(axis=1),
                         "market_curtailment_MW": 0.0, "transfer_north_to_south_MW": 0.0})


def redispatch(suffix: str) -> dict:
    s = pd.read_csv(GRID / f"redispatch_summary_2025{suffix}.csv", header=[0, 1], index_col=0).loc["Germany"]
    calc = calculatory_prices().loc[PERIOD]
    up, down, cur = s[("TWh", "up")] + s[("TWh", "grid_reserve")], s[("TWh", "down")], s[("TWh", "curtail")]
    fuel = (s[("EUR", "up")] + s[("EUR", "grid_reserve")] + s[("EUR", "down")]) / 1e6
    return {"redispatch_up_TWh": up, "redispatch_down_TWh": down, "redispatch_curtail_TWh": cur,
            "redispatch_plants_fuel_mEUR": fuel,
            "redispatch_plants_tso_prices_mEUR": up * calc["redispatch_cost_positive"]
            + down * calc["redispatch_cost_negative"],
            "redispatch_curtail_mEUR": s[("EUR", "curtail")] / 1e6}


def market_metrics(h: pd.DataFrame, curtail_cost_eur: float = 0.0) -> dict:
    ln, ls = h["load_north_MW"], h["load_south_MW"]
    split = (h["price_south"] - h["price_north"]).abs() > 0.01
    rent = (h["transfer_north_to_south_MW"] * (h["price_south"] - h["price_north"])).sum() / 1e6
    return {"price_north_EUR_MWh": (h["price_north"] * ln).sum() / ln.sum(),
            "price_south_EUR_MWh": (h["price_south"] * ls).sum() / ls.sum(),
            "hours_split": int(split.sum()),
            "generation_cost_mEUR": h["generation_cost_EUR"].sum() / 1e6,
            "market_curtail_TWh": h["market_curtailment_MW"].sum() / 1e6,
            "market_curtail_mEUR": curtail_cost_eur / 1e6,
            "consumer_cost_north_mEUR": (h["price_north"] * ln).sum() / 1e6,
            "consumer_cost_south_mEUR": (h["price_south"] * ls).sum() / 1e6,
            "congestion_rent_mEUR": rent}


def main() -> None:
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("linopy").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=float, default=CRITICAL_MARGIN)
    args = parser.parse_args()
    sfx = suffix_for(args.margin)

    cases = {}
    sq = status_quo_market()
    cases["status quo (one zone)"] = {**market_metrics(sq), **redispatch(f"{sfx}_clusters_critical")}
    zh = pd.read_csv(GRID / f"zonal_market_hourly_2025{sfx}.csv", index_col=0, parse_dates=True)
    cases["two zones (DE2)"] = {**market_metrics(zh, zh["market_curtailment_MW"].sum() * CURTAIL_COST),
                                **redispatch(f"{sfx}_clusters_critical_zonal")}
    nh = pd.read_csv(GRID / f"nodal_market_hourly_2025{sfx}.csv", index_col=0, parse_dates=True)
    load = sq[["load_north_MW", "load_south_MW"]]
    cases["nodal (benchmark)"] = {
        "price_north_EUR_MWh": nh["consumer_cost_north_EUR"].sum() / load["load_north_MW"].sum(),
        "price_south_EUR_MWh": nh["consumer_cost_south_EUR"].sum() / load["load_south_MW"].sum(),
        "generation_cost_mEUR": nh["generation_cost_EUR"].sum() / 1e6,
        "market_curtail_TWh": nh["curtailment_MW"].sum() / 1e6,
        "market_curtail_mEUR": nh["curtailment_cost_EUR"].sum() / 1e6,
        "consumer_cost_north_mEUR": nh["consumer_cost_north_EUR"].sum() / 1e6,
        "consumer_cost_south_mEUR": nh["consumer_cost_south_EUR"].sum() / 1e6,
        **{k: 0.0 for k in ["redispatch_up_TWh", "redispatch_down_TWh", "redispatch_curtail_TWh",
                            "redispatch_plants_fuel_mEUR", "redispatch_plants_tso_prices_mEUR",
                            "redispatch_curtail_mEUR"]}}
    t = pd.DataFrame(cases)
    t.loc["total_cost_fuel_mEUR"] = t.loc[["generation_cost_mEUR", "market_curtail_mEUR",
                                           "redispatch_plants_fuel_mEUR", "redispatch_curtail_mEUR"]].sum()
    t.loc["total_cost_vs_status_quo_mEUR"] = t.loc["total_cost_fuel_mEUR"] - t.at["total_cost_fuel_mEUR",
                                                                                  "status quo (one zone)"]
    t.loc["consumer_cost_total_mEUR"] = t.loc[["consumer_cost_north_mEUR", "consumer_cost_south_mEUR"]].sum()
    t.index.name = "metric"
    t.round(2).to_csv(GRID / f"zones_comparison_2025{sfx}.csv")
    pd.set_option("display.width", 200)
    print(f"critical-line limit {args.margin:.0%}\n" + t.round(1).to_string())


if __name__ == "__main__":
    main()
