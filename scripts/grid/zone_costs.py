"""Total cost per zone setup 2025 (main model; first as a scratch check 2026-11-10, script since the final runs).

Per setup (one zone = the main model's market; zone runs = zonal_uc.py with the dynamic neighbour split):
- German plants: fuel + CO2 of the market dispatch (marginal cost per block and hour) and start / stand-by costs
  (on/off status of the unit-commitment blocks)
- net imports: per neighbour price zone the real day-ahead price x the market's exchange (+ = import) plus the area
  of its step curve beyond the measured flow (network.NB_SLOPE, the price the market paid for deviating); DK split
  into DK1 / DK2 by the measured-flow shares (the caches keep the exchange per country)
- redispatch net: up + down saving + grid reserve + curtailment compensation (46 EUR/MWh), shedding penalty left out
  (n1_redispatch_summary)
- system cost = market + redispatch; also without the curtailment compensation (a transfer: the curtailed energy is
  replaced by redispatch up, already counted)
- consumers: zone price x zone load + redispatch net (grid fees); the congestion rent between zones is not counted
Wind/solar count at zero cost; LU and the residual stay at their measured values in every setup.
Output: data/processed/grid/zone_costs_2025.csv (m EUR per year, one row per setup)
Run:  .venv/bin/python scripts/grid/zone_costs.py   (~20 s)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from network import (GRID, NB_PRICES, NB_SLOPE, NB_STEP_MW, NB_STEPS, build_network,  # noqa: E402
                     neighbour_zones, read_inputs)
from zonal_fb import cluster_zones  # noqa: E402

SETUPS = {"one zone": "", "DE2": "z2", "DE3": "z3_entsoe", "3 TSO": "z3_tso", "DE4": "z4_entsoe", "4 TSO": "z4_tso"}
RUN = "_n1lim120_n1v380"


def premium(dev: np.ndarray) -> np.ndarray:
    """Area between the step curve and the real price for a deviation |dev| MW from the measured flow [EUR/h]."""
    d_k = np.array([NB_SLOPE * (k - 0.5) * NB_STEP_MW / 1000 for k in range(1, NB_STEPS + 1)])
    filled = np.clip(np.abs(dev)[..., None] - NB_STEP_MW * np.arange(NB_STEPS), 0, NB_STEP_MW)
    return (filled * d_k).sum(axis=-1)


def main() -> None:
    n = build_network(level="clusters", lignite_cap="monthly", unit_commitment=True, neighbours="spread")
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")
    gen = n.generators
    load = read_inputs("clusters")[0]["load"]
    nz = neighbour_zones()
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=["time_utc"]).reindex(n.snapshots)
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time",
                        parse_dates=["time"]).reindex(n.snapshots)
    rows = {}
    for label, cfg in SETUPS.items():
        d = np.load(GRID / f"market_uc_nbspread{'_' + cfg if cfg else ''}_2025.npz", allow_pickle=True)
        blocks = list(d["blocks"])
        fuel = (d["p"] * mc[blocks].values).sum()
        st = pd.DataFrame(d["status"], columns=d["uc"])
        starts = (st.diff().clip(lower=0).fillna(0) * gen.loc[st.columns, "start_up_cost"].values).values.sum()
        standby = (st.values * gen.loc[st.columns, "stand_by_cost"].values).sum() if "stand_by_cost" in gen else 0.0
        countries = list(d["countries"])
        trade = prem = 0.0
        for zone, z in nz.iterrows():
            x = d["exchange"][:, countries.index(z["country"])] * z["share"]
            m = (flows[z["country"]] * z["share"]).values
            trade += (prices[zone].values * x).sum()
            prem += premium(x - m).sum()
        s = pd.read_csv(GRID / f"n1_redispatch_summary_2025{RUN}{'_' + cfg if cfg else ''}.csv", header=[0, 1],
                        index_col=0).loc["Germany", "mEUR_per_year"]
        rd = s["up"] + s["down"] + s["grid_reserve"] + s["curtail"]
        price = d["price"]
        if price.ndim == 1:
            bill = (price * load.sum(axis=1).values).sum()
        else:
            zl = load.T.groupby(cluster_zones(cfg).reindex(load.columns).values).sum().T[list(d["zones"])]
            bill = (price * zl.values).sum()
        rows[label] = {"plants_fuel_co2": fuel / 1e6, "starts_standby": (starts + standby) / 1e6,
                       "imports_real_price": trade / 1e6, "imports_curve_premium": prem / 1e6,
                       "redispatch_net": rd, "curtailment_compensation": s["curtail"],
                       "consumer_energy_bill": bill / 1e6}
    t = pd.DataFrame(rows).T
    t["market_total"] = t[["plants_fuel_co2", "starts_standby", "imports_real_price", "imports_curve_premium"]].sum(axis=1)
    t["system_cost"] = t["market_total"] + t["redispatch_net"]
    t["system_cost_wo_compensation"] = t["system_cost"] - t["curtailment_compensation"]
    t["consumer_total"] = t["consumer_energy_bill"] + t["redispatch_net"]
    t.index.name = "setup"
    t.round(1).to_csv(GRID / "zone_costs_2025.csv")
    pd.set_option("display.width", 250)
    print("m EUR per year 2025\n", t.round(0).T.to_string())
    print("\nchange vs. one zone (m EUR)\n", (t - t.loc["one zone"]).round(0).T.to_string())


if __name__ == "__main__":
    main()
