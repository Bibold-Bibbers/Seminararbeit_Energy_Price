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
- consumers: zone price x zone load + redispatch net (grid fees)
- PUN (as Italy's Prezzo Unico Nazionale; Lukas 2026-11-23): every German consumer pays one price per hour, the zone
  prices weighted by zone load; producers keep their zone price. Load is fixed, so dispatch, zone prices and
  redispatch are those of the zone run, and PUN x load = the zonal energy bill every hour: PUN only moves the bill
  between regions (the North pays more, the South less)
- congestion rent between the German zones (own column, not netted): -sum(zone price x net position), net position
  + = sends to the other German zones; what consumers pay and German zones' producers do not receive, collected by
  the TSOs (EU 2019/943 Art. 19: grid or lower grid fees). consumer_total_rent_returned = consumer_total - rent.
  The rent on the borders with neighbours is left out (exists in one zone too)
Wind/solar count at zero cost; LU and the residual stay at their measured values in every setup.
Output: data/processed/grid/zone_costs_2025.csv (m EUR per year, one row per setup),
        zone_costs_by_zone_2025.csv (consumer bill per zone: one-zone price, zone price, PUN),
        pun_2025.csv (per hour and setup: PUN, zone prices, congestion rent in EUR)
Run:  .venv/bin/python scripts/grid/zone_costs.py   (~20 s)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from network import (GRID, NB_PRICES, NB_SLOPE, NB_STEP_MW, NB_STEPS, build_network, measured_by_zone,  # noqa: E402
                     neighbour_zones, read_inputs)
from zone_pieces import piece_zone  # noqa: E402

SETUPS = {"one zone": "", "DE2": "z2", "DE3": "z3_entsoe", "3 TSO": "z3_tso", "DE4": "z4_entsoe", "4 TSO": "z4_tso",
          "DE5": "z5_entsoe"}  # DE5 added 2026-11-23 (Lukas)
RUN = "_n1lim120_n1v380"


def premium(dev: np.ndarray) -> np.ndarray:
    """Area between the step curve and the real price for a deviation |dev| MW from the measured flow [EUR/h]."""
    d_k = np.array([NB_SLOPE * (k - 0.5) * NB_STEP_MW / 1000 for k in range(1, NB_STEPS + 1)])
    filled = np.clip(np.abs(dev)[..., None] - NB_STEP_MW * np.arange(NB_STEPS), 0, NB_STEP_MW)
    return (filled * d_k).sum(axis=-1)


def nb_exchange(d, zone: str, countries: list, z) -> np.ndarray:
    """The market's exchange of one neighbour price zone [MW, + = import]: per zone where the cache has it (one zone:
    nb_exchange; zone runs: the sum of the zone's links to the German zones), else the country's exchange times the
    zone's tie share (caches before 2026-11-10)."""
    if "nb_exchange" in d and zone in list(d["nb_zones"]):
        return d["nb_exchange"][:, list(d["nb_zones"]).index(zone)]
    if "exchange_zone" in d:
        cols = [i for i, c in enumerate(d["zone_links"]) if str(c).split("|")[0] == zone]
        if cols:
            return d["exchange_zone"][:, cols].sum(axis=1)
    return d["exchange"][:, countries.index(z["country"])] * z["share"]


def main() -> None:
    kw = dict(level="clusters", lignite_cap="monthly", unit_commitment=True, neighbours="spread")
    n = build_network(**kw)
    load = read_inputs("clusters")[0]["load"]
    nz = neighbour_zones()
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=["time_utc"]).reindex(n.snapshots)
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time",
                        parse_dates=["time"]).reindex(n.snapshots)
    mz = measured_by_zone(n.snapshots)
    rows, zone_rows, hourly = {}, [], {}
    one_zone_price = None
    for label, cfg in SETUPS.items():
        d = np.load(GRID / f"market_uc_nbspread{'_' + cfg if cfg else ''}_2025.npz", allow_pickle=True)
        # zone runs on zone pieces (2026-11-23): block names and loads of that configuration's piece network
        nc = build_network(**kw, zones=cfg) if cfg else n
        mc = nc.get_switchable_as_dense("Generator", "marginal_cost")
        gen = nc.generators
        load_c = read_inputs("clusters", zones=cfg)[0]["load"] if cfg else load
        blocks = list(d["blocks"])
        fuel = (d["p"] * mc[blocks].values).sum()
        st = pd.DataFrame(d["status"], columns=d["uc"])
        starts = (st.diff().clip(lower=0).fillna(0) * gen.loc[st.columns, "start_up_cost"].values).values.sum()
        standby = (st.values * gen.loc[st.columns, "stand_by_cost"].values).sum() if "stand_by_cost" in gen else 0.0
        countries = list(d["countries"])
        trade = prem = 0.0
        for zone, z in nz.iterrows():
            x = nb_exchange(d, zone, countries, z)  # the market's exchange of this price zone
            m = mz[zone].values  # measured per price zone (DK1 / DK2 separately since 2026-11-23)
            trade += (prices[zone].values * x).sum()
            prem += premium(x - m).sum()
        s = pd.read_csv(GRID / f"n1_redispatch_summary_2025{RUN}{'_' + cfg if cfg else ''}.csv", header=[0, 1],
                        index_col=0).loc["Germany", "mEUR_per_year"]
        rd = s["up"] + s["down"] + s["grid_reserve"] + s["curtail"]
        price = d["price"]
        total = load.sum(axis=1).values
        if price.ndim == 1:
            zones, zp, zl = ["Germany"], price[:, None], total[:, None]
            rent = np.zeros(len(price))
        else:
            zones, zp = list(d["zones"]), price
            zl = load_c.T.groupby(piece_zone(cfg).reindex(load_c.columns).values).sum().T[zones].values
            rent = -(price * d["net_position"]).sum(axis=1)  # net position + = sends to the other German zones
        pun = (zp * zl).sum(axis=1) / total  # PUN: zone prices weighted by zone load, every hour
        assert np.allclose(pun * total, (zp * zl).sum(axis=1)), "PUN x load must equal the zonal energy bill"
        assert rent.min() > -1.0, f"{label}: negative congestion rent"  # EUR/h, numerical noise only
        hourly[f"{label}|PUN"] = pun
        hourly[f"{label}|congestion_rent_EUR"] = rent
        for i, z in enumerate(zones):
            hourly[f"{label}|{z}"] = zp[:, i]
            zone_rows.append({"setup": label, "zone": z, "load_TWh": zl[:, i].sum() / 1e6,
                              "zone_price_mean": (zp[:, i] * zl[:, i]).sum() / zl[:, i].sum(),
                              "bill_one_zone": (one_zone_price * zl[:, i]).sum() / 1e6 if label != "one zone"
                              else (zp[:, i] * zl[:, i]).sum() / 1e6,
                              "bill_zone_price": (zp[:, i] * zl[:, i]).sum() / 1e6,
                              "bill_pun": (pun * zl[:, i]).sum() / 1e6})
        if label == "one zone":
            one_zone_price = price
        bill = (zp * zl).sum()
        rows[label] = {"plants_fuel_co2": fuel / 1e6, "starts_standby": (starts + standby) / 1e6,
                       "imports_real_price": trade / 1e6, "imports_curve_premium": prem / 1e6,
                       "redispatch_net": rd, "curtailment_compensation": s["curtail"],
                       "consumer_energy_bill": bill / 1e6, "pun_mean": bill / total.sum(),
                       "congestion_rent": rent.sum() / 1e6}
    t = pd.DataFrame(rows).T
    t["market_total"] = t[["plants_fuel_co2", "starts_standby", "imports_real_price", "imports_curve_premium"]].sum(axis=1)
    t["system_cost"] = t["market_total"] + t["redispatch_net"]
    t["system_cost_wo_compensation"] = t["system_cost"] - t["curtailment_compensation"]
    t["consumer_total"] = t["consumer_energy_bill"] + t["redispatch_net"]
    t["consumer_total_rent_returned"] = t["consumer_total"] - t["congestion_rent"]
    t.index.name = "setup"
    t.round(1).to_csv(GRID / "zone_costs_2025.csv")
    zt = pd.DataFrame(zone_rows)
    zt["pun_minus_zone_price"] = zt["bill_pun"] - zt["bill_zone_price"]  # + = the zone's consumers pay more under PUN
    zt["pun_minus_one_zone"] = zt["bill_pun"] - zt["bill_one_zone"]
    zt.round(2).to_csv(GRID / "zone_costs_by_zone_2025.csv", index=False)
    pd.DataFrame(hourly, index=load.index.rename("time_utc")).round(2).to_csv(GRID / "pun_2025.csv")
    pd.set_option("display.width", 250)
    print("m EUR per year 2025\n", t.round(0).T.to_string())
    print("\nchange vs. one zone (m EUR)\n", (t - t.loc["one zone"]).round(0).T.to_string())
    print("\nconsumer bill per zone (m EUR; PUN vs. zone price and vs. one zone)\n", zt.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
