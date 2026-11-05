"""Grid model step 4a: compare the model's redispatch 2025 with the Bundesnetzagentur's annual figures.

Reference: Bundesnetzagentur | SMARD.de, "Netzengpassmanagement im Q4 und Gesamtjahr 2025" (30 Mar 2026,
provisional), https://www.smard.de/page/en/topic-article/5892/220534/volume-of-measures-stable-in-the-year-as-a-whole
(values in data/raw/grid/bnetza_congestion_management_2025.csv).

What can be compared
- Volumes: plants up, grid reserve up, conventional plants down (and by fuel), renewables curtailed (and by
  technology). The model's curtailment only covers transmission congestion, so it is also shown against the
  ~65 % of RE reductions BNetzA attributes to the transmission grid.
- Costs: conventional redispatch (model: what plants going up are paid minus what plants going down save),
  compensation for curtailed RE (model: curtailment × assumed 70 €/MWh), grid reserve call-off.
- Not in the model: countertrading (cross-border), grid reserve fixed costs and test runs, congestion in the
  distribution grid.
- Up side incl. countertrading: in reality the energy turned down is replaced by plants going up, the grid reserve
  and countertrading (imports bought by the TSOs). The model has no countertrading, so its plants-up volume is
  compared with up + reserve + countertrading minus the replacement for distribution-grid curtailment
  (~35 % of RE curtailment), which the model does not cover. Approximate: BNetzA does not split countertrading by
  direction.
- Unit prices (€/MWh): the model pays fuel + CO₂ cost for going up and saves the same going down. Real cost-based
  redispatch also pays wear (Werteverbrauch), lost revenue, start-ups and part-load operation (§ 13a EnWG). The
  TSOs' calculatory prices are the average cost of positive and negative conventional redispatch
  (netztransparenz.de, "Kalkulatorische Preise", in data/raw/grid/redispatch_calculatory_prices.csv); which past
  period each is based on is not published, so the two newest periods (2025/26, 2026/27) are shown. Model volumes ×
  these prices give the conventional redispatch cost the model would have at real prices. BNetzA does not state
  whether its 1,176 m€ is net of the refunds for going down; this comparison uses net (up minus down), as the
  model does.

Runs compared (whatever redispatch outputs exist): 5 nodes and 34 clusters, lines at 60 / 70 / 80 % of rating,
with the default minimum stable output (lignite 40 %, hard coal 30 % of market output), without it, with a
stricter one (60 / 40 %), and with the old curtailment cost of 70 €/MWh (default 46 since 2026-10-26).

n-1 model on the real substations (n1_redispatch.py, added 2026-10-27): main case = n-1 on 380 kV lines, static
ratings with the JAO corrections; sensitivities +120 % after an outage, dynamic line rating (TSO practice, JAO only).
Extra row: share of the BNetzA 2023 overload hours on domestic elements that the model also finds overloaded in the
market under the same rule (n1_redispatch_vs_bnetza_2023*.csv).

Output: data/processed/grid/validation_bnetza_2025.csv (metric × BNetzA / model runs) and a printed table.

Run:  .venv/bin/python scripts/grid/validate_bnetza.py   (after redispatch.py runs)
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"
REF = ROOT / "data" / "raw" / "grid" / "bnetza_congestion_management_2025.csv"
CALC = ROOT / "data" / "raw" / "grid" / "redispatch_calculatory_prices.csv"
PERIODS = {"2526": "2025-10-01", "2627": "2026-10-01"}  # calculatory price periods by start date
RUNS = {"5 nodes, 70 %": "", "34 cl., 70 %, no min. output": "_no_minstable_clusters",
        "34 cl., 60 %": "_margin60_clusters", "34 cl., 70 %": "_clusters", "34 cl., 80 %": "_margin80_clusters",
        "34 cl., 70 %, min. 60/40 %": "_minstable6040_clusters",
        "34 cl., 70 %, curtail. 70 €/MWh": "_curtail70_clusters",
        "34 cl., critical real lines, 70 %": "_margin70_clusters_critical",
        "34 cl., critical real lines, 80 % (default)": "_clusters_critical",
        "34 cl., critical real lines, 90 %": "_margin90_clusters_critical"}
RUNS_N1 = {"n-1, 120 % after outage (main)": "_n1lim120_n1v380",  # main since 2026-11-05 (Lukas)
           "n-1 strict, 380 kV (comparison)": "_n1v380", "full grid, flat 70 % (comparison)": "_flat70",
           "n-1, DLR (TSO practice)": "_n1v380_dlr", "n-1, DLR (JAO only)": "_n1v380_dlrjao"}
FUEL = {"lignite": ["Lignite"], "hard_coal": ["Coal"], "gas": ["CCGT", "OCGT"]}

# metric: label, unit
METRICS = {
    "up_market": ("Plants up (market)", "TWh"),
    "up_grid_reserve": ("Grid reserve up", "TWh"),
    "up_incl_countertrading": ("Up + reserve + countertrading, without distribution share", "TWh"),
    "up_gas": ("  up: gas (incl. reserve)", "TWh"),
    "up_hard_coal": ("  up: hard coal (incl. reserve)", "TWh"),
    "up_lignite": ("  up: lignite (incl. reserve)", "TWh"),
    "down_conventional": ("Conventional plants down", "TWh"),
    "down_lignite": ("  down: lignite", "TWh"),
    "down_gas": ("  down: gas", "TWh"),
    "down_hard_coal": ("  down: hard coal", "TWh"),
    "down_renewables": ("Renewables curtailed", "TWh"),
    "down_renewables_transmission": ("  of which transmission congestion (BNetzA ~65 %)", "TWh"),
    "down_wind_offshore": ("  wind offshore", "TWh"),
    "down_wind_onshore": ("  wind onshore", "TWh"),
    "down_solar": ("  solar", "TWh"),
    "countertrading": ("Countertrading (not modelled)", "TWh"),
    "price_up": ("Price up (TSO: calc. price 2026/27)", "€/MWh"),
    "price_down": ("Saving down (TSO: calc. price 2026/27)", "€/MWh"),
    "price_re_compensation": ("RE compensation per MWh curtailed", "€/MWh"),
    "cost_conventional_redispatch": ("Cost: conventional redispatch", "m€"),
    "cost_conventional_at_tso_prices_2526": ("  model volumes at TSO prices 2025/26", "m€"),
    "cost_conventional_at_tso_prices_2627": ("  model volumes at TSO prices 2026/27", "m€"),
    "cost_re_compensation": ("Cost: RE compensation", "m€"),
    "cost_grid_reserve_calloff": ("Cost: grid reserve call-off", "m€"),
    "cost_grid_reserve_fixed": ("Cost: grid reserve fixed (not modelled)", "m€"),
    "cost_countertrading": ("Cost: countertrading (not modelled)", "m€"),
    "bnetza_elements_found": ("BNetzA 2023 overload hours on elements found (n-1 models)", "share"),
}


def reference() -> pd.Series:
    ref = pd.read_csv(REF).set_index("metric")
    v = ref["y2025"].astype(float)
    out = v.where(ref["unit"] != "GWh", v / 1000)  # GWh -> TWh, EUR_m stays
    out["down_renewables_transmission"] = out["down_renewables"] * v["share_re_down_transmission"]
    out["up_incl_countertrading"] = (out["up_market"] + out["up_grid_reserve"] + out["countertrading"]
                                     - (out["down_renewables"] - out["down_renewables_transmission"]))
    calc = calculatory_prices()
    out["price_up"] = calc.at[PERIODS["2627"], "redispatch_cost_positive"]
    out["price_down"] = -calc.at[PERIODS["2627"], "redispatch_cost_negative"]
    out["price_re_compensation"] = out["cost_re_compensation"] / out["down_renewables"]  # m€ / TWh = €/MWh
    for p in PERIODS:
        out[f"cost_conventional_at_tso_prices_{p}"] = out["cost_conventional_redispatch"]
    return out


def calculatory_prices() -> pd.DataFrame:
    return pd.read_csv(CALC).set_index("valid_from")


def model(suffix: str, n1: bool = False) -> pd.Series | None:
    prefix = "n1_redispatch" if n1 else "redispatch"
    path = GRID / f"{prefix}_summary_2025{suffix}.csv"
    by_type_path = GRID / f"{prefix}_by_type_2025{suffix}.csv"
    if not path.exists() or not by_type_path.exists():
        return None
    s = pd.read_csv(path, header=[0, 1], index_col=0).loc["Germany"]
    t = pd.read_csv(by_type_path).set_index(["kind", "type"])["TWh_per_year" if n1 else "TWh"]
    if n1:  # n1_redispatch.py: TWh and m€ per year -> the layout of redispatch.py (TWh, EUR)
        s = pd.concat({"TWh": s["TWh_per_year"], "EUR": s["mEUR_per_year"] * 1e6})

    def fuel(kinds, types):
        return sum(t.get((k, ty), 0.0) for k in kinds for ty in types)

    out = {
        "up_market": s[("TWh", "up")], "up_grid_reserve": s[("TWh", "grid_reserve")],
        "down_conventional": s[("TWh", "down")], "down_renewables": s[("TWh", "curtail")],
        "down_renewables_transmission": s[("TWh", "curtail")],
        "down_wind_offshore": t.get(("curtail", "wind_offshore"), 0.0),
        "down_wind_onshore": t.get(("curtail", "wind_onshore"), 0.0),
        "down_solar": t.get(("curtail", "solar"), 0.0),
        "cost_conventional_redispatch": (s[("EUR", "up")] + s[("EUR", "down")]) / 1e6,
        "cost_re_compensation": s[("EUR", "curtail")] / 1e6,
        "cost_grid_reserve_calloff": s[("EUR", "grid_reserve")] / 1e6,
    }
    out["up_incl_countertrading"] = out["up_market"] + out["up_grid_reserve"]
    out["price_up"] = s[("EUR", "up")] / s[("TWh", "up")] / 1e6 if s[("TWh", "up")] else float("nan")
    out["price_down"] = -s[("EUR", "down")] / s[("TWh", "down")] / 1e6 if s[("TWh", "down")] else float("nan")
    out["price_re_compensation"] = (s[("EUR", "curtail")] / s[("TWh", "curtail")] / 1e6 if s[("TWh", "curtail")]
                                    else float("nan"))
    calc = calculatory_prices()
    for p, start in PERIODS.items():  # TWh × €/MWh = m€
        out[f"cost_conventional_at_tso_prices_{p}"] = (s[("TWh", "up")] * calc.at[start, "redispatch_cost_positive"]
                                                       + s[("TWh", "down")] * calc.at[start, "redispatch_cost_negative"])
    for f, types in FUEL.items():
        out[f"up_{f}"] = fuel(["up", "grid_reserve"], types)
        out[f"down_{f}"] = fuel(["down"], types)
    if n1:
        cmp = pd.read_csv(GRID / f"n1_redispatch_vs_bnetza_2023{suffix}.csv")
        dom = cmp[~cmp["verdict"].str.startswith("cross")]
        out["bnetza_elements_found"] = (dom.loc[dom["verdict"].str.startswith("found"), "bnetza_h_2023"].sum()
                                        / dom["bnetza_h_2023"].sum())
    return pd.Series(out)


def main() -> None:
    cols = {"BNetzA 2025": reference()}
    for name, suffix in RUNS.items():
        m = model(suffix)
        if m is not None:
            cols[name] = m
    for name, suffix in RUNS_N1.items():
        m = model(suffix, n1=True)
        if m is not None:
            cols[name] = m
    table = pd.DataFrame(cols).reindex(list(METRICS))  # all rows, also those only the n-1 models have
    table.insert(0, "unit", [METRICS[k][1] for k in table.index])
    table.insert(0, "label", [METRICS[k][0] for k in table.index])
    table.round(2).to_csv(GRID / "validation_bnetza_2025.csv")
    pd.set_option("display.width", 200)
    print(table.set_index("label").round(1).to_string())


if __name__ == "__main__":
    main()
