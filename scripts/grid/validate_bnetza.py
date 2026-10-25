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

Runs compared (whatever redispatch outputs exist): 5 nodes and 30 clusters, lines at 60 / 70 / 80 % of rating,
with the default minimum stable output (lignite 40 %, hard coal 30 % of market output), without it, and with a
stricter one (60 / 40 %).

Output: data/processed/grid/validation_bnetza_2025.csv (metric × BNetzA / model runs) and a printed table.

Run:  .venv/bin/python scripts/grid/validate_bnetza.py   (after redispatch.py runs)
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"
REF = ROOT / "data" / "raw" / "grid" / "bnetza_congestion_management_2025.csv"
RUNS = {"5 nodes, 70 %": "", "30 cl., 70 %, no min. output": "_no_minstable_clusters",
        "30 cl., 60 %": "_margin60_clusters", "30 cl., 70 %": "_clusters", "30 cl., 80 %": "_margin80_clusters",
        "30 cl., 70 %, min. 60/40 %": "_minstable6040_clusters"}
FUEL = {"lignite": ["Lignite"], "hard_coal": ["Coal"], "gas": ["CCGT", "OCGT"]}

# metric: label, unit
METRICS = {
    "up_market": ("Plants up (market)", "TWh"),
    "up_grid_reserve": ("Grid reserve up", "TWh"),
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
    "cost_conventional_redispatch": ("Cost: conventional redispatch", "m€"),
    "cost_re_compensation": ("Cost: RE compensation", "m€"),
    "cost_grid_reserve_calloff": ("Cost: grid reserve call-off", "m€"),
    "cost_grid_reserve_fixed": ("Cost: grid reserve fixed (not modelled)", "m€"),
    "cost_countertrading": ("Cost: countertrading (not modelled)", "m€"),
}


def reference() -> pd.Series:
    ref = pd.read_csv(REF).set_index("metric")
    v = ref["y2025"].astype(float)
    out = v.where(ref["unit"] != "GWh", v / 1000)  # GWh -> TWh, EUR_m stays
    out["down_renewables_transmission"] = out["down_renewables"] * v["share_re_down_transmission"]
    return out


def model(suffix: str) -> pd.Series | None:
    path = GRID / f"redispatch_summary_2025{suffix}.csv"
    by_type_path = GRID / f"redispatch_by_type_2025{suffix}.csv"
    if not path.exists() or not by_type_path.exists():
        return None
    s = pd.read_csv(path, header=[0, 1], index_col=0).loc["Germany"]
    t = pd.read_csv(by_type_path).set_index(["kind", "type"])["TWh"]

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
    for f, types in FUEL.items():
        out[f"up_{f}"] = fuel(["up", "grid_reserve"], types)
        out[f"down_{f}"] = fuel(["down"], types)
    return pd.Series(out)


def main() -> None:
    table = pd.DataFrame({"BNetzA 2025": reference()})
    for name, suffix in RUNS.items():
        m = model(suffix)
        if m is not None:
            table[name] = m
    table = table.reindex(list(METRICS))
    table.insert(0, "unit", [METRICS[k][1] for k in table.index])
    table.insert(0, "label", [METRICS[k][0] for k in table.index])
    table.round(2).to_csv(GRID / "validation_bnetza_2025.csv")
    pd.set_option("display.width", 200)
    print(table.set_index("label").round(1).to_string())


if __name__ == "__main__":
    main()
