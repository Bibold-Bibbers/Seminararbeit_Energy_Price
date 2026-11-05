"""Grid model: does the model's market run the same plants as reality? Check against ENTSO-E unit output 2025.

Why (2026-11-02): compare_ntp_redispatch.py found the model's redispatch timing about 2x better than chance, but with
an inverted daily profile (model up peaks at 18 UTC, real at 7-9 UTC), and in 28 % of the real down-hours the model's
market has the plant off. The redispatch starts from the market dispatch, so a wrong market dispatch moves the
bottlenecks in time. ENTSO-E publishes the actual output of every unit >= 100 MW (fetch_entsoe_generation.py).

Method
1. Per control area and fuel (lignite, hard coal, gas): model market output (n1_market_dispatch_2025{sfx}.npz, blocks
   summed by the TSO area of their cluster) vs. ENTSO-E (units >= 100 MW summed; the model also holds smaller units,
   so levels differ; shapes and correlations are the point). Daily profile = mean MW per hour of day (UTC).
2. Per site (data/raw/grid/ntp_plant_map.csv; ENTSO-E unit names matched by ntp_regex, units_regex or entsoe_regex):
   energy, hourly correlation, hours running (>= 10 MW) in the model market and in reality, and in the hours with a
   real down measure (Netztransparenz): share where the plant ran in reality vs. in the model market.

Outputs
- data/processed/grid/entsoe_vs_market_fuel_2025{sfx}.csv  per area x fuel: TWh, hourly corr, daily profiles
- data/processed/grid/entsoe_vs_market_sites_2025{sfx}.csv per site: TWh, corr, running hours, down-hour check

Run:  .venv/bin/python scripts/grid/compare_entsoe_dispatch.py [--sfx _flat70 | _n1v380]   (~20 s)
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_ntp_redispatch import pieces_file, ACTIVE_MW, GRID, RAW, TIMES, model_hourly, real_hourly  # noqa: E402

FUEL = {"Lignite": "lignite", "Coal": "hard_coal", "CCGT": "gas", "OCGT": "gas"}
AREA = {"50Hertz": "50Hertz", "Amprion": "Amprion", "TenneT": "TenneT", "TransnetBW": "TransnetBW"}


def area_of(node: str) -> str:
    return next(a for a in AREA if node.startswith(a))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfx", default="_n1lim120_n1v380")  # main case since 2026-11-02; n-1: _n1v380
    args = parser.parse_args()

    ent = pd.read_csv(GRID / "entsoe_generation_2025.csv", index_col=0, parse_dates=True)
    units = pd.read_csv(GRID / "entsoe_generation_units_2025.csv").set_index("eic")
    ent = ent.reindex(TIMES.tz_localize(None)) if ent.index.tz is None else ent.reindex(TIMES)
    mk = np.load(GRID / f"n1_market_dispatch_2025{args.sfx}.npz")

    # 1. per control area and fuel
    blocks = pd.DataFrame({"area": [area_of(n) for n in mk["block_node"]],
                           "fuel": [FUEL.get(t) for t in mk["block_type"]]})
    rows, prof = [], {}
    for fuel in ("lignite", "hard_coal", "gas"):
        for area in list(AREA) + ["Germany"]:
            bm = (blocks["fuel"] == fuel) & ((blocks["area"] == area) | (area == "Germany"))
            um = (units["fuel"] == fuel) & ((units["control_area"] == area) | (area == "Germany"))
            if not bm.any() or not um.any():
                continue
            m = mk["p"][:, bm.to_numpy()].sum(axis=1)
            r = ent.loc[:, units.index[um]].sum(axis=1, min_count=1).to_numpy()
            ok = ~np.isnan(r)
            rows.append({"fuel": fuel, "area": area, "model_TWh": m.sum() / 1e6, "real_TWh": np.nansum(r) / 1e6,
                         "corr_hourly": np.corrcoef(m[ok], r[ok])[0, 1]})
            hod = TIMES.hour
            prof[(fuel, area, "model")] = pd.Series(m).groupby(hod).mean()
            prof[(fuel, area, "real")] = pd.Series(r).groupby(hod).mean()
    fuel_tab = pd.DataFrame(rows)
    p = pd.DataFrame(prof).T
    p.index.names = ["fuel", "area", "side"]
    for (fuel, area), g in p.groupby(level=[0, 1]):
        m, r = g.xs("model", level=2).iloc[0], g.xs("real", level=2).iloc[0]
        sel = (fuel_tab["fuel"] == fuel) & (fuel_tab["area"] == area)
        fuel_tab.loc[sel, "corr_daily_profile"] = np.corrcoef(m, r)[0, 1]
        fuel_tab.loc[sel, "model_peak_hour"] = int(m.idxmax())
        fuel_tab.loc[sel, "real_peak_hour"] = int(r.idxmax())
        fuel_tab.loc[sel, "model_swing_pct"] = (m.max() - m.min()) / m.mean() * 100
        fuel_tab.loc[sel, "real_swing_pct"] = (r.max() - r.min()) / r.mean() * 100
    pd.concat([fuel_tab.set_index(["fuel", "area"]),
               p.unstack("side").pipe(lambda x: x.set_axis([f"{s}_h{h:02d}" for h, s in x.columns], axis=1))],
              axis=1).round(3).to_csv(GRID / f"entsoe_vs_market_fuel_2025{args.sfx}.csv")

    # 2. per site
    sites = pd.read_csv(RAW / "ntp_plant_map.csv").fillna({"entsoe_regex": ""})
    pieces = pd.read_csv(pieces_file(args.sfx))
    model_rd, online = model_hourly(pieces, sites, args.sfx)
    names = pd.read_csv(RAW / "netztransparenz_redispatch_2025.csv", sep=None, engine="python")["BETROFFENE_ANLAGE"]
    site_of = {n: next((s.site for s in sites.itertuples() if re.search(s.ntp_regex, n)), None)
               for n in names.dropna().unique()}
    real_rd, _, _ = real_hourly(site_of)
    conv = units[units["fuel"].isin(["lignite", "hard_coal", "gas", "oil"])]
    srows = []
    for s in sites.itertuples():
        rx = "|".join(x for x in (s.ntp_regex, s.units_regex, s.entsoe_regex) if x)
        eics = conv.index[conv["name"].astype(str).map(lambda n: bool(re.search(rx, n, re.I)))]
        if len(eics) == 0 or s.site not in online:
            continue
        r = ent[eics].sum(axis=1, min_count=1).to_numpy()
        m = online[s.site]
        ok = ~np.isnan(r)
        down = real_rd.get((s.site, "down"), np.zeros(8760)) >= ACTIVE_MW
        srows.append({"site": s.site, "entsoe_units": "; ".join(conv.loc[eics, "name"].astype(str)),
                      "real_TWh": np.nansum(r) / 1e6, "model_market_TWh": m.sum() / 1e6,
                      "corr_hourly": np.corrcoef(m[ok], r[ok])[0, 1] if m[ok].std() > 0 else np.nan,
                      "real_running_h": int((r[ok] >= ACTIVE_MW).sum()), "model_running_h": int((m >= ACTIVE_MW).sum()),
                      "real_down_h": int(down.sum()),
                      "down_h_running_real": int((down & ok & (np.nan_to_num(r) >= ACTIVE_MW)).sum()),
                      "down_h_running_model": int((down & (m >= ACTIVE_MW)).sum())})
    site_tab = pd.DataFrame(srows)
    site_tab.round(3).to_csv(GRID / f"entsoe_vs_market_sites_2025{args.sfx}.csv", index=False)

    # report
    print("Market dispatch vs. ENTSO-E (units >= 100 MW), 2025, hours of day in UTC")
    cols = ["fuel", "area", "model_TWh", "real_TWh", "corr_hourly", "corr_daily_profile", "model_peak_hour",
            "real_peak_hour", "model_swing_pct", "real_swing_pct"]
    print(fuel_tab[cols].round(2).to_string(index=False))
    for fuel in ("lignite", "hard_coal", "gas"):
        g = p.loc[(fuel, "Germany")]
        print(f"\n{fuel} Germany, mean GW by hour (UTC) 0..23:")
        print("  model " + " ".join(f"{v / 1e3:4.1f}" for v in g.loc["model"]))
        print("  real  " + " ".join(f"{v / 1e3:4.1f}" for v in g.loc["real"]))
    d = site_tab[site_tab["real_down_h"] > 0]
    print(f"\nSites with ENTSO-E data: {len(site_tab)} ({site_tab['real_TWh'].sum():.1f} TWh real). In real down-hours "
          f"the plant ran in reality in {d['down_h_running_real'].sum() / d['real_down_h'].sum():.0%}, "
          f"in the model market in {d['down_h_running_model'].sum() / d['real_down_h'].sum():.0%} of the hours")
    print(site_tab.nlargest(20, "real_TWh")[["site", "real_TWh", "model_market_TWh", "corr_hourly", "real_running_h",
                                              "model_running_h", "real_down_h", "down_h_running_real",
                                              "down_h_running_model"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
