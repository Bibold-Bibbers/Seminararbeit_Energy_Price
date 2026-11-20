"""Digital twin, step 5 test: one-zone market with unit commitment over a rolling horizon vs. the same market without UC.

Decided by Lukas 2026-11-03: UC for every single unit (types with parameters in unit_commitment_params.csv; the
others continuous), windows of one week + one day overlap, status and up/down times carried over (PyPSA computes
the time up/down before a window from the stored status of the previous window), no storage. Price under UC by
fix-and-resolve (decided by Lukas 2026-11-03 for the thesis model): fix every unit's on/off status, solve as LP, take
the duals.

Checks: min up/down times across the window boundary (no on- or off-run shorter than its minimum, except runs that
touch the start or end of the period), time per window, cost, price vs. real DE-LU, starts, lignite at midday.

Run (PyPSA-Eur env):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/uc_market_test.py \
      [--start 2025-01-13 --end 2025-01-27]
"""
import argparse
import logging
import time

import numpy as np
import pandas as pd

from twin_network import DATA, build, mustrun_rule

HORIZON, OVERLAP = 192, 24
GUROBI = {"OutputFlag": 0, "Threads": 4, "MIPGap": 1e-3}


def rolling(n, label: str) -> list[float]:
    times = []
    for start in range(0, len(n.snapshots), HORIZON - OVERLAP):
        sns = n.snapshots[start:start + HORIZON]
        t0 = time.time()
        status, cond = n.optimize(sns, solver_name="gurobi", solver_options=GUROBI, extra_functionality=mustrun_rule)
        times.append(time.time() - t0)
        print(f"[{label}] window {sns[0]:%m-%d %H} – {sns[-1]:%m-%d %H}: {status}/{cond}, {times[-1]:.0f} s")
        if status != "ok":
            raise SystemExit(f"[{label}] window failed")
        if start + HORIZON >= len(n.snapshots):
            break
    return times


def initial_state(n, p_first: pd.Series) -> None:
    """Status before the first window from the dispatch without UC at the first hour: a unit at or above its min load
    is on (up long enough to switch freely), else off (down long enough to start freely). PyPSA's default (every unit
    up for 1 h) forces units with zero availability to run at min load -> infeasible."""
    com = n.generators.index[n.generators.committable]
    on = p_first.reindex(com).fillna(0) >= n.generators.loc[com, "p_min_pu"] * n.generators.loc[com, "p_nom"] - 1e-3
    n.generators.loc[com, "up_time_before"] = np.where(on, n.generators.loc[com, "min_up_time"].clip(lower=1), 0)
    n.generators.loc[com, "down_time_before"] = np.where(on, 0, n.generators.loc[com, "min_down_time"].clip(lower=1))
    print(f"[UC] initial state: {int(on.sum())} of {len(com)} committable units on")


def run_violations(status: pd.DataFrame, min_up: pd.Series, min_down: pd.Series) -> pd.DataFrame:
    """On/off runs shorter than their minimum, not touching the first or last hour."""
    rows = []
    for g in status.columns:
        s = status[g].round().astype(int).values
        edges = np.flatnonzero(np.diff(s)) + 1
        bounds = np.r_[0, edges, len(s)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a == 0 or b == len(s):
                continue
            need = min_up[g] if s[a] == 1 else min_down[g]
            if b - a < need:
                rows.append(dict(unit=g, state="on" if s[a] else "off", start=status.index[a], hours=b - a, min=need))
    return pd.DataFrame(rows)


def fix_and_resolve(n) -> pd.Series:
    """Status fixed, LP, duals: hourly price at the German buses (mean over German substations)."""
    com = n.generators.index[n.generators.committable]
    st = n.generators_t.status[com]
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")[com]
    n.generators_t.p_max_pu[com] = pmax * st
    n.generators_t.p_min_pu[com] = st.mul(n.generators.loc[com, "p_min_pu"], axis=1)
    n.generators.loc[com, ["committable", "start_up_cost"]] = [False, 0.0]
    n.optimize(solver_name="gurobi", solver_options={"OutputFlag": 0, "Threads": 4}, extra_functionality=mustrun_rule)
    de = n.buses.index[~n.buses.index.str.startswith("NB ")]
    return n.buses_t.marginal_price[de].mean(axis=1)


def summary(n, label: str, price: pd.Series, real: pd.Series) -> dict:
    g = n.generators_t.p
    typ = n.generators["carrier"]
    lig = g.loc[:, typ == "Lignite"].sum(axis=1)
    out = dict(case=label, cost_m=n.objective / 1e6 if label == "no UC" else np.nan, price=price.mean(),
               price_real=real.mean(), price_corr=price.corr(real), price_std=price.std(), real_std=real.std(),
               lignite_11utc_GW=lig[lig.index.hour == 11].mean() / 1e3,
               lignite_18utc_GW=lig[lig.index.hour == 18].mean() / 1e3)
    if "status" in n.generators_t and not n.generators_t.status.empty:
        st = n.generators_t.status
        out["starts"] = int((st.diff() > 0.5).sum().sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-13")
    ap.add_argument("--end", default="2025-01-27")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    real = pd.read_csv(DATA / "neighbour_prices_2025.csv", index_col="time_utc", parse_dates=True)["DE_LU"]
    rows = []

    n = build(args.start, args.end, limits=False, uc=False)
    t0 = time.time()
    n.optimize(solver_name="gurobi", solver_options={"OutputFlag": 0, "Threads": 4}, extra_functionality=mustrun_rule)
    print(f"[no UC] LP over the whole period: {time.time() - t0:.0f} s")
    de = n.buses.index[~n.buses.index.str.startswith("NB ")]
    p0 = n.buses_t.marginal_price[de].mean(axis=1)
    rows.append(summary(n, "no UC", p0, real.reindex(p0.index)))
    p_first = n.generators_t.p.iloc[0]

    n = build(args.start, args.end, limits=False, uc=True)
    com = n.generators.index[n.generators.committable]
    print(f"[UC] {len(com)} committable units, {n.generators.loc[com, 'p_nom'].sum() / 1e3:.1f} GW")
    initial_state(n, p_first)
    times = rolling(n, "UC")
    v = run_violations(n.generators_t.status[com], n.generators.loc[com, "min_up_time"],
                       n.generators.loc[com, "min_down_time"])
    boundary = n.snapshots[HORIZON - OVERLAP]
    print(f"[UC] min up/down violations: {len(v)} (runs starting within ±24 h of the window boundary {boundary}: "
          f"{0 if v.empty else int((abs(v['start'] - boundary) <= pd.Timedelta(hours=24)).sum())})")
    if len(v):
        print(v.head(10).to_string(index=False))
    g = n.generators_t.p
    fuel = (g * n.get_switchable_as_dense("Generator", "marginal_cost")).sum().sum()
    starts = (n.generators_t.status[com].diff() > 0.5).mul(n.generators.loc[com, "start_up_cost"]).sum().sum()
    row = summary(n, "UC", pd.Series(dtype=float), real)  # dispatch, starts (before the status is fixed)
    p1 = fix_and_resolve(n)
    rr = real.reindex(p1.index)
    row.update(cost_m=(fuel + starts) / 1e6, price=p1.mean(), price_real=rr.mean(), price_corr=p1.corr(rr),
               price_std=p1.std(), real_std=rr.std())
    rows.append(row)
    print(f"[UC] time per window: {', '.join(f'{t:.0f} s' for t in times)}; fuel {fuel / 1e6:,.1f} m€, start-ups "
          f"{starts / 1e6:,.2f} m€")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
