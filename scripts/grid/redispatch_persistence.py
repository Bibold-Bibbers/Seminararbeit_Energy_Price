"""How persistent are the model's bottlenecks and redispatch from hour to hour, compared with the real TSO measures?

Why (Lukas 2026-11-05): in the dashboard, lines and redispatched plants should not flicker from hour to hour. The
redispatch LP links no hours (no ramp or start-up costs), so among plants with almost the same cost and effect the
solver may pick a different one every hour; each day is also solved on its own (possible jump at midnight). This
script puts numbers on that, as the baseline for changes such as a cost on hour-to-hour changes of the redispatch.

Metrics (transitions t-1 -> t inside a day and at midnight 23 -> 0 UTC shown separately)
- plants, per site and direction (real Netztransparenz measures vs. model, the matched sites of ntp_plant_map.csv, as
  compare_ntp_redispatch.py; and the model on all plant pieces): stay = P(active in t | active in t-1), active =
  > ACTIVE_MW; mean run length of active spells [h]; turnover = Σ|x_t − x_{t−1}| / Σ x_t (0 = constant, 2 = on/off
  every hour)
- lines (model only, no hourly real data): stay and mean spell for "overloaded in the market" (flow above the limit
  before redispatch) and "at the limit after redispatch" (within 1 %-point of the run's n-0 or n-1 limit)

Output: data/processed/grid/redispatch_persistence_2025{sfx}.csv
Run:  .venv/bin/python scripts/grid/redispatch_persistence.py [--sfx _n1lim120_n1v380] [--limit 100 --n1-limit 120]  (flat: --sfx _flat70 --limit 70
      --n1-limit 100)   (~1 min)
"""
import argparse

import numpy as np
import pandas as pd

import compare_ntp_redispatch as cnr

GRID = cnr.GRID


def spells(active: np.ndarray) -> float:
    """Mean length [h] of runs of True per column (hours × entities)."""
    a = np.vstack([np.zeros((1, active.shape[1]), bool), active, np.zeros((1, active.shape[1]), bool)]).astype(np.int8)
    starts = (np.diff(a, axis=0) == 1).sum()
    return active.sum() / starts if starts else np.nan


def stats(x: np.ndarray, hours: np.ndarray, active_mw: float | None = None) -> dict:
    """x: hours × entities (MW, or bool for lines); only transitions between consecutive model hours."""
    act = x if x.dtype == bool else x > active_mw
    ok = np.diff(hours) == 1  # consecutive hours (samples: not across skipped days)
    mid = ok & (hours[1:] % 24 == 0)
    inside = ok & ~mid
    out = {}
    for name, m in (("inside", inside), ("midnight", mid)):
        prev, cur = act[:-1][m], act[1:][m]
        out[f"stay_{name}"] = (prev & cur).sum() / prev.sum() if prev.sum() else np.nan
        if x.dtype != bool:
            d = np.abs(x[1:][m] - x[:-1][m]).sum()
            out[f"turnover_{name}"] = d / x[1:][m].sum() if x[1:][m].sum() else np.nan
    out["mean_spell_h"] = spells(act)
    out["active_share"] = act.mean()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfx", default="_n1lim120_n1v380")
    parser.add_argument("--limit", type=float, default=100.0, help="n-0 limit of the run in %% of the rating")
    parser.add_argument("--n1-limit", type=float, default=120.0, help="limit after an outage in %% (main model 120)")
    args = parser.parse_args()
    hours = np.flatnonzero(cnr.model_hours(args.sfx))
    rows = []

    # plants: real vs. model on the matched sites
    sites = pd.read_csv(cnr.RAW / "ntp_plant_map.csv")
    pieces = pd.read_csv(cnr.pieces_file(args.sfx))
    names = pd.read_csv(cnr.RAW / "netztransparenz_redispatch_2025.csv", sep=None, engine="python")["BETROFFENE_ANLAGE"]
    site_of = {}
    for n in names.dropna().unique():
        hits = [s.site for s in sites.itertuples() if cnr.re.search(s.ntp_regex, n)]
        site_of[n] = hits[0] if hits else None
    real, _, _ = cnr.real_hourly(site_of)
    model, _ = cnr.model_hourly(pieces, sites, args.sfx)
    for d in ("up", "down"):
        keys = sorted(k for k in set(real) | set(model) if k[1] == d)
        for who, src in (("real", real), ("model", model)):
            x = np.stack([src.get(k, np.zeros(8760)) for k in keys], axis=1)[hours]
            rows.append(dict(level="sites (matched)", direction=d, source=who, entities=len(keys),
                             TWh=x.sum() / 1e6 * 8760 / len(hours), **stats(x, hours, cnr.ACTIVE_MW)))

    # plants: model, all pieces (market blocks; grid reserve left out)
    z = np.load(GRID / f"n1_redispatch_plants_2025{args.sfx}.npz")
    n_pieces = int(z["piece"].max()) + 1
    for d in ("up", "down"):
        x = np.zeros((8760, n_pieces), dtype=np.float32)
        np.add.at(x, (z["hour"], z["piece"]), z[d])
        x = x[hours]
        rows.append(dict(level="plant pieces (all)", direction=d, source="model", entities=n_pieces,
                         TWh=x.sum() / 1e6 * 8760 / len(hours), **stats(x, hours, cnr.ACTIVE_MW)))

    # lines (model only)
    ll = np.load(GRID / f"n1_line_loading_2025{args.sfx}.npz")
    sel = np.isin(ll["hour"], hours)
    mk = (ll["market_n0"][sel] > args.limit) | (ll["market_n1"][sel] > args.n1_limit)
    at = (ll["after_n0"][sel] >= args.limit - 1) | (ll["after_n1"][sel] >= args.n1_limit - 1)
    for name, a in (("overloaded in the market", mk), ("at the limit after redispatch", at)):
        rows.append(dict(level="lines", direction=name, source="model", entities=int(a.any(axis=0).sum()),
                         **stats(a, ll["hour"][sel])))

    res = pd.DataFrame(rows)
    res.round(3).to_csv(GRID / f"redispatch_persistence_2025{args.sfx}.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
