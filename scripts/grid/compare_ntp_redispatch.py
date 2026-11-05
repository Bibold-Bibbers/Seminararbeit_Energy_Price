"""Grid model: does the n-1 redispatch move the same plants at the same hours as the TSOs did in 2025? (2026-11-02)

Why: the BNetzA check (validate_bnetza.py, n1_redispatch.py) only says *where* the model finds bottlenecks: the BNetzA
2023 list has overload hours per quarter, no timestamps. The Netztransparenz measures 2025 (fetch_redispatch_ntp.py)
have start, end, direction, MW and the plant, so the timing can be tested plant by plant. Robin (2026-10-29): realistic
bottlenecks (where and when) come first.

Method (decided by Lukas 2026-11-02)
- Real side: current-related measures ("Strombedingter Redispatch", "Strom- und Spannungsbedingter RD") on
  conventional plants. Each measure is spread over the hours it covers (mean MW x share of the hour, UTC).
  Plant names -> sites by data/raw/grid/ntp_plant_map.csv (hand-made, regex on the Netztransparenz name and on the
  model's unit names; 49 sites, ~95 % of the energy; unmatched names are reported).
- Model side: the per-plant output of the n-1 main case (n1_redispatch_plants_2025{sfx}.npz): up / down of every
  market plant piece and grid reserve per hour, summed over the pieces whose units belong to the site (a piece is a
  block's units at one substation; a piece holding units of two sites counts for both, rare).
- Active: >= ACTIVE_MW in that hour and direction. Per site and direction:
  hit rate = share of real active hours in which the model is active in the same hour (exact) or within +-3 h (loose);
  chance = the hit rate a model with the same number of active hours at random times would get (share of hours the
  model is active, or active within +-3 h), the baseline to beat;
  precision = share of model active hours with a real measure (exact / +-3 h). Energy-weighted over sites for totals.
- Model market: a site whose model market output is ~0 in an hour cannot be ramped down; the share of real down hours
  where this happens is reported (market dispatch per block from n1_market_dispatch_2025{sfx}.npz, split to pieces by
  capacity).
- Caveats: the TSOs plan on forecasts, the model has perfect foresight; the model has no ramp costs (hours
  independent), the real measures are blocks (median 4.5 h); "Sonstiges" (3.3 TWh, mostly countertrading) and RE
  curtailment (already used as input, re_curtailment_ntp.py) are not compared here.

Outputs
- data/processed/grid/ntp_vs_model_sites_2025{sfx}.csv   per site and direction: real / model TWh, active hours, hit
                                                          rates and precision (exact, +-3 h), real down hours with the
                                                          model plant off in the market
- data/processed/grid/ntp_vs_model_profile_2025{sfx}.csv per month and per hour of day: real vs. model MW (up, down),
                                                          summed over the matched sites

Run:  .venv/bin/python scripts/grid/compare_ntp_redispatch.py [--sfx _flat70 | _n1v380]   (~30 s)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid"
GRID = ROOT / "data" / "processed" / "grid"
TIMES = pd.date_range("2025-01-01", periods=8760, freq="h", tz="UTC")
ACTIVE_MW = 10.0
WINDOW = 3  # hours, loose hit
REASONS = ("Strombedingter Redispatch", "Strom- und Spannungsbedingter RD")


def number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(".", "", regex=False).str.replace(",", "."), errors="coerce")


def real_hourly(site_of: dict) -> tuple[dict, pd.Series, pd.Series]:
    """Real MW per site, direction and hour; energy per Netztransparenz name and its site (or None)."""
    d = pd.read_csv(RAW / "netztransparenz_redispatch_2025.csv", sep=None, engine="python")
    d = d[d["GRUND_DER_MASSNAHME"].isin(REASONS) & (d["PRIMAERENERGIEART"] == "Konventionell")].copy()
    d["mw"] = number(d["MITTLERE_LEISTUNG_MW"])
    d["energy"] = number(d["GESAMTE_ARBEIT_MWH"])
    d["t0"] = pd.to_datetime(d["BEGINN_DATUM"] + " " + d["BEGINN_UHRZEIT"], dayfirst=True).dt.tz_localize("UTC")
    d["t1"] = pd.to_datetime(d["ENDE_DATUM"] + " " + d["ENDE_UHRZEIT"], dayfirst=True).dt.tz_localize("UTC")
    d["dir"] = np.where(d["RICHTUNG"].str.contains("erhöhen"), "up", "down")
    d["site"] = d["BETROFFENE_ANLAGE"].map(site_of)
    names = d.groupby("BETROFFENE_ANLAGE")["energy"].sum()
    out = {}
    start = TIMES[0]
    for r in d[d["site"].notna()].itertuples():
        a = (r.t0 - start) / pd.Timedelta(hours=1)
        b = (r.t1 - start) / pd.Timedelta(hours=1)
        a, b = max(a, 0.0), min(b, 8760.0)
        if b <= a:
            continue
        arr = out.setdefault((r.site, r.dir), np.zeros(8760))
        for h in range(int(np.floor(a)), int(np.ceil(b))):
            arr[h] += r.mw * (min(b, h + 1) - max(a, h))  # share of the hour covered
    return out, names, names.index.map(site_of).to_series(index=names.index)


def model_hourly(pieces: pd.DataFrame, sites: pd.DataFrame, sfx: str) -> tuple[dict, dict]:
    """Model MW per site, direction and hour; model market output per site and hour."""
    z = np.load(GRID / f"n1_redispatch_plants_2025{sfx}.npz")
    mk = np.load(GRID / f"n1_market_dispatch_2025{sfx}.npz")
    units = pieces["units"].fillna("").str.split(";")
    member = {s.site: units.map(lambda us, rx=s.units_regex: any(re.search(rx, u.strip()) for u in us)).to_numpy()
              for s in sites.itertuples()}
    market = (pieces["role"] == "market").to_numpy()
    # model up/down as dense arrays: [hour, row of the piece table]
    idx_market = np.flatnonzero(market)
    idx_res = np.flatnonzero(~market)
    up = np.zeros((8760, len(pieces)), dtype=np.float32)
    down = np.zeros_like(up)
    np.add.at(up, (z["hour"], idx_market[z["piece"]]), z["up"])
    np.add.at(down, (z["hour"], idx_market[z["piece"]]), z["down"])
    np.add.at(up, (z["r_hour"], idx_res[z["r_piece"]]), z["r_mw"])
    # market output per piece: block output split by capacity. The npz columns follow the generator order of the
    # network (redispatch.market), not the piece table: runs since 2026-11-02 store the names ("block"), older runs
    # use n1_market_blocks_2025.csv (written once from build_network("clusters"); checked: no block above 1.04 x its
    # capacity, while the order of the piece table gave up to 785 x, a bug of the first version of this script)
    blocks = pieces.loc[market, "block"]
    order = list(mk["block"]) if "block" in mk.files else \
        pd.read_csv(GRID / "n1_market_blocks_2025.csv")["block"].tolist()
    ok = len(order) == mk["p"].shape[1] and set(order) == set(blocks)
    gen = None
    if ok:
        bi = pd.Series(range(len(order)), index=order)[blocks].to_numpy()
        share = (pieces.loc[market, "p_nom_MW"] / pieces.loc[market].groupby("block")["p_nom_MW"].transform("sum"))
        gen = np.zeros((8760, len(pieces)), dtype=np.float32)
        gen[np.ix_(mk["hour"], idx_market)] = mk["p"][:, bi] * share.to_numpy()  # sample runs: only their hours
        cap = pieces.loc[market].groupby("block")["p_nom_MW"].sum().reindex(order).to_numpy()
        assert (mk["p"].max(axis=0) <= 1.05 * cap + 1).all(), "market output above block capacity: block order wrong"
    else:
        print("note: market blocks do not line up with the piece table; market-off check skipped")
    model, online = {}, {}
    for site, m in member.items():
        model[(site, "up")] = up[:, m].sum(axis=1)
        model[(site, "down")] = down[:, m].sum(axis=1)
        if gen is not None:
            online[site] = gen[:, m].sum(axis=1)
    return model, online


def pieces_file(sfx: str) -> Path:
    """Plant pieces of a run: n1_plant_pieces_2025{sfx}.csv (runs since 2026-11-02), else the shared table of the runs
    before A1 (2026-11-01)."""
    own = GRID / f"n1_plant_pieces_2025{sfx}.csv"
    return own if own.exists() else GRID / "n1_plant_pieces_2025.csv"


def model_hours(sfx: str) -> np.ndarray:
    """Hours of 2025 covered by the model run (all for a full-year run, every k-th day for a sample)."""
    sel = np.zeros(8760, dtype=bool)
    sel[np.load(GRID / f"n1_market_dispatch_2025{sfx}.npz")["hour"]] = True
    return sel


def near(active: np.ndarray, w: int) -> np.ndarray:
    """True where `active` is true within +-w hours."""
    out = active.copy()
    for k in range(1, w + 1):
        out[k:] |= active[:-k]
        out[:-k] |= active[k:]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfx", default="_n1lim120_n1v380", help="model run suffix (default: main case, flat 70 %%; n-1: _n1v380)")
    args = parser.parse_args()

    sites = pd.read_csv(RAW / "ntp_plant_map.csv")
    pieces = pd.read_csv(pieces_file(args.sfx))
    names = pd.read_csv(RAW / "netztransparenz_redispatch_2025.csv", sep=None, engine="python")["BETROFFENE_ANLAGE"]
    site_of = {}
    for n in names.dropna().unique():
        hits = [s.site for s in sites.itertuples() if re.search(s.ntp_regex, n)]
        assert len(hits) <= 1, f"{n} matches several sites: {hits}"
        site_of[n] = hits[0] if hits else None
    real, energy, name_site = real_hourly(site_of)
    model, online = model_hourly(pieces, sites, args.sfx)
    # sample runs (e.g. _every4): compare only the sampled hours (the +-3 h window then also links the end of one
    # sampled day with the start of the next, a small effect at the day borders)
    sel = model_hours(args.sfx)
    real = {k: v[sel] for k, v in real.items()}
    model = {k: v[sel] for k, v in model.items()}
    online = {k: v[sel] for k, v in online.items()}
    if not sel.all():
        print(f"sample run: {sel.sum()} of 8760 hours compared (TWh below are for these hours only)")

    rows = []
    for site in sites["site"]:
        for direction in ("up", "down"):
            r = real.get((site, direction), np.zeros(sel.sum()))
            m = model[(site, direction)]
            ra, ma = r >= ACTIVE_MW, m >= ACTIVE_MW
            row = {"site": site, "direction": direction, "real_TWh": r.sum() / 1e6, "model_TWh": m.sum() / 1e6,
                   "real_h": int(ra.sum()), "model_h": int(ma.sum()), "both_h": int((ra & ma).sum()),
                   "hit_exact": (ra & ma).sum() / ra.sum() if ra.any() else np.nan,
                   "hit_3h": (ra & near(ma, WINDOW)).sum() / ra.sum() if ra.any() else np.nan,
                   "chance_exact": ma.mean(), "chance_3h": near(ma, WINDOW).mean(),
                   "precision_exact": (ra & ma).sum() / ma.sum() if ma.any() else np.nan,
                   "precision_3h": (ma & near(ra, WINDOW)).sum() / ma.sum() if ma.any() else np.nan}
            if direction == "down" and site in online and ra.any():
                row["real_down_h_model_off"] = int((ra & (online[site] < ACTIVE_MW)).sum())
            rows.append(row)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(GRID / f"ntp_vs_model_sites_2025{args.sfx}.csv", index=False)

    # profiles over the matched sites
    prof = pd.DataFrame(index=TIMES[sel])
    for direction in ("up", "down"):
        prof[f"real_{direction}"] = sum(v for (s, d), v in real.items() if d == direction)
        prof[f"model_{direction}"] = sum(v for (s, d), v in model.items() if d == direction)
    by_month = prof.groupby(prof.index.month).sum() / 1e6
    by_hour = prof.groupby(prof.index.hour).mean()
    pd.concat({"month_TWh": by_month, "hour_of_day_mean_MW": by_hour}).round(3)\
        .to_csv(GRID / f"ntp_vs_model_profile_2025{args.sfx}.csv")

    # report
    cov = energy[name_site.notna()].sum() / energy.sum()
    print(f"Netztransparenz conventional current-related measures: {energy.sum() / 1e6:.2f} TWh, "
          f"{cov:.0%} matched to {len(sites)} sites")
    print(f"largest unmatched: " + ", ".join(f"{n} {e / 1e3:.0f} GWh" for n, e in
                                             energy[name_site.isna()].nlargest(5).items()))
    for direction in ("up", "down"):
        q = res[res["direction"] == direction]
        w = q["real_TWh"] / q["real_TWh"].sum()
        print(f"\n{direction.upper()}: real {q['real_TWh'].sum():.2f} TWh / model {q['model_TWh'].sum():.2f} TWh "
              f"on the matched sites")
        print(f"  hit rate (energy-weighted): same hour {(w * q['hit_exact'].fillna(0)).sum():.0%}, "
              f"+-{WINDOW} h {(w * q['hit_3h'].fillna(0)).sum():.0%} (chance, i.e. model activity at random times: "
              f"{(w * q['chance_exact']).sum():.0%} / {(w * q['chance_3h']).sum():.0%})")
        wm = q["model_TWh"] / q["model_TWh"].sum()
        print(f"  precision (model-energy-weighted): same hour {(wm * q['precision_exact'].fillna(0)).sum():.0%}, "
              f"+-{WINDOW} h {(wm * q['precision_3h'].fillna(0)).sum():.0%}")
        hours_r = prof[f"real_{direction}"]
        hours_m = prof[f"model_{direction}"]
        print(f"  hourly correlation of the summed MW: {hours_r.corr(hours_m):.2f}; "
              f"monthly: {by_month[f'real_{direction}'].corr(by_month[f'model_{direction}']):.2f}; "
              f"hour of day: {by_hour[f'real_{direction}'].corr(by_hour[f'model_{direction}']):.2f}")
        if direction == "down" and "real_down_h_model_off" in q:
            print(f"  real down-hours with the model plant off in the market: "
                  f"{q['real_down_h_model_off'].sum() / q['real_h'].sum():.0%}")
        cols = ["site", "real_TWh", "model_TWh", "real_h", "model_h", "hit_exact", "chance_exact", "hit_3h", "chance_3h"]
        print(q.nlargest(12, "real_TWh")[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
