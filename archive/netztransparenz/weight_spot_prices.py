"""Step 2: weighted average of the German day-ahead spot price per month, half-year and year.

Input (from fetch_netztransparenz.py, paths relative to this folder)
- data/raw/spotmarktpreis_DE_netztransparenz.csv   spot price, hourly until Sep 2025, then 15-min
- data/raw/load_DE_15min.csv                       German grid load, 15-min

Method
- Prices are put on a 15-min grid (an hourly price applies to all four quarter-hours of that hour).
- Weight per quarter-hour = energy = load [MW] x 0.25 h. Exchange volumes are not freely available,
  so grid load serves as the volume proxy (load-weighted average).
- Unweighted = plain time average (baseload), same definition as in fetch_prices.py.
- Periods use local time (Europe/Berlin).

Output: data/processed/spot_weighted_DE_{monthly,halfyear,annual}.csv

Run:  .venv/bin/python archive/netztransparenz/weight_spot_prices.py
"""

import pandas as pd

from fetch_netztransparenz import HERE, RAW, START

OUT = HERE / "data" / "processed"

TZ = "Europe/Berlin"


def load_quarter_hours() -> pd.DataFrame:
    spot = pd.read_csv(RAW / "spotmarktpreis_DE_netztransparenz.csv", parse_dates=["start_utc", "end_utc"])
    load = pd.read_csv(RAW / "load_DE_15min.csv", parse_dates=["start_utc"]).set_index("start_utc")["load_mw"]

    # Expand each delivery period to its quarter-hours.
    qh = spot.assign(start_utc=[pd.date_range(a, b, freq="15min", inclusive="left")
                                for a, b in zip(spot.start_utc, spot.end_utc)]).explode("start_utc")
    qh = qh.set_index(pd.DatetimeIndex(qh["start_utc"]))[["spot_ct_kwh"]].astype(float)
    qh["load_mw"] = load.reindex(qh.index)
    qh["energy_mwh"] = qh.load_mw * 0.25
    qh.index = qh.index.tz_convert(TZ)
    qh = qh[qh.index >= pd.Timestamp(START, tz=TZ)]
    missing = qh.load_mw.isna().sum()
    if missing:
        print(f"  warning: {missing} quarter-hours without load data (excluded from the weighted average)")
    return qh


def aggregate(qh: pd.DataFrame, period: pd.Series) -> pd.DataFrame:
    w = qh.dropna(subset=["energy_mwh"])
    out = pd.DataFrame({
        "spot_unweighted_ct_kwh": qh.groupby(period)["spot_ct_kwh"].mean(),
        "spot_load_weighted_ct_kwh": (w.spot_ct_kwh * w.energy_mwh).groupby(period[w.index]).sum()
                                     / w.groupby(period[w.index])["energy_mwh"].sum(),
        "load_twh": w.groupby(period[w.index])["energy_mwh"].sum() / 1e6,
        "quarter_hours": qh.groupby(period).size(),
    })
    out["weighting_effect_ct_kwh"] = out.spot_load_weighted_ct_kwh - out.spot_unweighted_ct_kwh
    return out.round(4)


def expected_quarter_hours(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return int((end - start) / pd.Timedelta(minutes=15))  # tz-aware, so DST days count correctly


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    qh = load_quarter_hours()
    idx = qh.index
    periods = {
        "monthly": (idx.strftime("%Y-%m"), lambda p: pd.Timestamp(p + "-01", tz=TZ), pd.DateOffset(months=1)),
        "halfyear": (idx.year.astype(str) + "-S" + ((idx.month - 1) // 6 + 1).astype(str),
                     lambda p: pd.Timestamp(f"{p[:4]}-{1 if p.endswith('1') else 7:02d}-01", tz=TZ),
                     pd.DateOffset(months=6)),
        "annual": (idx.year.astype(str), lambda p: pd.Timestamp(f"{p}-01-01", tz=TZ), pd.DateOffset(years=1)),
    }
    for name, (labels, first, length) in periods.items():
        df = aggregate(qh, pd.Series(labels, index=idx))
        df["complete"] = [n == expected_quarter_hours(first(p), first(p) + length)
                          for p, n in df.quarter_hours.items()]
        df.index.name = "period"
        df.to_csv(OUT / f"spot_weighted_DE_{name}.csv")
        print(f"\n{name}:\n{df.to_string()}" if name != "monthly" else f"monthly: {len(df)} rows")


if __name__ == "__main__":
    main()
