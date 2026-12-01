"""German household electricity price per year: wholesale price vs. consumer price, built up from its components.

Sources
- Wholesale: day-ahead annual average (unweighted), Energy-Charts API. Bidding zone DE-AT-LU until
  30 Sep 2018, DE-LU from 1 Oct 2018. Original source: Bundesnetzagentur | SMARD.de.
- Energy & supply, network costs: Eurostat nrg_pc_204_c, band DC (annual, from 2017); both exclude all taxes and levies.
  Years without components (2015-2016, 2026) use Eurostat nrg_pc_204 X_TAX (half-yearly price excl. taxes and
  levies, mean of S1 and S2), which equals energy + network but cannot be split.
- Taxes and levies: data/raw/Tax_Levies_Household.csv (its own VAT and total columns are ignored)
- VAT (Mehrwertsteuer): calculated as 19 % of all other components

Output (ct/kWh)
- data/processed/household_price_breakdown_DE.csv   per year
The half-yearly version was in archive/full_pipeline/ (deleted 2026-12-01; in git at 75f9781b).

Run:  .venv/bin/python scripts/household_price_breakdown.py   (use --refresh to re-download raw data)
"""

import argparse
from datetime import date

import pandas as pd

from fetch_prices import ENERGY_CHARTS_API, OUT, RAW, fetch_eurostat, get_json

FIRST_YEAR = 2015  # first year of Tax_Levies_Household.csv
VAT_RATE = 0.19
LEVIES = ["EEG-Umlage", "KWKG-Umlage", "Offshore-Netzumlage", "§19 StromNEV-Umlage",
          "Konzessionsabgabe", "Umlage abschaltbare Lasten", "Stromsteuer"]
ZONE_SWITCH = date(2018, 10, 1)  # DE-AT-LU split into DE-LU and AT


def fetch_wholesale_de(refresh: bool) -> pd.Series:
    """Hourly day-ahead price for Germany in ct/kWh, local time, DE-AT-LU spliced with DE-LU."""
    cache = RAW / "wholesale_DE_long.csv"
    if cache.exists() and not refresh:
        s = pd.read_csv(cache, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True)
    else:
        parts = []
        for year in range(FIRST_YEAR, date.today().year + 1):
            for bzn, start, end in [("DE-AT-LU", date(year, 1, 1), min(date(year, 12, 31), ZONE_SWITCH)),
                                    ("DE-LU", max(date(year, 1, 1), ZONE_SWITCH), min(date(year, 12, 31), date.today()))]:
                if start >= end:
                    continue
                d = get_json(ENERGY_CHARTS_API, {"bzn": bzn, "start": start.isoformat(), "end": end.isoformat()})
                idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
                part = pd.Series(d["price"], index=idx, name="eur_per_mwh", dtype=float)
                switch = pd.Timestamp(ZONE_SWITCH, tz="Europe/Berlin")
                parts.append(part[part.index < switch] if bzn == "DE-AT-LU" else part[part.index >= switch])
                print(f"  {bzn} {year}: {len(idx)} values")
        s = pd.concat(parts)
        s = s[~s.index.duplicated()].sort_index()
        s.to_csv(cache, index_label="time_utc")
    return s.tz_convert("Europe/Berlin").resample("h").mean().dropna() / 10


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    refresh = p.parse_args().refresh

    hourly = fetch_wholesale_de(refresh)
    wholesale = hourly.groupby(hourly.index.year).agg(["mean", "count"])

    base = {"geo": "DE", "nrg_cons": "KWH2500-4999", "currency": "EUR"}
    comp = fetch_eurostat("nrg_pc_204_c", {**base, "sinceTimePeriod": str(FIRST_YEAR)}, refresh,
                          cache_name="nrg_pc_204_c_DE_DC_long.json")
    comp = comp.assign(year=comp.time.astype(int)).pivot(index="year", columns="nrg_prc", values="value")
    half = fetch_eurostat("nrg_pc_204", {**base, "unit": "KWH", "tax": ["X_TAX", "I_TAX"],
                                         "sinceTimePeriod": f"{FIRST_YEAR}-S1"},
                          refresh, cache_name="nrg_pc_204_DE_DC_long.json")
    half = half.pivot(index="time", columns="tax", values="value")
    x_tax = half["X_TAX"].groupby(half.index.str[:4].astype(int)).agg(["mean", "count"])

    levies = pd.read_csv(RAW / "Tax_Levies_Household.csv", encoding="utf-8-sig").set_index("Berechnungsstichtag")

    df = pd.DataFrame(index=pd.Index(levies.index, name="year"))
    df["Großhandelspreis (Day-Ahead)"] = wholesale["mean"]
    df["Stunden Großhandel"] = wholesale["count"]
    df["Energiebeschaffung & Vertrieb"] = comp["NRG_SUP"] * 100
    df["Netzentgelte"] = comp["NETC"] * 100
    has_split = df["Energiebeschaffung & Vertrieb"].notna()
    df["Energie + Netz"] = (df["Energiebeschaffung & Vertrieb"] + df["Netzentgelte"]).where(has_split, x_tax["mean"] * 100)
    df["Quelle Energie + Netz"] = [
        "Eurostat Jahreskomponenten" if split else
        f"Eurostat X_TAX, {'Mittel S1/S2' if x_tax['count'].get(y) == 2 else 'nur S1'}" if y in x_tax.index else None
        for y, split in has_split.items()]
    for col in LEVIES:
        df[col] = levies[col]

    net = df[["Energie + Netz"] + LEVIES].sum(axis=1, min_count=len(LEVIES) + 1)
    df["Summe ohne MwSt"] = net
    df["Mehrwertsteuer (19 %)"] = net * VAT_RATE
    df["Verbraucherpreis"] = net * (1 + VAT_RATE)
    df["Differenz Verbraucherpreis - Großhandel"] = df["Verbraucherpreis"] - df["Großhandelspreis (Day-Ahead)"]
    # Check against Eurostat's own total incl. all taxes
    df["Eurostat Preis inkl. Steuern"] = (comp["NRG_SUP"] + comp["NETC"] + comp["TAX_FEE_LEV_CHRG"]) * 100
    df["Abweichung zu Eurostat"] = df["Verbraucherpreis"] - df["Eurostat Preis inkl. Steuern"]

    df = df.round(3)
    df.to_csv(OUT / "household_price_breakdown_DE.csv")
    print(df.T.to_string())


if __name__ == "__main__":
    main()
