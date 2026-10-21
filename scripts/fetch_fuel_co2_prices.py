"""Annual average natural gas price (TTF) and EU ETS allowance price (EUA), 2015-2026.

Sources
- Gas: IMF Primary Commodity Prices, "Natural Gas, EU" = Dutch TTF day-ahead, monthly, USD/MMBtu,
  via FRED series PNGASEUUSDM (https://fred.stlouisfed.org/series/PNGASEUUSDM).
  Converted to €/MWh (gross calorific value) with the monthly ECB reference rate USD/EUR
  (ECB Data Portal, series EXR.M.USD.EUR.SP00.A) and 1 MMBtu = 0.293071 MWh; annual value = mean of the months.
- CO2: EEX EUA Primary Market Auction Report (https://www.eex.com/en/market-data/environmentals/eu-ets-auctions),
  one row per auction with clearing price and volume. Only EUA (contract T3PA, aviation allowances dropped) and
  only auctions that cleared. EEX runs the common EU platform plus the German and Polish auctions, so this is
  practically all EU primary-market auctions since 2021 (UK auctions on ICE until 2020 are not included).

Output: data/processed/gas_co2_prices_annual.csv
  gas_ttf_eur_mwh        annual mean TTF, €/MWh (Hs)
  gas_months             months in the mean (< 12 = year not complete)
  eua_eur_t              volume-weighted mean auction clearing price, all EEX EUA auctions, €/t CO2
  eua_de_eur_t           the same, German auctions only (the figure DEHSt/UBA report)
  eua_auctions           number of auctions in the mean

Run:  .venv/bin/python scripts/fetch_fuel_co2_prices.py   (use --refresh to re-download raw data)
"""

import argparse
import io
import zipfile

import pandas as pd
import requests

from fetch_prices import OUT, RAW

START_YEAR = 2015
MWH_PER_MMBTU = 0.293071

GAS_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASEUUSDM"
FX_URL = "https://data-api.ecb.europa.eu/service/data/EXR/M.USD.EUR.SP00.A?format=csvdata&startPeriod=2015-01"
EEX_BASE = "https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/EUA_Emission_Spot_Primary_Market_Auction_Report"
EEX_ARCHIVE = f"{EEX_BASE}/Archive_Reports/emission-spot-primary-market-auction-report-2012-2025-data.zip"
EEX_CURRENT = "https://public.eex-group.com/eex/eua-auction-report/emission-spot-primary-market-auction-report-2026-data.xlsx"
EEX_DIR = RAW / "eex_eua_auctions"


def download(url: str, path, refresh: bool) -> bytes:
    if path.exists() and not refresh:
        return path.read_bytes()
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    path.write_bytes(r.content)
    return r.content


def gas(refresh: bool) -> pd.DataFrame:
    g = pd.read_csv(io.BytesIO(download(GAS_URL, RAW / "gas_ttf_PNGASEUUSDM.csv", refresh)),
                    index_col=0, parse_dates=True).iloc[:, 0]
    fx = pd.read_csv(io.BytesIO(download(FX_URL, RAW / "fx_usd_per_eur_ECB.csv", refresh)))
    fx = fx.set_index(pd.to_datetime(fx["TIME_PERIOD"]))["OBS_VALUE"]
    m = pd.concat({"usd_mmbtu": g, "usd_per_eur": fx}, axis=1).dropna()
    m = m[m.index.year >= START_YEAR]
    m["eur_mwh"] = m["usd_mmbtu"] / m["usd_per_eur"] / MWH_PER_MMBTU
    y = m.groupby(m.index.year)["eur_mwh"].agg(["mean", "count"])
    return y.rename(columns={"mean": "gas_ttf_eur_mwh", "count": "gas_months"})


def read_auction_sheet(data: bytes) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(data), header=None)
    header = raw.index[raw.eq("Date").any(axis=1)][0]
    # the 2016 file writes "EUR/tCO2" and "Auction Volume" without unit
    cols = [str(c).replace("EUR/", "€/").replace("Auction Volume", "Auction Volume tCO2").replace("tCO2 tCO2", "tCO2")
            .strip() for c in raw.iloc[header]]
    df = raw.iloc[header + 1:].set_axis(cols, axis=1)
    df = df[pd.to_datetime(df["Date"], errors="coerce").notna()]
    if "Status" in df:
        df = df[df["Status"].str.lower().eq("successful")]
    df = df[df["Contract"].eq("T3PA")]  # EUA; EAA* = aviation allowances
    return pd.DataFrame({"date": pd.to_datetime(df["Date"]), "auction": df["Auction Name"],
                         "price": df["Auction Price €/tCO2"].astype(float),
                         "volume": df["Auction Volume tCO2"].astype(float)}).dropna()


def eua(refresh: bool) -> pd.DataFrame:
    EEX_DIR.mkdir(exist_ok=True)
    frames = []
    archive = zipfile.ZipFile(io.BytesIO(download(EEX_ARCHIVE, EEX_DIR / "auction_report_2012-2025.zip", refresh)))
    for name in archive.namelist():
        if name.endswith((".xls", ".xlsx")) and int(name.rsplit("report-", 1)[1][:4]) >= START_YEAR:
            frames.append(read_auction_sheet(archive.read(name)))
    frames.append(read_auction_sheet(download(EEX_CURRENT, EEX_DIR / "auction_report_2026.xlsx", refresh)))
    a = pd.concat(frames)
    a["year"] = a["date"].dt.year
    a["value"] = a["price"] * a["volume"]
    de = a[a["auction"].str.contains(r"\bDE\b")]

    def vwap(d):
        g = d.groupby("year")
        return g["value"].sum() / g["volume"].sum()

    return pd.DataFrame({"eua_eur_t": vwap(a), "eua_de_eur_t": vwap(de),
                         "eua_auctions": a.groupby("year").size(),
                         "eua_last_auction": a.groupby("year")["date"].max().dt.date})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    df = gas(args.refresh).join(eua(args.refresh), how="outer").rename_axis("year")
    df.to_csv(OUT / "gas_co2_prices_annual.csv", float_format="%.2f")
    print(df.round(2).to_string())


if __name__ == "__main__":
    main()
