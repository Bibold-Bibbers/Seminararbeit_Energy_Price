"""Annual average natural gas price (TTF), steam coal price and EU ETS allowance price (EUA), 2015-2026.

Sources
- Gas: IMF Primary Commodity Prices, "Natural Gas, EU" = Dutch TTF day-ahead, monthly, USD/MMBtu,
  via FRED series PNGASEUUSDM (https://fred.stlouisfed.org/series/PNGASEUUSDM).
  Converted to €/MWh (gross calorific value) with the monthly ECB reference rate USD/EUR
  (ECB Data Portal, series EXR.M.USD.EUR.SP00.A) and 1 MMBtu = 0.293071 MWh; annual value = mean of the months.
- Coal: World Bank Commodity Price Data (Pink Sheet), monthly, "Coal, South African" (Richards Bay FOB, 6,000 kcal/kg
  NAR) and "Coal, Australian" (Newcastle FOB, 6,000 kcal/kg NAR), USD/t
  (https://www.worldbank.org/en/research/commodity-markets). The European benchmark API2 (CIF ARA, used by EWI) is not
  freely available; South African coal is the closest free series (EWI period H2 2024 - H1 2025: 13.44 vs. API2
  14.30 €/MWh_th, i.e. about 6 % lower, roughly the sea freight to Europe). Converted with the same ECB rates;
  6,000 kcal/kg NAR = 6.978 MWh/t (net calorific value), so €/MWh_th here already refers to Hi.
- CO2: EEX EUA Primary Market Auction Report (https://www.eex.com/en/market-data/environmentals/eu-ets-auctions),
  one row per auction with clearing price and volume. Only EUA (contract T3PA, aviation allowances dropped) and
  only auctions that cleared. EEX runs the common EU platform plus the German and Polish auctions, so this is
  practically all EU primary-market auctions since 2021 (UK auctions on ICE until 2020 are not included).

Output: data/processed/fuel_co2_prices_annual.csv
  gas_ttf_usd_mmbtu      annual mean TTF as published, USD/MMBtu
  gas_ttf_eur_mwh        annual mean TTF, €/MWh (Hs)
  gas_months             months in the mean (< 12 = year not complete)
  coal_{sa,au}_usd_t     annual mean coal price as published, USD/t (sa = South African, au = Australian)
  coal_{sa,au}_eur_t     the same in €/t
  coal_{sa,au}_eur_mwh   the same in €/MWh_th (net calorific value)
  eua_eur_t              volume-weighted mean auction clearing price, all EEX EUA auctions, €/t CO2
  eua_de_eur_t           the same, German auctions only (the figure DEHSt/UBA report)
  eua_auctions           number of auctions in the mean

Output: data/processed/fuel_co2_prices_monthly.csv (same sources, one row per month; used by the grid model for
monthly plant costs)
  gas_ttf_eur_mwh        monthly TTF, €/MWh (Hs)
  coal_sa_eur_mwh        monthly South African coal, €/MWh_th (Hi)
  eua_eur_t              volume-weighted mean clearing price of all EEX EUA auctions in the month, €/t CO2

Run:  .venv/bin/python scripts/fetch_fuel_co2_prices.py   (use --refresh to re-download raw data)
"""

import argparse
import io
import re
import zipfile

import pandas as pd
import requests

from fetch_prices import OUT, RAW

START_YEAR = 2015
MWH_PER_MMBTU = 0.293071
MWH_PER_T_COAL = 6000 * 4.1868 / 3600  # 6,000 kcal/kg NAR -> 6.978 MWh/t

GAS_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASEUUSDM"
PINK_SHEET_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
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


def fx_rate(refresh: bool) -> pd.Series:
    fx = pd.read_csv(io.BytesIO(download(FX_URL, RAW / "fx_usd_per_eur_ECB.csv", refresh)))
    return fx.set_index(pd.to_datetime(fx["TIME_PERIOD"]))["OBS_VALUE"]


def gas_monthly(refresh: bool) -> pd.DataFrame:
    g = pd.read_csv(io.BytesIO(download(GAS_URL, RAW / "gas_ttf_PNGASEUUSDM.csv", refresh)),
                    index_col=0, parse_dates=True).iloc[:, 0]
    m = pd.concat({"usd_mmbtu": g, "usd_per_eur": fx_rate(refresh)}, axis=1).dropna()
    m = m[m.index.year >= START_YEAR]
    m["eur_mwh"] = m["usd_mmbtu"] / m["usd_per_eur"] / MWH_PER_MMBTU
    return m


def gas(refresh: bool) -> pd.DataFrame:
    m = gas_monthly(refresh)
    y = m.groupby(m.index.year).agg(gas_ttf_usd_mmbtu=("usd_mmbtu", "mean"), gas_ttf_eur_mwh=("eur_mwh", "mean"),
                                    gas_months=("eur_mwh", "count"))
    return y


def pink_sheet(refresh: bool) -> bytes:
    path = RAW / "worldbank_pink_sheet_monthly.xlsx"
    if path.exists() and not refresh:
        return path.read_bytes()
    # the file URL changes with every monthly release, so take the current link from the landing page
    page = requests.get(PINK_SHEET_PAGE, timeout=120).text
    url = re.search(r'https://[^"]*CMO-Historical-Data-Monthly\.xlsx', page).group(0)
    return download(url, path, refresh=True)


def coal_monthly(refresh: bool) -> pd.DataFrame:
    x = pd.read_excel(io.BytesIO(pink_sheet(refresh)), sheet_name="Monthly Prices", header=None)
    header = x.index[x.eq("Coal, Australian").any(axis=1)][0]
    x = x.iloc[header + 2:].set_axis(x.iloc[header], axis=1)
    x.index = pd.to_datetime(x.iloc[:, 0].str.replace("M", "-"), format="%Y-%m")
    usd = pd.DataFrame({"sa": pd.to_numeric(x["Coal, South African **"], errors="coerce"),
                        "au": pd.to_numeric(x["Coal, Australian"], errors="coerce")})
    usd = usd[usd.index.year >= START_YEAR].dropna()
    eur = usd.div(fx_rate(refresh), axis=0).dropna()
    out = {}
    for k in ("sa", "au"):
        out[f"coal_{k}_usd_t"] = usd[k].loc[eur.index]
        out[f"coal_{k}_eur_t"] = eur[k]
        out[f"coal_{k}_eur_mwh"] = eur[k] / MWH_PER_T_COAL
    return pd.DataFrame(out)


def coal(refresh: bool) -> pd.DataFrame:
    m = coal_monthly(refresh)
    y = m.groupby(m.index.year).mean()
    y["coal_months"] = m.groupby(m.index.year).size()
    return y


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


def auctions(refresh: bool) -> pd.DataFrame:
    EEX_DIR.mkdir(exist_ok=True)
    frames = []
    archive = zipfile.ZipFile(io.BytesIO(download(EEX_ARCHIVE, EEX_DIR / "auction_report_2012-2025.zip", refresh)))
    for name in archive.namelist():
        if name.endswith((".xls", ".xlsx")) and int(name.rsplit("report-", 1)[1][:4]) >= START_YEAR:
            frames.append(read_auction_sheet(archive.read(name)))
    frames.append(read_auction_sheet(download(EEX_CURRENT, EEX_DIR / "auction_report_2026.xlsx", refresh)))
    a = pd.concat(frames)
    a["value"] = a["price"] * a["volume"]
    return a


def eua(refresh: bool) -> pd.DataFrame:
    a = auctions(refresh)
    a["year"] = a["date"].dt.year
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

    df = gas(args.refresh).join(coal(args.refresh), how="outer").join(eua(args.refresh), how="outer")
    df = df.rename_axis("year")
    df.to_csv(OUT / "fuel_co2_prices_annual.csv", float_format="%.2f")
    print(df.round(2).to_string())

    a = auctions(args.refresh)
    by_month = a.groupby(a["date"].dt.to_period("M"))
    eua_m = (by_month["value"].sum() / by_month["volume"].sum()).rename("eua_eur_t")
    eua_m.index = eua_m.index.to_timestamp()
    monthly = pd.concat([gas_monthly(args.refresh)["eur_mwh"].rename("gas_ttf_eur_mwh"),
                         coal_monthly(args.refresh)["coal_sa_eur_mwh"], eua_m], axis=1)
    monthly.index = monthly.index.strftime("%Y-%m")
    monthly.rename_axis("month").to_csv(OUT / "fuel_co2_prices_monthly.csv", float_format="%.2f")
    print(monthly.loc["2025-01":"2025-12"].round(2).to_string())


if __name__ == "__main__":
    main()
