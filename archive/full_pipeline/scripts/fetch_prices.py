"""Download and compare wholesale (day-ahead) and retail electricity prices for Germany and Spain.

Sources
- Wholesale: day-ahead prices via Energy-Charts API (Fraunhofer ISE), bidding zones DE-LU and ES.
  Original sources: Bundesnetzagentur | SMARD.de (DE-LU, CC BY 4.0) and OMIE (ES).
- Retail: Eurostat
    nrg_pc_204   household prices, half-yearly       (band DC: 2,500-4,999 kWh/year)
    nrg_pc_205   non-household prices, half-yearly   (band IE: 20,000-69,999 MWh/year)
    nrg_pc_204_c / nrg_pc_205_c   annual price components

Run:  .venv/bin/python scripts/fetch_prices.py          (use --refresh to re-download raw data)
"""

import argparse
import json
import time
from datetime import date
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures"

START_YEAR = 2022
END_YEAR = 2026
# Eurostat geo code -> bidding zone. Italy has several zones; IT-North is used as a proxy for the national PUN.
COUNTRIES = {"DE": "DE-LU", "ES": "ES", "PL": "PL", "IT": "IT-North"}
COUNTRY_NAMES = {"DE": "Germany", "ES": "Spain", "PL": "Poland", "IT": "Italy (wholesale: IT-North zone)"}
BANDS = {
    "DC": {"dataset": "nrg_pc_204", "nrg_cons": "KWH2500-4999", "label": "Households, band DC (2,500–4,999 kWh)"},
    "IE": {"dataset": "nrg_pc_205", "nrg_cons": "MWH20000-69999", "label": "Non-households, band IE (20–70 GWh)"},
}
# Price a customer actually bears: households pay everything, businesses recover VAT and some levies.
RELEVANT_TAX = {"DC": "I_TAX", "IE": "X_VAT"}

EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
ENERGY_CHARTS_API = "https://api.energy-charts.info/price"

# Reference palette (dataviz skill, light mode), fixed order
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------- wholesale

def get_json(url: str, params: dict, attempts: int = 6) -> dict:
    """GET with backoff; the Energy-Charts API answers 429 when queried too quickly."""
    for i in range(attempts):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code != 429:
            r.raise_for_status()
            time.sleep(2)
            return r.json()
        wait = 15 * (i + 1)
        print(f"  rate-limited, waiting {wait}s...")
        time.sleep(wait)
    r.raise_for_status()


def fetch_wholesale(bzn: str, refresh: bool) -> pd.Series:
    """Day-ahead prices in EUR/MWh, indexed by local (Europe/Berlin) time, at native resolution."""
    cache = RAW / f"wholesale_{bzn}.csv"
    if cache.exists() and not refresh:
        s = pd.read_csv(cache, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True).tz_convert("Europe/Berlin")
        return s

    parts = []
    for year in range(START_YEAR, END_YEAR + 1):
        end = min(date(year, 12, 31), date.today())
        if end < date(year, 1, 1):
            break
        d = get_json(ENERGY_CHARTS_API, {"bzn": bzn, "start": f"{year}-01-01", "end": end.isoformat()})
        idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
        parts.append(pd.Series(d["price"], index=idx, name="eur_per_mwh", dtype=float))
        print(f"  {bzn} {year}: {len(idx)} values")
    s = pd.concat(parts)
    s = s[~s.index.duplicated()].sort_index()
    s.to_csv(cache, index_label="time_utc")
    return s.tz_convert("Europe/Berlin")


def half_year_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}-S{1 if ts.month <= 6 else 2}"


def aggregate_wholesale(prices: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hourly -> monthly / half-yearly / annual averages (EUR/kWh, unweighted by load).

    Since 1 Oct 2025 the day-ahead market runs in 15-minute steps, so everything is first
    averaged to hours; otherwise 15-minute periods would weigh four times as much as hourly ones.
    """
    monthly, half, annual = [], [], []
    for geo, s in prices.items():
        hourly = s.resample("h").mean().dropna() / 1000  # EUR/kWh
        df = hourly.to_frame("wholesale").assign(geo=geo)
        df["month"] = df.index.strftime("%Y-%m")
        df["period"] = [half_year_label(t) for t in df.index]
        df["year"] = df.index.year.astype(str)
        monthly.append(df.groupby(["geo", "month"])["wholesale"].agg(["mean", "count"]).reset_index())
        half.append(df.groupby(["geo", "period"])["wholesale"].agg(["mean", "count"]).reset_index())
        annual.append(df.groupby(["geo", "year"])["wholesale"].agg(["mean", "count"]).reset_index())
    rename = {"mean": "wholesale_eur_kwh", "count": "hours"}
    return (pd.concat(monthly).rename(columns=rename),
            pd.concat(half).rename(columns=rename),
            pd.concat(annual).rename(columns=rename))


# ---------------------------------------------------------------- Eurostat

def fetch_eurostat(dataset: str, params: dict, refresh: bool, cache_name: str | None = None) -> pd.DataFrame:
    """Download a Eurostat dataset (JSON-stat 2.0) and flatten it to a long table."""
    cache = RAW / (cache_name or f"{dataset}_{params.get('nrg_cons', 'all')}.json")
    if cache.exists() and not refresh:
        d = json.loads(cache.read_text())
    else:
        r = requests.get(f"{EUROSTAT_API}/{dataset}", params={"format": "JSON", "lang": "EN", **params}, timeout=120)
        r.raise_for_status()
        d = r.json()
        cache.write_text(json.dumps(d))

    dims = d["id"]
    codes = [sorted(d["dimension"][k]["category"]["index"], key=d["dimension"][k]["category"]["index"].get) for k in dims]
    rows = []
    for flat, combo in enumerate(product(*codes)):
        v = d["value"].get(str(flat))
        if v is not None:
            rows.append(dict(zip(dims, combo), value=v))
    return pd.DataFrame(rows)


def fetch_retail(refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    geo = list(COUNTRIES)
    retail, components = [], []
    for band, cfg in BANDS.items():
        df = fetch_eurostat(cfg["dataset"], {"geo": geo, "nrg_cons": cfg["nrg_cons"], "currency": "EUR",
                                             "unit": "KWH", "sinceTimePeriod": f"{START_YEAR}-S1"}, refresh)
        wide = df.pivot_table(index=["geo", "time"], columns="tax", values="value").reset_index()
        retail.append(wide.rename(columns={"time": "period"}).assign(band=band))

        df = fetch_eurostat(cfg["dataset"] + "_c", {"geo": geo, "nrg_cons": cfg["nrg_cons"], "currency": "EUR",
                                                    "sinceTimePeriod": str(START_YEAR)}, refresh)
        components.append(df.rename(columns={"time": "year"}).assign(band=band)[["geo", "band", "year", "nrg_prc", "value"]])
    return pd.concat(retail), pd.concat(components)


# ---------------------------------------------------------------- analysis

def build_gap_table(retail: pd.DataFrame, half: pd.DataFrame) -> pd.DataFrame:
    """Half-yearly retail vs wholesale, with the gap split into the Eurostat tax levels (EUR/kWh)."""
    t = retail.merge(half, on=["geo", "period"], how="left")
    t["gap_excl_taxes"] = t["X_TAX"] - t["wholesale_eur_kwh"]   # network, supply costs, hedging, margin
    t["taxes_levies_non_recoverable"] = t["X_VAT"] - t["X_TAX"]
    t["vat_and_recoverable"] = t["I_TAX"] - t["X_VAT"]
    t["relevant_retail"] = [row[RELEVANT_TAX[row["band"]]] for _, row in t.iterrows()]
    t["relevant_tax_level"] = t["band"].map(RELEVANT_TAX)
    t["gap_total"] = t["relevant_retail"] - t["wholesale_eur_kwh"]
    t["wholesale_share_of_retail"] = t["wholesale_eur_kwh"] / t["relevant_retail"]
    cols = ["band", "geo", "period", "hours", "wholesale_eur_kwh", "X_TAX", "X_VAT", "I_TAX", "relevant_tax_level",
            "relevant_retail", "gap_total", "gap_excl_taxes", "taxes_levies_non_recoverable", "vat_and_recoverable",
            "wholesale_share_of_retail"]
    return t[cols].sort_values(["band", "geo", "period"]).round(4)


# ---------------------------------------------------------------- figures

def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def period_bounds(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    y, s = int(period[:4]), period[-1]
    start = pd.Timestamp(y, 1 if s == "1" else 7, 1)
    return start, start + pd.DateOffset(months=6)


def plot_timeseries(band: str, monthly: pd.DataFrame, gap: pd.DataFrame):
    """Monthly wholesale price vs half-yearly retail price, one panel per country."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharey=True, sharex=True)
    axes = axes.flatten()
    tax_label = {"I_TAX": "incl. all taxes", "X_VAT": "excl. VAT & recoverable taxes"}[RELEVANT_TAX[band]]
    series = [("relevant_retail", f"Retail price ({tax_label})", C_ORANGE),
              ("X_TAX", "Retail price excl. taxes & levies", C_AQUA)]
    for ax, geo in zip(axes, COUNTRIES):
        m = monthly[monthly["geo"] == geo]
        x = pd.to_datetime(m["month"]) + pd.Timedelta(days=14)
        ax.plot(x, m["wholesale_eur_kwh"] * 100, color=C_BLUE, lw=2, label="Wholesale day-ahead (monthly avg.)")
        g = gap[(gap["band"] == band) & (gap["geo"] == geo)]
        for col, label, color in series:
            for i, (_, row) in enumerate(g.iterrows()):
                a, b = period_bounds(row["period"])
                ax.plot([a, b], [row[col] * 100] * 2, color=color, lw=2.5, solid_capstyle="round",
                        label=label if i == 0 else None)
        ax.set_title(COUNTRY_NAMES[geo], loc="left", color=TEXT, fontsize=11, fontweight="bold")
        style_axes(ax)
    for ax in axes[::2]:
        ax.set_ylabel("ct/kWh", color=TEXT_2)
    axes[0].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle(f"Wholesale vs. retail electricity prices – {BANDS[band]['label']}", x=0.01, ha="left",
                 color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / f"wholesale_vs_retail_{band}.png", dpi=200)
    plt.close(fig)


def plot_components(band: str, comp: pd.DataFrame, annual: pd.DataFrame):
    """Annual retail price split into Eurostat components, with the wholesale average as a marker.

    Eurostat's TAX_FEE_LEV_CHRG already contains VAT (NRG_SUP + NETC + TAX_FEE_LEV_CHRG = price incl.
    all taxes), so VAT is split out of it here to avoid counting it twice.
    """
    parts = [("NRG_SUP", "Energy & supply", C_BLUE), ("NETC", "Network costs", C_ORANGE),
             ("TAX_EXCL_VAT", "Taxes, fees, levies & charges (excl. VAT)", C_AQUA), ("VAT", "VAT", C_YELLOW)]
    c = comp[(comp["band"] == band) & comp["nrg_prc"].isin(["NRG_SUP", "NETC", "TAX_FEE_LEV_CHRG", "VAT"])]
    piv = c.pivot_table(index=["geo", "year"], columns="nrg_prc", values="value").fillna(0)
    piv["TAX_EXCL_VAT"] = piv["TAX_FEE_LEV_CHRG"] - piv["VAT"]
    years = sorted(piv.index.get_level_values("year").unique())

    fig, ax = plt.subplots(figsize=(13, 4.8))
    n = len(COUNTRIES)
    width, labels, xs = 0.8 / n, [], []
    for gi, geo in enumerate(COUNTRIES):
        for yi, year in enumerate(years):
            x = yi * 1.1 + (gi - (n - 1) / 2) * (width + 0.02)
            xs.append(x)
            labels.append(f"{geo}\n{year}")
            if (geo, year) not in piv.index:
                continue
            pos = neg = 0.0
            for code, label, color in parts:
                v = piv.loc[(geo, year)].get(code, 0) * 100
                bottom = pos if v >= 0 else neg
                ax.bar(x, v, width, bottom=bottom, color=color, edgecolor="white", linewidth=1.5,
                       label=label if (gi, yi) == (0, 0) else None)
                pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
            w = annual[(annual["geo"] == geo) & (annual["year"] == year)]
            if not w.empty:
                ax.plot(x, w["wholesale_eur_kwh"].iloc[0] * 100, marker="D", ms=8, color=TEXT,
                        markeredgecolor="white", linestyle="none",
                        label="Wholesale day-ahead (annual avg.)" if (gi, yi) == (0, 0) else None)
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("ct/kWh", color=TEXT_2)
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9, labelcolor=TEXT_2)
    ax.set_title(f"Retail price components vs. wholesale price – {BANDS[band]['label']}", loc="left",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"price_components_{band}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download raw data")
    args = ap.parse_args()
    for p in (RAW, OUT, FIG):
        p.mkdir(parents=True, exist_ok=True)

    print("Wholesale prices (Energy-Charts)...")
    prices = {geo: fetch_wholesale(bzn, args.refresh) for geo, bzn in COUNTRIES.items()}
    monthly, half, annual = aggregate_wholesale(prices)

    print("Retail prices (Eurostat)...")
    retail, components = fetch_retail(args.refresh)

    gap = build_gap_table(retail, half)
    monthly.round(5).to_csv(OUT / "wholesale_monthly.csv", index=False)
    half.round(5).to_csv(OUT / "wholesale_halfyear.csv", index=False)
    annual.round(5).to_csv(OUT / "wholesale_annual.csv", index=False)
    components.to_csv(OUT / "retail_components_annual.csv", index=False)
    gap.to_csv(OUT / "retail_vs_wholesale_halfyear.csv", index=False)

    for band in BANDS:
        plot_timeseries(band, monthly, gap)
        plot_components(band, components, annual)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(gap[["band", "geo", "period", "wholesale_eur_kwh", "X_TAX", "relevant_retail", "gap_total",
                   "wholesale_share_of_retail"]].to_string(index=False))
    print(f"\nWrote CSVs to {OUT} and figures to {FIG}")


if __name__ == "__main__":
    main()
