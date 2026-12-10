"""Annual household price components (Eurostat) vs. annual wholesale price for DE, ES, PL and IT.

Sources
- Wholesale: day-ahead prices via Energy-Charts API (Fraunhofer ISE), bidding zones DE-LU, ES, PL, IT-North.
  Original sources: Bundesnetzagentur | SMARD.de (DE-LU, CC BY 4.0) and OMIE (ES).
- Retail: Eurostat nrg_pc_204_c, annual price components for households (band DC: 2,500-4,999 kWh/year)

Output
- data/processed/wholesale_annual.csv          annual day-ahead averages
- data/processed/retail_components_annual.csv  Eurostat components, band DC
- figures/price_components_DC.pdf

Also provides the shared download helpers and colours for household_price_breakdown.py and plot_price_table.py.
The full pipeline (half-yearly retail, band IE, time-series charts) was in archive/full_pipeline/ (deleted 2026-12-01; in git at 75f9781b).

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
BANDS = {
    "DC": {"dataset": "nrg_pc_204", "nrg_cons": "KWH2500-4999", "label": "Households, band DC (2,500–4,999 kWh)"},
}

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


def aggregate_wholesale(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Hourly -> annual averages (EUR/kWh, unweighted by load).

    Since 1 Oct 2025 the day-ahead market runs in 15-minute steps, so everything is first
    averaged to hours; otherwise 15-minute periods would weigh four times as much as hourly ones.
    """
    annual = []
    for geo, s in prices.items():
        hourly = s.resample("h").mean().dropna() / 1000  # EUR/kWh
        df = hourly.to_frame("wholesale").assign(geo=geo, year=hourly.index.year.astype(str))
        annual.append(df.groupby(["geo", "year"])["wholesale"].agg(["mean", "count"]).reset_index())
    return pd.concat(annual).rename(columns={"mean": "wholesale_eur_kwh", "count": "hours"})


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


def fetch_components(refresh: bool) -> pd.DataFrame:
    geo = list(COUNTRIES)
    components = []
    for band, cfg in BANDS.items():
        df = fetch_eurostat(cfg["dataset"] + "_c", {"geo": geo, "nrg_cons": cfg["nrg_cons"], "currency": "EUR",
                                                    "sinceTimePeriod": str(START_YEAR)}, refresh)
        components.append(df.rename(columns={"time": "year"}).assign(band=band)[["geo", "band", "year", "nrg_prc", "value"]])
    return pd.concat(components)


# ---------------------------------------------------------------- figures

def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_components(band: str, comp: pd.DataFrame, annual: pd.DataFrame):
    """Annual retail price split into Eurostat components, with the wholesale average as a marker.

    Eurostat's TAX_FEE_LEV_CHRG already contains VAT (NRG_SUP + NETC + TAX_FEE_LEV_CHRG = price incl.
    all taxes), so VAT is split out of it here to avoid counting it twice.
    """
    parts = [("NRG_SUP", "Energy & supply", C_BLUE), ("NETC", "Network costs", C_ORANGE),
             ("TAX_EXCL_VAT", "Taxes, fees and levies (excl. VAT)", C_AQUA), ("VAT", "VAT", C_YELLOW)]
    c = comp[(comp["band"] == band) & comp["nrg_prc"].isin(["NRG_SUP", "NETC", "TAX_FEE_LEV_CHRG", "VAT"])]
    piv = c.pivot_table(index=["geo", "year"], columns="nrg_prc", values="value").fillna(0)
    piv["TAX_EXCL_VAT"] = piv["TAX_FEE_LEV_CHRG"] - piv["VAT"]
    years = sorted(piv.index.get_level_values("year").unique())

    # One panel per country (shared y axis), years on the x axis: reads as "how each country developed" and
    # keeps the country names out of the tick labels. Drawn at printed size, no title (the LaTeX caption has it).
    import thesis_style
    thesis_style.use()
    names = {"DE": "Germany", "ES": "Spain", "PL": "Poland", "IT": "Italy"}
    fig, axes = plt.subplots(1, len(COUNTRIES), figsize=(thesis_style.TEXT_WIDTH, 2.9), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.80, bottom=0.10, wspace=0.08)
    for ax, geo in zip(axes, COUNTRIES):
        for x, year in enumerate(years):
            if (geo, year) not in piv.index:
                continue
            pos = 0.0
            for code, label, color in parts:
                v = piv.loc[(geo, year)].get(code, 0) * 100
                ax.bar(x, v, 0.72, bottom=pos, color=color, edgecolor="white", linewidth=0.8,
                       label=label if (geo, x) == ("DE", 0) else None)
                pos += v
            w = annual[(annual["geo"] == geo) & (annual["year"] == year)]
            top = max(pos, w["wholesale_eur_kwh"].iloc[0] * 100 + 0.9) if not w.empty else pos
            ax.text(x, top + 0.6, f"{pos:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
            if not w.empty:
                ax.plot(x, w["wholesale_eur_kwh"].iloc[0] * 100, marker="D", ms=5, color=TEXT,
                        markeredgecolor="white", markeredgewidth=0.8, linestyle="none",
                        label="Wholesale day-ahead price (annual mean)" if (geo, x) == ("DE", 0) else None)
        ax.set_xticks(range(len(years)), [str(y) for y in years])
        ax.set_title(names.get(geo, geo), fontsize=9, color=TEXT, pad=4)
        style_axes(ax)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(years) - 0.4)
    axes[0].set_ylabel("ct/kWh", color=TEXT_2)
    axes[0].set_ylim(0, 45)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, labelcolor=TEXT_2,
               handlelength=1.2, columnspacing=1.2)
    fig.savefig(FIG / f"price_components_{band}.pdf")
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
    annual = aggregate_wholesale(prices)

    print("Retail price components (Eurostat)...")
    components = fetch_components(args.refresh)

    annual.round(5).to_csv(OUT / "wholesale_annual.csv", index=False)
    components.to_csv(OUT / "retail_components_annual.csv", index=False)
    for band in BANDS:
        plot_components(band, components, annual)
    print(f"\nWrote CSVs to {OUT} and figures to {FIG}")


if __name__ == "__main__":
    main()
