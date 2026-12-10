"""Annual household price components (Eurostat) vs. annual wholesale price for DE, ES, PL and IT.

Sources
- Wholesale: day-ahead prices via Energy-Charts API (Fraunhofer ISE), bidding zones DE-LU, ES, PL, IT-North.
  Original sources: Bundesnetzagentur | SMARD.de (DE-LU, CC BY 4.0) and OMIE (ES).
- Retail: Eurostat nrg_pc_204_c, annual price components for households (band DC: 2,500-4,999 kWh/year)

Output
- data/processed/wholesale_annual.csv          annual day-ahead averages
- data/processed/retail_components_annual.csv  Eurostat components, band DC
- figures/price_components_DC.pdf               (a) household price per year, (b) its components in the last year with
                                               the mean of the other three and Germany's gap (since 2026-12-10, Lukas)

Also provides the shared download helpers and colours for household_price_breakdown.py and plot_price_table.py.
The full pipeline (half-yearly retail, band IE, time-series charts) was in archive/full_pipeline/ (deleted 2026-12-01; in git at 75f9781b).

Run:  .venv/bin/python scripts/fetch_prices.py          (use --refresh to re-download raw data)
"""

import argparse
import json
import os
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
FIG = Path(os.environ.get("FIG_DIR") or ROOT / "figures")  # FIG_DIR: write previews elsewhere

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


def plot_components(band: str, comp: pd.DataFrame, annual: pd.DataFrame, font: str = "TeX Gyre Heros",
                    name: str | None = None):
    """Household prices of the four countries in two panels (Lukas 2026-12-10, redesigned like the gas figure):
    (a) the price incl. all taxes per year, Germany highlighted: Germany is highest since 2023;
    (b) the 2025 price split into Eurostat's components per country, sorted, plus the mean of the other three, whose
    open box is Germany's gap (the text splits that gap: network about half, taxes a quarter, energy the rest).
    Diamonds on the bars: the annual mean day-ahead price of the country's bidding zone (Italy: North).

    Eurostat's TAX_FEE_LEV_CHRG already contains VAT (NRG_SUP + NETC + TAX_FEE_LEV_CHRG = price incl. all taxes), so
    VAT is split out of it here to avoid counting it twice.
    """
    import thesis_style
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.transforms import blended_transform_factory
    labels = {"NRG_SUP": "Energy & supply", "NETC": "Network costs", "TAX_EXCL_VAT": "Taxes and levies (excl. VAT)",
              "VAT": "VAT"}
    colours = dict(zip(labels, thesis_style.COMPONENT.values()))
    comp, annual = comp.astype({"year": int}), annual.astype({"year": int})  # fresh downloads carry the year as text
    c = comp[(comp["band"] == band) & comp["nrg_prc"].isin(["NRG_SUP", "NETC", "TAX_FEE_LEV_CHRG", "VAT"])]
    piv = c.pivot_table(index=["year", "geo"], columns="nrg_prc", values="value").fillna(0) * 100  # ct/kWh
    piv["TAX_EXCL_VAT"] = piv["TAX_FEE_LEV_CHRG"] - piv["VAT"]
    piv["total"] = piv[list(labels)].sum(axis=1)
    piv["wholesale"] = annual.set_index(["year", "geo"])["wholesale_eur_kwh"] * 100
    years = sorted(piv.index.get_level_values("year").unique())
    last = years[-1]
    names = {"DE": "Germany", "ES": "Spain", "PL": "Poland", "IT": "Italy"}

    thesis_style.use(font)
    ink, muted = thesis_style.INK, thesis_style.MUTED
    W, H = thesis_style.TEXT_WIDTH, 2.6
    top, bottom = 0.5, 0.24
    plot_h = H - top - bottom
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes((0.30 / W, bottom / H, 1.38 / W, plot_h / H))
    ax_b = fig.add_axes((3.22 / W, bottom / H, 2.72 / W, plot_h / H))

    # (a) the price per year: Germany blue, the others grey, named at the line ends
    tot = piv["total"].unstack("geo")
    end_y = {}
    for geo in ["ES", "PL", "IT", "DE"]:
        de = geo == "DE"
        col = thesis_style.GERMANY if de else "#a8a79f"
        ax_a.plot(years, tot[geo], color=col, lw=1.6 if de else 1.1, zorder=3 if de else 2)
        ax_a.scatter(years, tot[geo], s=14 if de else 9, color=col, edgecolor="white", linewidth=0.7,
                     zorder=4 if de else 2)
        end_y[geo] = tot.loc[last, geo]
    nudge = {"ES": 1.5, "PL": -1.5}  # Spain and Poland end 0.1 ct apart
    for geo, y in end_y.items():
        de = geo == "DE"
        ax_a.text(last + 0.15, y + nudge.get(geo, 0), f"{names[geo]} {y:.1f}", va="center",
                  color=thesis_style.GERMANY if de else muted, fontweight="bold" if de else "normal")
    ax_a.set_xticks(years, [str(y) for y in years])
    ax_a.set_xlim(years[0] - 0.25, last + 0.1)
    ax_a.set_ylim(0, 45)
    ax_a.set_yticks(range(0, 46, 10))
    thesis_style.baseline(ax_a)
    ax_a.set_title(f"(a) Household price, ct/kWh", pad=6)

    # (b) the last year, split into the components, sorted; the mean of the other three below
    order = tot.loc[last].sort_values(ascending=False).index.tolist()
    order = ["DE"] + [g for g in order if g != "DE"]
    rows = [(names[g], piv.loc[(last, g)]) for g in order]
    mean = piv.loc[last].drop("DE").mean()
    rows.append(("Mean of the\nother three", mean))
    ypos = [0, 1, 2, 3, 4.35]
    bh = 0.62
    xmax = 39.0
    x_per_in = xmax / 2.72  # ct per inch of the axes: decides whether a value fits into its segment
    col = blended_transform_factory(ax_b.transAxes, ax_b.transData)  # the totals: one aligned column
    for (label, r), y in zip(rows, ypos):
        x = 0.0
        for k in labels:
            v = r[k]
            ax_b.barh(y, v, left=x, height=bh, color=colours[k], edgecolor="white", linewidth=0.7, zorder=2)
            if v / x_per_in >= 0.19:  # the value fits with some padding
                dark = k in ("NETC", "TAX_EXCL_VAT")
                ax_b.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", color="white" if dark else ink,
                          zorder=3)
            x += v
        ax_b.text(1.015, y, f"{x:.1f}", ha="left", va="center", fontweight="bold", transform=col,
                  color=thesis_style.GERMANY if label == "Germany" else ink)
        ax_b.plot(r["wholesale"], y - bh / 2, marker="D", ms=4.2, color=thesis_style.PRICE, markeredgecolor="white",
                  markeredgewidth=0.7, linestyle="none", zorder=4)
    # Germany's gap: an open box on the mean bar, up to the German price
    gap = rows[0][1]["total"] - mean["total"]
    ax_b.add_patch(Rectangle((mean["total"], ypos[-1] - bh / 2), gap, bh, fill=False, edgecolor=muted, lw=0.7,
                             ls=(0, (2, 1.5)), zorder=2))
    ax_b.text(mean["total"] + gap / 2, ypos[-1], f"+{gap:.1f}", ha="center", va="center", color=muted, zorder=3)
    ax_b.set_yticks(ypos, [r[0] for r in rows])
    ax_b.tick_params(axis="y", labelcolor=ink)
    ax_b.get_yticklabels()[0].set_fontweight("bold")
    ax_b.get_yticklabels()[0].set_color(thesis_style.GERMANY)
    ax_b.set_ylim(ypos[-1] + 0.55, -0.55)
    ax_b.set_xlim(0, xmax)
    ax_b.grid(False)
    ax_b.spines["bottom"].set_visible(False)
    ax_b.set_xticks([])
    ax_b.axhline((ypos[3] + ypos[4]) / 2, color=thesis_style.GRID, lw=0.6, xmin=-0.27, xmax=1.1, clip_on=False)
    ax_b.set_title(f"(b) Its components in {last}, ct/kWh", pad=6, x=-0.27)

    # one legend row across the top, for (b)
    handles = [Patch(color=colours[k], label=lab) for k, lab in labels.items()]
    handles.append(Line2D([], [], marker="D", ms=4.2, color=thesis_style.PRICE, markeredgecolor="white",
                          linestyle="none", label="Wholesale price"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.30 / W, 1 - 0.04 / H), ncol=5,
               columnspacing=1.3)
    fig.savefig(FIG / f"{name or 'price_components_' + band}.pdf")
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
