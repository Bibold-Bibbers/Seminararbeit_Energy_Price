"""Grid model: redispatch costs per hour and quarter, compared with the BNetzA quarterly figures, and an EDA of the
model's redispatch costs (Lukas 2026-11-06).

Model costs (main model, n-1 on 380 kV with 120 % after an outage, suffix SFX) are rebuilt per hour and plant piece
from the run's own output (n1_redispatch_plants_*.npz, n1_plant_pieces_*.csv) with the run's definition
(n1_redispatch.report): plants up = MW × the block's marginal cost (fuel + CO2 at monthly prices,
network.build_network), plants down = the same cost saved, grid reserve = its monthly cost, wind/solar curtailment =
CURTAIL_COST (46 €/MWh, the BNetzA 2025 compensation per MWh). Net = up − down saving + reserve + curtailment. The
change cost of the solve (c = 20 €/MW) is a solver penalty and not a cost. Check: the year equals the run's summary.
Variant "calc": the model's conventional volumes at the TSOs' calculatory prices valid in that quarter (2024/25 for
Jan–Sep, 2025/26 for Oct–Dec; validate_bnetza.py shows the year at the 2025/26 and 2026/27 prices).

Official figures: data/raw/grid/bnetza_congestion_management_2025_quarterly.csv, from the BNetzA's quarterly SMARD
articles (SOURCES), revised values where published (Q1, Q2), else the original. Q4 is published only as a total: its
split by category is derived as full year − Q1–Q3 and flagged (alternative with the original Q1–Q3 values in the
table); the four quarter totals do not add up to the full-year total (revisions), the gap is reported. BNetzA's
wind/solar compensation includes curtailment for distribution-grid congestion (~35 % in 2025), which the model does
not cover; grid reserve fixed costs and countertrading are not modelled.

Times: quarters, months, days and hours of the day in CET (UTC+1 all year, decided 2026-11-06). The model runs in UTC;
its one hour that falls on 1 Jan 2026 in CET is counted in Q4 / December so the year stays complete.

Outputs
- data/processed/grid/redispatch_costs_hourly_2025.csv     per hour (CET): volumes [MWh] and costs [€] by kind,
                                                           drivers (wind, solar, load, lines over 100 %) (git-ignored)
- data/processed/grid/redispatch_costs_quarterly_2025.csv  per quarter and year: model vs. BNetzA by category
- data/processed/grid/redispatch_costs_by_type_2025.csv    by kind and plant type / technology, with €/MWh
- data/processed/grid/redispatch_costs_by_region_2025.csv  by region (34 clusters)
- data/processed/grid/redispatch_costs_top_days_2025.csv   the 15 most expensive days and their drivers
- figures/grid_redispatch_costs_quarterly_2025.pdf         model vs. BNetzA per quarter (costs and volumes)
- figures/grid_redispatch_costs_eda_2025.pdf               month, hour of day, concentration, region, €/MWh, wind

Run:  .venv/bin/python scripts/grid/redispatch_costs.py   (~30 s)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bottlenecks import FIG, INK, MUTED  # noqa: E402
from city_zones import REGIONS  # noqa: E402
from dashboard_data import SFX  # noqa: E402
from network import GRID, ROOT, build_network, conventional_blocks, monthly_costs, monthly_fuel_prices, read_inputs  # noqa: E402
from redispatch import CURTAIL_COST  # noqa: E402

OFFICIAL = ROOT / "data" / "raw" / "grid" / "bnetza_congestion_management_2025_quarterly.csv"
CALC = ROOT / "data" / "raw" / "grid" / "redispatch_calculatory_prices.csv"
SOURCES = {  # SMARD articles of the BNetzA (published; revised 2025 values appear in the 2026 articles)
    "smard_217642": "https://www.smard.de/page/home/topic-article/444/217642/uneinheitliche-entwicklungen",  # Q1 2025, 28.07.2025
    "smard_218106": "https://www.smard.de/page/en/topic-article/5892/218106/lower-costs-and-volume-of-measures",  # Q2 2025, 08.10.2025
    "smard_219200": "https://www.smard.de/page/home/topic-article/444/219200/volumen-und-kosten-gestiegen",  # Q3 2025, 16.01.2026
    "smard_220534": "https://www.smard.de/page/en/topic-article/5892/220534/volume-of-measures-stable-in-the-year-as-a-whole",  # Q4 + FY, 30.03.2026
    "smard_221272": "https://www.smard.de/page/en/topic-article/5892/221272/lower-volume-of-measures-and-costs",  # Q1 2026, revised Q1 2025, 10.08.2026
    "smard_221652": "https://www.smard.de/page/home/topic-article/444/221652/volumen-gesunken-kosten-leicht-gestiegen",  # Q2 2026, revised Q2 2025, 12.10.2026
}
CATS = {"cost_conventional_redispatch": "Conventional redispatch", "cost_re_compensation": "Wind/solar compensation",
        "cost_grid_reserve_calloff": "Grid reserve call-off", "cost_grid_reserve_fixed": "Grid reserve fixed costs",
        "cost_countertrading": "Countertrading"}
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
MODEL, CALC_COL, OFFICIAL_COL = "#2a78d6", "#eb6834", "#52514e"  # categorical slots 1, 2 + neutral reference (BNetzA)
UP, DOWN, CURT = "#e34948", "#2a78d6", "#1baf7a"  # up = red, down = blue (as the dashboard), curtailment = aqua
GRIDLINE, QUIET = "#e4e3dd", "#c9c8c2"


def moves(plants: dict, pieces: pd.DataFrame) -> pd.DataFrame:
    """One row per plant move and curtailment: hour (UTC index), cluster, type, kind (up, down, reserve, curtail),
    MWh and EUR (the cost; for down the saved cost as a positive number). Same definition as n1_redispatch.report."""
    mk = np.load(GRID / f"n1_market_dispatch_2025{SFX}.npz")  # same network as the run (UC: lignite per unit)
    uc = "unit_commitment" in mk.files and bool(mk["unit_commitment"])
    n = build_network(level="clusters", unit_commitment=uc)
    m = pieces[pieces["role"] == "market"].set_index("piece")
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")[m["block"].unique()]
    if uc:  # as redispatch.block_bounds: a block the market kept off pays its full average cost (+ stand-by per MW);
        # off = no market output (a block that is on runs at least at its minimum load)
        sb = n.generators_t.stand_by_cost.reindex(index=mc.index, columns=mc.columns).fillna(0.0).values
        market = pd.DataFrame(mk["p"], index=mk["hour"], columns=mk["block"].astype(str))\
            .reindex(index=range(len(mc)), columns=mc.columns)
        off = (market.abs() < 0.5).values & (sb > 0)
        mc = mc + np.where(off, sb / n.generators.loc[mc.columns, "p_nom"].values, 0.0)
    blk = m.loc[plants["piece"], "block"].values
    cost = mc.values[plants["hour"], mc.columns.get_indexer(blk)].astype(float)
    series, units, _ = read_inputs("clusters")
    load = series["load"].sum()
    reserve = conventional_blocks(units, "grid_reserve", load / load.sum())
    r_month = monthly_costs(reserve, monthly_fuel_prices())
    r = pieces[pieces["role"] == "grid_reserve"].set_index("piece")
    months = n.snapshots.month.values
    r_cost = r_month.loc[months[plants["r_hour"]]].values[np.arange(len(plants["r_hour"])),
                                                         r_month.columns.get_indexer(r.loc[plants["r_piece"], "block"])]
    cluster_of = pd.read_csv(GRID / "buses_clusters.csv").set_index("bus_id")["cluster"]
    up, down = plants["up"].astype(float), plants["down"].astype(float)
    cl, ty = m.loc[plants["piece"], "cluster"].values, m.loc[plants["piece"], "type"].values
    frames = []
    for kind, mw in (("up", up), ("down", down)):
        k = mw > 0
        frames.append(pd.DataFrame({"hour": plants["hour"][k], "cluster": cl[k], "type": ty[k], "kind": kind,
                                    "MWh": mw[k], "EUR": (mw * cost)[k]}))
    frames.append(pd.DataFrame({"hour": plants["r_hour"], "cluster": r.loc[plants["r_piece"], "cluster"].values,
                                "type": r.loc[plants["r_piece"], "type"].values, "kind": "reserve",
                                "MWh": plants["r_mw"].astype(float), "EUR": plants["r_mw"] * r_cost}))
    frames.append(pd.DataFrame({"hour": plants["c_hour"], "kind": "curtail",
                                "cluster": [cluster_of[str(plants["bus"][b])] for b in plants["c_bus"]],
                                "type": plants["tech"][plants["c_tech"]], "MWh": plants["c_mw"].astype(float),
                                "EUR": plants["c_mw"].astype(float) * CURTAIL_COST}))
    return pd.concat(frames, ignore_index=True)


def cet_calendar() -> pd.DataFrame:
    """Per model hour (UTC index 0..8759): CET time, quarter, month, date, hour of day; the last hour (1 Jan 2026
    00:00 CET) is kept in Q4 / December of 2025."""
    utc = pd.date_range("2025-01-01 00:00", periods=8760, freq="h")
    cet = utc + pd.Timedelta(hours=1)
    in25 = cet.year == 2025
    return pd.DataFrame({"time_cet": cet, "quarter": np.where(in25, cet.quarter, 4), "month": np.where(in25, cet.month, 12),
                         "date": np.where(in25, cet.normalize(), pd.Timestamp("2025-12-31")), "hour_cet": cet.hour})


def calc_prices(cal: pd.DataFrame) -> pd.DataFrame:
    """The TSOs' calculatory prices valid at each hour (positive €/MWh up, negative €/MWh down)."""
    c = pd.read_csv(CALC, parse_dates=["valid_from", "valid_to"])
    out = pd.DataFrame(index=cal.index, columns=["pos", "neg"], dtype=float)
    for _, r in c.iterrows():
        k = (cal["time_cet"] >= r["valid_from"]) & (cal["time_cet"] < r["valid_to"] + pd.Timedelta(days=1))
        out.loc[k, "pos"], out.loc[k, "neg"] = r["redispatch_cost_positive"], r["redispatch_cost_negative"]
    assert out.notna().all().all(), "calculatory prices do not cover 2025"
    return out


def hourly_table(mv: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    p = mv.pivot_table(index="hour", columns="kind", values=["MWh", "EUR"], aggfunc="sum").reindex(range(8760)).fillna(0)
    h = pd.DataFrame(index=range(8760))
    for kind in ("up", "down", "reserve", "curtail"):
        h[f"{kind}_MWh"] = p[("MWh", kind)] if ("MWh", kind) in p else 0.0
        h[f"{kind}_EUR"] = p[("EUR", kind)] if ("EUR", kind) in p else 0.0
    h["conv_net_EUR"] = h["up_EUR"] - h["down_EUR"]
    h["net_EUR"] = h["conv_net_EUR"] + h["reserve_EUR"] + h["curtail_EUR"]
    cp = calc_prices(cal)
    h["conv_calc_EUR"] = h["up_MWh"] * cp["pos"] + h["down_MWh"] * cp["neg"]
    # drivers: the model's inputs and its market line loading
    series = read_inputs("clusters")[0]
    tot = lambda k: series[k].sum(axis=1).values if k in series else np.zeros(8760)  # noqa: E731
    h["wind_MW"], h["solar_MW"], h["load_MW"] = tot("wind_onshore") + tot("wind_offshore"), tot("solar"), tot("load")
    lf = np.load(GRID / f"n1_line_loading_2025{SFX}.npz")
    h["lines_over_100"] = (np.maximum(np.abs(lf["market_n0"]), lf["market_n1"]) > 100).sum(axis=1)
    h["price_real"] = pd.read_csv(GRID / "market_run_hourly_2025_clusters.csv")["price_actual"].values
    return pd.concat([cal, h], axis=1)


def official() -> pd.DataFrame:
    """BNetzA per period (Q1–Q4, FY) and metric: the value used (revised, else original), Q4 categories derived."""
    o = pd.read_csv(OFFICIAL)
    o["value"] = o["revised"].fillna(o["original"])
    t = o.pivot(index="metric", columns="period", values="value")
    orig = o.pivot(index="metric", columns="period", values="original")
    t["Q4_derived"], t["Q4_derived_from_original"] = np.nan, np.nan
    for c in CATS:
        if pd.isna(t.at[c, "Q4"]):
            t.at[c, "Q4"] = t.at[c, "FY"] - t.loc[c, QUARTERS[:3]].sum()
            t.at[c, "Q4_derived"] = 1
            t.at[c, "Q4_derived_from_original"] = orig.at[c, "FY"] - orig.loc[c, QUARTERS[:3]].sum()
    return t


def quarterly_table(h: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    g = h.groupby("quarter")
    q = pd.DataFrame({
        "model_up_GWh": g["up_MWh"].sum() / 1e3 + g["reserve_MWh"].sum() / 1e3,
        "model_down_GWh": g["down_MWh"].sum() / 1e3,
        "model_curtail_GWh": g["curtail_MWh"].sum() / 1e3,
        "model_up_mEUR": g["up_EUR"].sum() / 1e6, "model_down_saving_mEUR": g["down_EUR"].sum() / 1e6,
        "model_conv_net_mEUR": g["conv_net_EUR"].sum() / 1e6, "model_conv_calc_mEUR": g["conv_calc_EUR"].sum() / 1e6,
        "model_re_compensation_mEUR": g["curtail_EUR"].sum() / 1e6, "model_reserve_mEUR": g["reserve_EUR"].sum() / 1e6,
        "model_net_mEUR": g["net_EUR"].sum() / 1e6})
    q.index = [f"Q{i}" for i in q.index]
    q.loc["FY"] = q.sum()
    for c in CATS:
        q[f"bnetza_{c}_mEUR"] = off.loc[c, QUARTERS + ["FY"]].values
    q["bnetza_total_mEUR"] = off.loc["cost_total", QUARTERS + ["FY"]].values
    # market plants only: the reserve volumes are defined differently per quarter (Q1/Q2 incl. test starts, FY without)
    q["bnetza_up_GWh"] = off.loc["up_market", QUARTERS + ["FY"]].values
    q["bnetza_down_renewables_GWh"] = off.loc["down_renewables", QUARTERS + ["FY"]].values
    q["bnetza_q4_categories_derived"] = [0, 0, 0, 1, 0]
    q["bnetza_conv_q4_from_original_mEUR"] = [np.nan] * 3 + [off.at["cost_conventional_redispatch", "Q4_derived_from_original"], np.nan]
    q["ratio_conv_model"] = q["model_conv_net_mEUR"] / q["bnetza_cost_conventional_redispatch_mEUR"]
    q["ratio_conv_calc"] = q["model_conv_calc_mEUR"] / q["bnetza_cost_conventional_redispatch_mEUR"]
    q["ratio_re_compensation"] = q["model_re_compensation_mEUR"] / q["bnetza_cost_re_compensation_mEUR"]
    return q


def style(ax, title: str, sub: str = "") -> None:
    ax.set_title(title + (f"\n{sub}" if sub else ""), loc="left", fontsize=11, color=INK, linespacing=1.45)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDLINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRIDLINE, lw=.6)
    ax.set_axisbelow(True)


def bars(ax, groups: list, series: list, fmt=lambda v: f"{v:,.0f}", skip: tuple = ()) -> None:
    """Grouped bars with value labels; series = [(label, values, colour, hatch per group or None)]; skip = (series,
    group) pairs without a value label. Leaves 35 % headroom above the highest bar for the legend."""
    k, w = len(series), .8 / len(series)
    x = np.arange(len(groups))
    for j, (lab, vals, col, hatch) in enumerate(series):
        for i, v in enumerate(vals):
            if pd.isna(v):
                continue
            hh = hatch[i] if hatch else None
            ax.bar(x[i] + (j - (k - 1) / 2) * w, v, w * .92, color="white" if hh else col, edgecolor=col,
                   hatch=hh, lw=1.2 if hh else 0, label=lab if i == 0 else None)
            if (j, i) not in skip:
                ax.text(x[i] + (j - (k - 1) / 2) * w, v, fmt(v), ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, max(np.nanmax(np.asarray(v, float)) for _, v, _, _ in series) * 1.35)


def plot_quarterly(q: pd.DataFrame, off: pd.DataFrame, out: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    qs = q.loc[QUARTERS]
    hatch = [None, None, None, "///"]
    a = axs[0, 0]
    bars(a, QUARTERS, [("Model: fuel + CO₂ cost", qs["model_conv_net_mEUR"], MODEL, None),
                       ("Model volumes × TSO calculatory prices", qs["model_conv_calc_mEUR"], CALC_COL, None),
                       ("BNetzA", qs["bnetza_cost_conventional_redispatch_mEUR"], OFFICIAL_COL, hatch)], skip=((2, 3),))
    alt, q4 = off.at["cost_conventional_redispatch", "Q4_derived_from_original"], qs.at["Q4", "bnetza_cost_conventional_redispatch_mEUR"]
    a.errorbar(3 + .8 / 3, (alt + q4) / 2, yerr=abs(alt - q4) / 2, color=OFFICIAL_COL, capsize=3, lw=1)
    a.text(3 + .8 / 3, max(alt, q4) + 6, f"{min(alt, q4):,.0f}–{max(alt, q4):,.0f}", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    fy = q.loc["FY"]
    style(a, "Conventional redispatch, m€ (up − saved down)",
          f"Year: model {fy['model_conv_net_mEUR']:,.0f} · at calculatory prices {fy['model_conv_calc_mEUR']:,.0f}\n"
          f"BNetzA {fy['bnetza_cost_conventional_redispatch_mEUR']:,.0f}")
    a.legend(frameon=False, fontsize=8, loc="upper center")
    a = axs[0, 1]
    bars(a, QUARTERS, [("Model: curtailment × 46 €/MWh", qs["model_re_compensation_mEUR"], MODEL, None),
                       ("BNetzA (incl. ~35 % distribution grid)", qs["bnetza_cost_re_compensation_mEUR"], OFFICIAL_COL, hatch)])
    style(a, "Wind/solar compensation, m€",
          f"Year: model {fy['model_re_compensation_mEUR']:,.0f} · BNetzA {fy['bnetza_cost_re_compensation_mEUR']:,.0f}\n"
          f"(transmission share ~65 %: ~{.65 * fy['bnetza_cost_re_compensation_mEUR']:,.0f})")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a = axs[1, 0]
    bars(a, QUARTERS, [("Model (market plants + reserve)", qs["model_up_GWh"] / 1e3, MODEL, None),
                       ("BNetzA (market plants)", qs["bnetza_up_GWh"] / 1e3, OFFICIAL_COL, None)],
         fmt=lambda v: f"{v:.1f}")
    style(a, "Plants going up, TWh", f"Year: model {fy['model_up_GWh'] / 1e3:.1f} · BNetzA {fy['bnetza_up_GWh'] / 1e3:.1f}\n"
          f"(BNetzA also: reserve {off.at['up_grid_reserve', 'FY'] / 1e3:.1f}, countertrading {off.at['countertrading', 'FY'] / 1e3:.1f})")
    a.legend(frameon=False, fontsize=8, loc="upper center")
    a = axs[1, 1]
    bars(a, QUARTERS, [("Model", qs["model_curtail_GWh"] / 1e3, MODEL, None),
                       ("BNetzA (incl. distribution grid)", qs["bnetza_down_renewables_GWh"] / 1e3, OFFICIAL_COL, None)],
         fmt=lambda v: f"{v:.1f}")
    style(a, "Wind/solar curtailed, TWh", f"Year: model {fy['model_curtail_GWh'] / 1e3:.1f} · BNetzA "
          f"{fy['bnetza_down_renewables_GWh'] / 1e3:.1f}\n(transmission ~{.65 * fy['bnetza_down_renewables_GWh'] / 1e3:.1f})")
    a.legend(frameon=False, fontsize=8, loc="upper center")
    tot = off.loc["cost_total", QUARTERS]
    fig.text(.01, -.01, "BNetzA: SMARD quarterly articles; revised values for Q1 and Q2. Hatched Q4 = derived as year − Q1–Q3 "
             f"(BNetzA gives Q4 only as a total; whisker = derived from the original Q1–Q3 values). The quarter totals add "
             f"up to {tot.sum():,.0f} m€ against {off.at['cost_total', 'FY']:,.0f} m€ for the year (revisions). Not modelled: "
             f"grid reserve fixed costs ({off.at['cost_grid_reserve_fixed', 'FY']:,.0f} m€) and countertrading "
             f"({off.at['cost_countertrading', 'FY']:,.0f} m€). Quarters in CET.", fontsize=8, color=MUTED, wrap=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_eda(h: pd.DataFrame, region: pd.DataFrame, out: Path) -> dict:
    fig, axs = plt.subplots(3, 2, figsize=(12, 13))
    stats = {}
    # (a) month: up cost, saved down, curtailment, net
    a = axs[0, 0]
    m = h.groupby("month")[["up_EUR", "down_EUR", "curtail_EUR", "reserve_EUR", "net_EUR"]].sum() / 1e6
    x = m.index.values
    a.bar(x, m["up_EUR"] + m["reserve_EUR"], .72, color=UP, edgecolor="white", lw=1, label="plants up (fuel + CO₂)")
    a.bar(x, m["curtail_EUR"], .72, bottom=m["up_EUR"] + m["reserve_EUR"], color=CURT, edgecolor="white", lw=1,
          label="wind/solar compensation")
    a.bar(x, -m["down_EUR"], .72, color=DOWN, edgecolor="white", lw=1, label="saved by plants down")
    a.plot(x, m["net_EUR"], color=INK, lw=2, marker="o", ms=4, label="net cost")
    a.axhline(0, color=QUIET, lw=.8)
    a.set_xticks(x, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    mon = dict(enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1))
    style(a, "Cost per month, m€", f"net {m['net_EUR'].sum():,.0f} m€ in the year; highest {mon[m['net_EUR'].idxmax()]} "
          f"({m['net_EUR'].max():,.0f}), lowest {mon[m['net_EUR'].idxmin()]} ({m['net_EUR'].min():,.0f})")
    a.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    # (b) hour of day (CET)
    a = axs[0, 1]
    hd = h.groupby("hour_cet")["net_EUR"]
    mean, p25, p75 = hd.mean() / 1e3, hd.quantile(.25) / 1e3, hd.quantile(.75) / 1e3
    a.fill_between(mean.index, p25, p75, color=QUIET, alpha=.5, lw=0, label="middle half of the days (25–75 %)")
    a.plot(mean.index, mean, color=INK, lw=2, label="mean net cost")
    a.plot(mean.index, h.groupby("hour_cet")["curtail_EUR"].mean() / 1e3, color=CURT, lw=1.6, label="of which compensation")
    a.set_xticks(range(0, 24, 3), [f"{k:02d}" for k in range(0, 24, 3)])
    style(a, "Cost per hour of the day (CET), k€ per hour", f"peak at {mean.idxmax():02d}:00 ({mean.max():,.0f} k€), "
          f"low at {mean.idxmin():02d}:00 ({mean.min():,.0f} k€)")
    a.legend(frameon=False, fontsize=8)
    stats["hour_peak"], stats["hour_low"] = int(mean.idxmax()), int(mean.idxmin())
    # (c) concentration
    a = axs[1, 0]
    s = np.sort(h["net_EUR"].clip(lower=0).values)[::-1]
    cum = np.cumsum(s) / s.sum()
    share = np.arange(1, len(s) + 1) / len(s)
    a.plot(share * 100, cum * 100, color=INK, lw=2)
    a.plot([0, 100], [0, 100], color=QUIET, lw=.8, ls="--")
    for p in (1, 10, 25):
        v = cum[int(len(s) * p / 100) - 1] * 100
        a.plot(p, v, "o", color=INK, ms=4)
        a.annotate(f"top {p} % of hours: {v:.0f} % of the cost", (p, v), xytext=(8, -12), textcoords="offset points",
                   fontsize=8, color=MUTED)
        stats[f"top{p}"] = round(v, 1)
    zero = (h["net_EUR"].abs() < 1).mean() * 100
    stats["zero_share"] = round(zero, 1)
    style(a, "How concentrated the cost is", f"hours sorted by net cost; {zero:.0f} % of the hours have no redispatch")
    a.set_xlabel("share of hours, %", color=MUTED, fontsize=9)
    a.set_ylabel("share of the year's net cost, %", color=MUTED, fontsize=9)
    # (d) region
    a = axs[1, 1]
    r = region.sort_values("gross_mEUR", ascending=True).tail(12)
    y = np.arange(len(r))
    a.barh(y, r["up_mEUR"] + r["reserve_mEUR"], .7, color=UP, edgecolor="white", lw=1, label="plants up")
    a.barh(y, r["curtail_mEUR"], .7, left=r["up_mEUR"] + r["reserve_mEUR"], color=CURT, edgecolor="white", lw=1,
           label="compensation")
    a.barh(y, -r["down_saving_mEUR"], .7, color=DOWN, edgecolor="white", lw=1, label="saved by plants down")
    a.plot(r["net_mEUR"], y, "o", color=INK, ms=4, label="net")
    a.axvline(0, color=QUIET, lw=.8)
    a.set_yticks(y, r["region"], fontsize=8.5)
    a.grid(axis="x", color=GRIDLINE, lw=.6)
    style(a, "Regions with the largest cost, m€", "12 of 34 regions, by gross cost (up + compensation)")
    a.grid(axis="y", visible=False)
    a.legend(frameon=False, fontsize=8, loc="lower right")
    # (e) €/MWh by month
    a = axs[2, 0]
    g = h.groupby("month")
    up_p = (g["up_EUR"].sum() + g["reserve_EUR"].sum()) / (g["up_MWh"].sum() + g["reserve_MWh"].sum())
    dn_p = g["down_EUR"].sum() / g["down_MWh"].sum()
    cp = calc_prices(h[["time_cet"]]).groupby(h["month"]).first()
    a.plot(x, up_p, color=UP, lw=2, marker="o", ms=4, label="plants up: cost per MWh")
    a.plot(x, dn_p, color=DOWN, lw=2, marker="o", ms=4, label="plants down: saving per MWh")
    a.plot(x, up_p - dn_p, color=INK, lw=1.6, ls="--", label="spread (up − down)")
    a.step(x, cp["pos"], where="mid", color=CALC_COL, lw=1.4, label="TSO calculatory price up")
    a.step(x, -cp["neg"], where="mid", color=CALC_COL, lw=1.4, ls=":", label="TSO calculatory saving down")
    a.set_xticks(x, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    style(a, "Cost per MWh, €/MWh", "model: fuel + CO₂ of the plants moved; TSOs: calculatory prices (wear, start-ups, …)")
    a.set_ylim(0, 240)
    a.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    # (f) cost vs wind
    a = axs[2, 1]
    wind = h["wind_MW"] / 1e3
    b = pd.cut(wind, np.arange(0, wind.max() + 5, 5))
    bm = h.groupby(b, observed=True)["net_EUR"].agg(["mean", "size"])
    centers = [iv.mid for iv in bm.index]
    a.scatter(wind, h["net_EUR"] / 1e3, s=2, color=QUIET, alpha=.35, lw=0, label="hours")
    a.plot(centers, bm["mean"] / 1e3, color=INK, lw=2, marker="o", ms=4, label="mean per 5 GW of wind")
    corr = np.corrcoef(wind, h["net_EUR"])[0, 1]
    corr_l = np.corrcoef(h["lines_over_100"], h["net_EUR"])[0, 1]
    stats["corr_wind"], stats["corr_lines"] = round(corr, 2), round(corr_l, 2)
    a.set_xlabel("wind feed-in (onshore + offshore, incl. real curtailment added back), GW", color=MUTED, fontsize=9)
    style(a, "Net cost per hour vs. wind, k€", f"correlation with wind {corr:.2f}; with the number of lines over 100 % "
          f"in the market {corr_l:.2f}")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(.01, -.005, "Main model (n-1 on 380 kV, 120 % after an outage), 2025. Costs as in the model: fuel + CO₂ "
             "of the plants moved, wind/solar compensation 46 €/MWh; grid reserve fixed costs and countertrading not "
             "modelled. Times in CET.", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return stats


def main() -> None:
    pieces = pd.read_csv(GRID / f"n1_plant_pieces_2025{SFX}.csv")
    plants = np.load(GRID / f"n1_redispatch_plants_2025{SFX}.npz")
    mv = moves(plants, pieces)
    cal = cet_calendar()
    h = hourly_table(mv, cal)

    # check: the year equals the run's own summary
    s = pd.read_csv(GRID / f"n1_redispatch_summary_2025{SFX}.csv", header=[0, 1], index_col=0).loc["Germany", "mEUR_per_year"]
    mine = {"up": h["up_EUR"].sum() / 1e6, "down": -h["down_EUR"].sum() / 1e6, "grid_reserve": h["reserve_EUR"].sum() / 1e6,
            "curtail": h["curtail_EUR"].sum() / 1e6}
    for k, v in mine.items():
        assert abs(v - s[k]) <= max(.5, abs(s[k]) * 1e-3), f"{k}: {v:.2f} vs. run summary {s[k]:.2f} m€"
    print("check vs. run summary (m€): " + ", ".join(f"{k} {v:,.1f} = {s[k]:,.1f}" for k, v in mine.items()))

    off = official()
    q = quarterly_table(h, off)
    q.round(2).to_csv(GRID / "redispatch_costs_quarterly_2025.csv", index_label="period")
    h.round(1).to_csv(GRID / "redispatch_costs_hourly_2025.csv", index_label="hour_utc_index")

    by_type = mv.groupby(["kind", "type"])[["MWh", "EUR"]].sum()
    by_type["EUR_per_MWh"] = by_type["EUR"] / by_type["MWh"]
    (by_type.assign(TWh=by_type["MWh"] / 1e6, mEUR=by_type["EUR"] / 1e6)[["TWh", "mEUR", "EUR_per_MWh"]]
     .round(3).to_csv(GRID / "redispatch_costs_by_type_2025.csv"))
    rg = mv.pivot_table(index="cluster", columns="kind", values="EUR", aggfunc="sum").fillna(0) / 1e6
    region = pd.DataFrame({"region": rg.index.map(REGIONS), "up_mEUR": rg.get("up", 0), "down_saving_mEUR": rg.get("down", 0),
                           "reserve_mEUR": rg.get("reserve", 0), "curtail_mEUR": rg.get("curtail", 0)})
    region["gross_mEUR"] = region["up_mEUR"] + region["reserve_mEUR"] + region["curtail_mEUR"]
    region["net_mEUR"] = region["gross_mEUR"] - region["down_saving_mEUR"]
    region.sort_values("net_mEUR", ascending=False).round(2).to_csv(GRID / "redispatch_costs_by_region_2025.csv",
                                                                    index_label="cluster")
    days = h.groupby("date").agg(net_mEUR=("net_EUR", "sum"), up_GWh=("up_MWh", "sum"), curtail_GWh=("curtail_MWh", "sum"),
                                 wind_GW=("wind_MW", "mean"), lines_over_100_max=("lines_over_100", "max"),
                                 price_real=("price_real", "mean"))
    days["net_mEUR"] /= 1e6
    days["up_GWh"] /= 1e3
    days["curtail_GWh"] /= 1e3
    days["wind_GW"] /= 1e3
    top = days.sort_values("net_mEUR", ascending=False).head(15)
    top.round(2).to_csv(GRID / "redispatch_costs_top_days_2025.csv")

    plot_quarterly(q, off, FIG / "grid_redispatch_costs_quarterly_2025.pdf")
    stats = plot_eda(h, region, FIG / "grid_redispatch_costs_eda_2025.pdf")

    pd.set_option("display.width", 200)
    cols = ["model_conv_net_mEUR", "model_conv_calc_mEUR", "bnetza_cost_conventional_redispatch_mEUR",
            "model_re_compensation_mEUR", "bnetza_cost_re_compensation_mEUR", "model_net_mEUR", "bnetza_total_mEUR",
            "model_up_GWh", "bnetza_up_GWh", "model_curtail_GWh", "bnetza_down_renewables_GWh"]
    print(q[cols].round(0).to_string())
    print("\nby type (TWh, m€, €/MWh):")
    print(by_type.assign(TWh=by_type["MWh"] / 1e6, mEUR=by_type["EUR"] / 1e6)[["TWh", "mEUR", "EUR_per_MWh"]].round(2).to_string())
    print("\ntop days:")
    print(top.head(10).round(2).to_string())
    print("\nregions (net, top 6):")
    print(region.sort_values("net_mEUR", ascending=False).head(6)[["region", "up_mEUR", "down_saving_mEUR", "curtail_mEUR",
                                                                  "net_mEUR"]].round(1).to_string())
    print("\nstats:", stats)


if __name__ == "__main__":
    main()
