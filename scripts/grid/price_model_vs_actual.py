"""Grid model: how the one-zone model price differs from the real day-ahead price DE-LU, hour by hour, 2025.

Model price (--source, since 2026-11-09): "main" (default) = the main model's market, i.e. the unit-commitment market
with the neighbours at their real price and the price-gap rule (market_uc_nbspread_2025.npz from n1_redispatch.uc_market;
price by fix-and-resolve); "lp" = the old one-zone LP market run (market_run.py --level clusters, the variable cost of
the most expensive plant that has to run; outputs with suffix _lp). Real price = EPEX day-ahead DE-LU (SMARD / Energy-Charts;
15-min products since Oct 2025 averaged to hours). Explanatory series from the model inputs: load, wind and solar
feed-in (SMARD), measured net imports (Energy-Charts).

Figure figures/price_model_vs_actual_2025.pdf, six panels: price duration curves, monthly means, mean by hour of
day (CET = UTC+1, Lukas 2026-11-06), hourly scatter, error by real-price decile, error by residual load (load − wind
− solar). Table data/processed/grid/price_model_vs_actual_2025.csv: the same statistics per group.

Run:  .venv/bin/python scripts/grid/price_model_vs_actual.py [--source lp]   (~5 s)
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bottlenecks import FIG, INK, MUTED  # noqa: E402
from network import GRID  # noqa: E402

MODEL, REAL = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
GRIDLINE = "#e4e3dd"


MAIN_MARKET = GRID / "market_uc_nbspread_2025.npz"  # main model's market since 2026-11-09 (as dashboard_data.MAIN_MARKET)


def inputs(source: str = "main") -> pd.DataFrame:
    a = pd.read_csv(GRID / "market_run_hourly_2025_clusters.csv", parse_dates=["time_utc"]).set_index("time_utc")
    if source == "main":  # real price, load: the same; model price from the main model's market
        price = np.load(MAIN_MARKET, allow_pickle=True)["price"]
        assert len(a) == len(price) == 8760 and a.index[0] == pd.Timestamp("2025-01-01 00:00")
        a["price_model"] = price
    sm = pd.read_csv(GRID / "smard_regions_hourly_2025.csv", parse_dates=["time"])
    de = sm[sm["region"] == "DE"].pivot_table(index="time", columns="series", values="MW")
    de.index = de.index.tz_convert(None)
    imports = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", parse_dates=["time"]).set_index("time")
    d = pd.DataFrame({"model": a["price_model"], "real": a["price_actual"], "load": a["load_MW"]})
    d["wind"] = (de["wind_onshore"] + de["wind_offshore"]).reindex(d.index)
    d["solar"] = de["solar"].reindex(d.index)
    d["net_import"] = imports.sum(axis=1).reindex(d.index).values
    d["residual"] = d["load"] - d["wind"] - d["solar"]
    d["error"] = d["model"] - d["real"]
    assert d.notna().all().all(), d.isna().sum()
    return d


def stats(g: pd.DataFrame) -> pd.Series:
    return pd.Series({"hours": len(g), "model_mean": g["model"].mean(), "real_mean": g["real"].mean(),
                      "mean_error": g["error"].mean(), "mae": g["error"].abs().mean(),
                      "rmse": np.sqrt((g["error"] ** 2).mean()),
                      "corr": g["model"].corr(g["real"]) if len(g) > 2 else np.nan})


def style(ax, title: str, ylabel: str = "€/MWh") -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRIDLINE, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDLINE)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["main", "lp"], default="main",
                        help="main: the main model's UC market with the price-gap rule; lp: old LP market (suffix _lp)")
    args = parser.parse_args()
    sfx = "" if args.source == "main" else "_lp"
    d = inputs(args.source)
    groups = {"year": {"all": d}}
    groups["month"] = dict(list(d.groupby(d.index.month)))
    groups["hour_cet"] = dict(list(d.groupby((d.index + pd.Timedelta(hours=1)).hour)))  # CET = UTC+1 all year
    d["real_decile"] = pd.qcut(d["real"], 10, labels=[f"D{i}" for i in range(1, 11)])
    groups["real_decile"] = dict(list(d.groupby("real_decile", observed=True)))
    d["residual_bin"] = pd.cut(d["residual"] / 1e3, [-30, 0, 10, 20, 30, 40, 50, 80])
    groups["residual_GW"] = dict(list(d.groupby("residual_bin", observed=True)))
    table = pd.concat({k: pd.DataFrame({str(n): stats(g) for n, g in v.items()}).T for k, v in groups.items()})
    table.index.names = ["group", "value"]
    table.round(2).to_csv(GRID / f"price_model_vs_actual_2025{sfx}.csv")

    y = table.loc["year"].iloc[0]
    print(f"2025: model {y['model_mean']:.1f} vs real {y['real_mean']:.1f} €/MWh, MAE {y['mae']:.1f}, RMSE "
          f"{y['rmse']:.1f}, hourly correlation {y['corr']:.2f}")
    print(f"real: {(d['real'] < 0).sum()} negative hours, {(d['real'] > 150).sum()} above 150; model: "
          f"{(d['model'] < 0).sum()} / {(d['model'] > 150).sum()}; std real {d['real'].std():.1f}, model "
          f"{d['model'].std():.1f} €/MWh")
    for col in ("residual", "wind", "solar", "net_import", "load"):
        print(f"  correlation of the error (model − real) with {col}: {d['error'].corr(d[col]):+.2f}")
    print(table.loc["real_decile"][["real_mean", "model_mean", "mean_error"]].round(1).to_string())

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    ax = axes[0, 0]  # duration curves
    x = np.arange(len(d)) / len(d) * 100
    for col, c, lab in (("real", REAL, "Real day-ahead"), ("model", MODEL, "Model")):
        ax.plot(x, np.sort(d[col].values)[::-1], color=c, lw=2, label=lab)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("share of hours [%]", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9)
    style(ax, f"a) Price duration curve (std model {d['model'].std():.0f}, real {d['real'].std():.0f} €/MWh)")
    ax.set_ylim(-100, 350)
    ax.annotate(f"real max {d['real'].max():.0f}", (0.3, 345), fontsize=8, color=MUTED, va="top")

    ax = axes[0, 1]  # monthly means
    m = table.loc["month"]
    mx = np.arange(1, 13)
    ax.plot(mx, m["real_mean"].values, color=REAL, lw=2, marker="o", ms=4, label="Real")
    ax.plot(mx, m["model_mean"].values, color=MODEL, lw=2, marker="o", ms=4, label="Model")
    ax.set_xticks(mx, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.legend(frameon=False, fontsize=9)
    style(ax, "b) Monthly mean")

    ax = axes[0, 2]  # hour of day
    h = table.loc["hour_cet"]
    hx = np.arange(24)
    ax.plot(hx, h["real_mean"].values, color=REAL, lw=2, label="Real")
    ax.plot(hx, h["model_mean"].values, color=MODEL, lw=2, label="Model")
    ax.set_xlabel("hour of day (CET)", fontsize=9, color=MUTED)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.legend(frameon=False, fontsize=9)
    style(ax, "c) Mean by hour of day")

    ax = axes[1, 0]  # scatter
    ax.hexbin(d["real"], d["model"], gridsize=60, extent=(-100, 350, -100, 350), cmap="Blues", mincnt=1, bins="log",
              linewidths=0)
    ax.plot([-100, 350], [-100, 350], color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(-100, 350), ax.set_ylim(-100, 350)
    ax.set_xlabel("real price [€/MWh]", fontsize=9, color=MUTED)
    style(ax, f"d) Hour by hour (correlation {y['corr']:.2f})", "model price [€/MWh]")
    ax.annotate("dashed = equal", (330, 340), fontsize=8, color=MUTED, ha="right", va="top")

    ax = axes[1, 1]  # error by real decile
    r = table.loc["real_decile"]
    bars = ax.bar(np.arange(10), r["mean_error"].values, width=0.7, color=MUTED)  # an error, not a series colour
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(np.arange(10), [f"{v:.0f}" for v in r["real_mean"].values], fontsize=8)
    ax.set_xlabel("real-price decile, its mean [€/MWh]", fontsize=9, color=MUTED)
    style(ax, "e) Mean error (model − real) by real price level")
    for b, v in zip(bars, r["mean_error"].values):
        ax.annotate(f"{v:+.0f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, color=INK, xytext=(0, 2 if v >= 0 else -2),
                    textcoords="offset points")

    ax = axes[1, 2]  # by residual load
    rb = table.loc["residual_GW"]
    rx = np.arange(len(rb))
    ax.plot(rx, rb["real_mean"].values, color=REAL, lw=2, marker="o", ms=4, label="Real")
    ax.plot(rx, rb["model_mean"].values, color=MODEL, lw=2, marker="o", ms=4, label="Model")
    ax.set_xticks(rx, [v.replace("(", "").replace("]", "").replace(", ", "–") for v in rb.index], fontsize=8)
    ax.set_xlabel("residual load = load − wind − solar [GW]", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "f) Price by residual load")

    what = ("Model price (UC market, neighbours at real prices with the price-gap rule)" if args.source == "main"
            else "One-zone LP market price")
    fig.suptitle(f"{what} vs. real day-ahead price DE-LU 2025: mean {y['model_mean']:.1f} vs. "
                 f"{y['real_mean']:.1f} €/MWh, mean absolute error {y['mae']:.1f} €/MWh", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("pdf",):
        fig.savefig(FIG / f"price_model_vs_actual_2025{sfx}.{ext}", dpi=None)


if __name__ == "__main__":
    main()
