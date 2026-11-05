"""Grid model, phase B: map of the model's bottlenecks against BNetzA's overloaded elements.

Left: hours in 2025 in which a real line is overloaded in the one-zone market under the rule of the n1_redispatch.py run,
i.e. before redispatch, as in BNetzA's lists. Main case since 2026-11-02 (Lukas): flat 70 % (above 70 % of the rating,
no n-1; suffix _flat70). Comparison: the n-1 model (--sfx _n1v380: n-0 above 100 % of its rating, or n-1 above 100 %
after the worst line outage for 380 kV lines). Both with static ratings, the JAO corrections and each plant on its own
substations. Right: the BNetzA 2023 elements with the model's verdict (n1_redispatch_vs_bnetza_2023{sfx}.csv).

Output: figures/grid_flat70_vs_bnetza.pdf (default), figures/grid_n1_redispatch_vs_bnetza.pdf (--sfx _n1v380)

Run:  .venv/bin/python scripts/grid/plot_n1_redispatch.py [--sfx _n1v380]   (after the full-year n1_redispatch.py run; ~10 s)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bottlenecks import buses, locate, read_elements  # noqa: E402
from full_grid_flows import grid  # noqa: E402
from n1_screening import plot  # noqa: E402
from network import GRID  # noqa: E402

SETUPS = {  # suffix -> figure name, title, rule in the note
    "_n1lim120_n1v380": ("grid_n1lim120_vs_bnetza",
                "Main model 2025 (n-1, 120 % after an outage), market before redispatch: hours in which\na line "
                "exceeds 100 % of its rating, or 120 % after the worst outage (380 kV)",
                "temporary overload of 120 % after an outage until curative measures act; 220 kV lines n-0 only. "
                "Hours per line = the larger of n-0 and n-1 overload hours"),
    "_flat70": ("grid_flat70_vs_bnetza",
                "Flat 70 % model 2025, market before redispatch: hours in which\na line exceeds 70 % of its rating",
                "every monitored line limited to 70 % of its rating (no n-1)"),
    "_n1v380": ("grid_n1_redispatch_vs_bnetza",
                "n-1 model 2025, market before redispatch: hours in which\na line exceeds 100 % of its rating "
                "(380 kV: n-1, 220 kV: n-0)",
                "curative rule for 220 kV lines. Hours per line = the larger of n-0 and n-1 overload hours"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfx", default="_n1lim120_n1v380", choices=list(SETUPS), help="run suffix (default: main case)")
    sfx = parser.parse_args().sfx
    name, title, rule = SETUPS[sfx]
    b = buses()
    branches, _, merged = grid(b)
    lines = pd.read_csv(GRID / f"n1_redispatch_lines_2025{sfx}.csv").set_index("line_id")
    res = branches[["line_id", "kind", "bus0", "bus1", "voltage", "s_nom", "length"]].copy()
    res["n1_overload_h"] = res["line_id"].map(lines[["market_n0_h", "market_n1_h"]].max(axis=1)).fillna(0)
    cmp = pd.read_csv(GRID / f"n1_redispatch_vs_bnetza_2023{sfx}.csv")
    subs = locate(b)
    subs["bus"] = subs["bus_id"].map(lambda x: merged.get(x, x))
    plot(res, branches, cmp, read_elements(), subs, name=name, title=title,
         note="Left: one-zone market dispatch 2025, each plant on the substations of its units (MaStR grid "
              "connection), DC power flow on the full grid (JAO line corrections), static ratings; 220 kV loops "
              f"unmonitored, {rule}.")
    print(f"figures/{name}.pdf written")


if __name__ == "__main__":
    main()
