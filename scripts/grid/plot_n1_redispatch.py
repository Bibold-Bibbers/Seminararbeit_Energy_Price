"""Grid model, phase B: map of the bottlenecks of the n-1 model (main case) against BNetzA's overloaded elements.

Left: hours in 2025 in which a real line is overloaded in the one-zone market under the main rule of n1_redispatch.py
(n-0 above 100 % of its rating, or n-1 above 100 % after the worst line outage for 380 kV lines; static ratings with
the JAO corrections; each plant on its own substations), i.e. before redispatch, as in BNetzA's lists. Right: the
BNetzA 2023 elements with the model's verdict (n1_redispatch_vs_bnetza_2023_n1v380.csv).

Output: figures/grid_n1_redispatch_vs_bnetza.{png,pdf}

Run:  .venv/bin/python scripts/grid/plot_n1_redispatch.py   (after n1_redispatch.py --every 1 --n1-voltages 380; ~10 s)
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bottlenecks import buses, locate, read_elements  # noqa: E402
from full_grid_flows import grid  # noqa: E402
from n1_screening import plot  # noqa: E402
from network import GRID  # noqa: E402

SFX = "_n1v380"


def main() -> None:
    b = buses()
    branches, _, merged = grid(b)
    lines = pd.read_csv(GRID / f"n1_redispatch_lines_2025{SFX}.csv").set_index("line_id")
    res = branches[["line_id", "kind", "bus0", "bus1", "voltage", "s_nom", "length"]].copy()
    res["n1_overload_h"] = res["line_id"].map(lines[["market_n0_h", "market_n1_h"]].max(axis=1)).fillna(0)
    cmp = pd.read_csv(GRID / f"n1_redispatch_vs_bnetza_2023{SFX}.csv")
    subs = locate(b)
    subs["bus"] = subs["bus_id"].map(lambda x: merged.get(x, x))
    plot(res, branches, cmp, read_elements(), subs, name="grid_n1_redispatch_vs_bnetza",
         title="n-1 model 2025, market before redispatch: hours in which\na line exceeds 100 % of its rating "
               "(380 kV: n-1, 220 kV: n-0)",
         note="Left: one-zone market dispatch 2025, each plant on the substations of its units (MaStR grid "
              "connection), DC power flow on the full grid (JAO line corrections), static ratings; 220 kV loops "
              "unmonitored, curative rule for 220 kV lines. Hours per line = the larger of n-0 and n-1 overload "
              "hours.")
    print("figures/grid_n1_redispatch_vs_bnetza.{png,pdf} written")


if __name__ == "__main__":
    main()
