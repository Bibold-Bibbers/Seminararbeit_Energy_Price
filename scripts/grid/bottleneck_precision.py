"""Recall and precision of the model's bottlenecks against the BNetzA 2023 overloaded elements.

Why (Lukas 2026-11-05): the hit rate ("BNetzA hours found") is a recall. A model with too much volume can overload
almost every line and so "find" every element. Precision asks the other way round: of the model's bottlenecks, how
many lie on a real BNetzA element?

- element lines: the model lines on the shortest path between an element's substations (same mapping as
  n1_screening.compare); cross-border elements left out (not modelled)
- per line, overloaded hours in the market (before redispatch) = max(market_n0_h, market_n1_h) of
  n1_redispatch_lines_2025{sfx}.csv (each under the run's own limits; the max is a lower bound of the union)
- recall: share of BNetzA element hours on elements found (≥ 100 h), as in the run's comparison table
- precision (lines): of the lines overloaded ≥ 100 h, the share on an element; precision (hours): share of all
  overloaded line-hours on element lines
- caveat: BNetzA lists only its largest elements (41 in 2023), so precision is a lower bound; 2023 vs. 2025

Output: data/processed/grid/bottleneck_precision_2025.csv (one row per run suffix)
Run:  .venv/bin/python scripts/grid/bottleneck_precision.py [suffix ...]   (~20 s; without a suffix: the main run
      and its two comparisons, DEFAULT_RUNS; a suffix whose run files are missing is skipped)
"""
import sys

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from check_bottlenecks import buses, locate, read_elements  # noqa: E402
from full_grid_flows import grid  # noqa: E402
from network import GRID  # noqa: E402

FOUND_H = 100
DEFAULT_RUNS = ["_n1lim120_n1v380", "_n1lim120_n1v380_nbfixed", "_flat70"]


def element_lines() -> set:
    b = buses()
    branches, _, merged = grid(b)
    subs = locate(b)
    subs["bus"] = subs["bus_id"].map(lambda x: merged.get(x, x))
    g = nx.Graph()
    for i, r in branches.iterrows():
        g.add_edge(r["bus0"], r["bus1"], idx=i, weight=max(r["length"], 1.0))
    out = set()
    for _, e in read_elements().iterrows():
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        if pd.notna(e["abroad"]) or len(chain) == 1:
            continue
        for a, c in zip(chain, chain[1:]):
            path = nx.shortest_path(g, subs.at[a, "bus"], subs.at[c, "bus"], weight="weight")
            out |= {branches["line_id"].iat[g.edges[u, v]["idx"]] for u, v in zip(path, path[1:])}
    return out


def main() -> None:
    on_element = element_lines()
    rows = []
    for sfx in sys.argv[1:] or DEFAULT_RUNS:
        need = [GRID / f"n1_redispatch_{k}{sfx}.csv" for k in ("lines_2025", "vs_bnetza_2023", "summary_2025")]
        if missing := [f.name for f in need if not f.exists()]:
            print(f"skipped {sfx}: missing {', '.join(missing)}")
            continue
        lines = pd.read_csv(GRID / f"n1_redispatch_lines_2025{sfx}.csv")
        h = lines[["market_n0_h", "market_n1_h"]].max(axis=1)
        el = lines["line_id"].isin(on_element)
        cmp = pd.read_csv(GRID / f"n1_redispatch_vs_bnetza_2023{sfx}.csv")
        dom = cmp[~cmp["verdict"].str.startswith("cross")]
        found = dom["verdict"].str.startswith("found")
        summ = pd.read_csv(GRID / f"n1_redispatch_summary_2025{sfx}.csv", header=[0, 1], index_col=0).loc["Germany"]
        big = h >= FOUND_H
        rows.append({"run": sfx, "up_TWh": summ[("TWh_per_year", "up")],
                     "lines_overloaded_100h": int(big.sum()), "of_them_on_element": int((big & el).sum()),
                     "recall_hours": dom.loc[found, "bnetza_h_2023"].sum() / dom["bnetza_h_2023"].sum(),
                     "recall_elements": f"{found.sum()}/{len(dom)}",
                     "precision_lines": (big & el).sum() / big.sum() if big.any() else np.nan,
                     "precision_hours": h[el].sum() / h.sum() if h.sum() else np.nan})
    if not rows:
        sys.exit("no run with complete files; nothing written")
    res = pd.DataFrame(rows)
    path = GRID / "bottleneck_precision_2025.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old[~old.get("run", pd.Series(dtype=str)).isin(res["run"])], res]).round(3).to_csv(path, index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
