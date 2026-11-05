"""Digital twin: market hours above the 70 % limit on the 35 BNetzA overloaded elements 2023, per run.

Element = chain of substations (data/raw/grid/bnetza_overloaded_elements_2023.csv, OSM ids from
check_bottlenecks.SUBSTATIONS). Each consecutive pair is joined by the shortest path (by length) over the twin's
branches (pypsa_twin/data/branches_thesis.csv); element hours = max over the branches on its path (the max rule that
reproduces the thesis model's 69 %). Input: market_over_<tag>.csv from twin_redispatch.py (hours per branch).

Run (thesis env):  .venv/bin/python pypsa_twin/twin_bnetza_elements.py <tag> [<tag> ...]
  e.g. 2025-01-06_2025-01-13_resmarkup_thesis 2025-01-06_2025-01-13_resmarkup_thesis_nbfixed
Prints hours per element and run for the week(s) given (no year scaling).
Year sample:  .venv/bin/python pypsa_twin/twin_bnetza_elements.py --year resmarkup_thesis resmarkup_thesis_nbfixed
  sums every market_over_<week>_<suffix>.csv, scales by 52.14 / weeks; found = ≥ 100 h/year; share of BNetzA hours
  on the found elements (as validate_bnetza.py).
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "grid"))
from check_bottlenecks import SUBSTATIONS  # noqa: E402

RES = HERE / "data" / "results"
ELEMENTS = HERE.parent / "data" / "raw" / "grid" / "bnetza_overloaded_elements_2023.csv"


def site_buses(br: pd.DataFrame, xy: pd.DataFrame) -> dict[str, list[str]]:
    """substation name -> twin buses at that site (bus id 'way/<id>-<kV>'; coordinates -> nearest bus)."""
    buses = pd.Index(pd.unique(br[["bus0", "bus1"]].values.ravel()))
    out = {}
    for name, ref in SUBSTATIONS.items():
        if isinstance(ref, tuple) and isinstance(ref[0], float):
            d = (xy["x"] - ref[0]) ** 2 + (xy["y"] - ref[1]) ** 2
            out[name] = [d.idxmin()]
        else:
            sid = ref[0] if isinstance(ref, tuple) else ref
            out[name] = [b for b in buses if b.split("-")[0] == sid]
    return out


def element_paths(br: pd.DataFrame, sites: dict[str, list[str]]) -> dict[str, set[str]]:
    g = nx.MultiGraph()
    for r in br.itertuples():
        g.add_edge(r.bus0, r.bus1, key=r.line_id, w=r.length)
    s = nx.Graph()  # simple graph with the shortest parallel branch, keep all parallel ids
    par: dict[frozenset, list[str]] = {}
    for u, v, k, d in g.edges(keys=True, data=True):
        par.setdefault(frozenset((u, v)), []).append(k)
        if not s.has_edge(u, v) or d["w"] < s[u][v]["w"]:
            s.add_edge(u, v, w=d["w"])
    out = {}
    el = pd.read_csv(ELEMENTS)
    for r in el.itertuples():
        chain = [x.strip() for x in r.substations.split(">")]
        ids: set[str] = set()
        for a, b in zip(chain, chain[1:]):
            best = None
            for u in sites.get(a, []):
                for v in sites.get(b, []):
                    try:
                        p = nx.shortest_path(s, u, v, weight="w")
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        continue
                    ln = sum(s[x][y]["w"] for x, y in zip(p, p[1:]))
                    if best is None or ln < best[0]:
                        best = (ln, p)
            if best:
                for x, y in zip(best[1], best[1][1:]):
                    ids.update(par[frozenset((x, y))])
        out[r.element] = ids
    return out


def main() -> None:
    skip = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--skip=")]  # week starts to leave out
    argv = [a for a in sys.argv[1:] if not a.startswith("--skip=")]
    year = argv[0] == "--year"
    tags = argv[1:] if year else argv
    br = pd.read_csv(HERE / "data" / "branches_thesis.csv")
    import pypsa  # only for bus coordinates
    xy = pypsa.Network(HERE.parents[1] / "pypsa-eur" / "resources" / "twin-test" / "networks" / "base.nc").buses
    paths = element_paths(br, site_buses(br, xy))
    el = pd.read_csv(ELEMENTS).set_index("element")
    t = pd.DataFrame(index=el.index)
    t["bnetza_h_2023"] = el[["q1_h", "q2_h", "q3_h", "q4_h"]].sum(axis=1)
    t = t[el["abroad"].isna()]  # the 35 domestic elements, as validate_bnetza.py
    t["branches"] = [len(paths[e]) for e in t.index]
    for tag in tags:
        if year:  # suffix: every week with exactly this suffix (week tag = <start>_<end>_<suffix>)
            files = [f for f in RES.glob(f"market_over_*_{tag}.csv") if f.stem.split("_", 4)[4] == tag and f.stem.split("_")[2] not in skip]
            h = sum(pd.read_csv(f, index_col=0)["market_over_h"] for f in files) * 52.14 / len(files)
            print(f"{tag}: {len(files)} weeks")
        else:
            h = pd.read_csv(RES / f"market_over_{tag}.csv", index_col=0)["market_over_h"]
        t[tag] = [h.reindex(list(paths[e])).max() if paths[e] else np.nan for e in t.index]
    pd.set_option("display.width", 250)
    print(t.round(0).to_string(max_colwidth=45))
    lim = 100 if year else 1
    for tag in tags:
        f = t[tag] >= lim
        print(f"{tag}: found {int(f.sum())} of {len(t)} (≥ {lim} h), {t.loc[f, 'bnetza_h_2023'].sum() / t['bnetza_h_2023'].sum():.0%} of BNetzA hours")


if __name__ == "__main__":
    main()
