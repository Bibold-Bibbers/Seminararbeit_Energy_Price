"""Grid model, zone runs: the flow-based domain of a German bidding-zone split (used by zonal_uc.py, the zone market).

EU flow-based method, built on the full grid and the main model's one-zone market:
- Zones: zone per substation (zone_configs.csv via zone_pieces.merged_zone; city_zones.py, 2026-11-23).
- Generation shift keys (GSK): one MW of net export of a zone is spread over the zone's conventional market capacity
  plus mean wind/solar feed-in by substation (2026-10-28: with conventional capacity only, the north-west's exports
  were put on its gas plants although they are mostly wind).
- Critical network elements with contingencies (CNECs): the line-outage pairs the one-zone n-1 redispatch had to
  enforce at least once in 2025 (the real bottlenecks; TSOs also select CNECs from operational experience), kept when
  a zone-to-zone exchange moves them by at least CNE_THRESHOLD (5 %, Core). Keeping only lines across a zone border
  was tested 2026-10-28 and rejected: the market then ignores the bottlenecks inside the zones.
- Zonal PTDF of a CNEC (line l, outage o): (PTDF_l + LODF_lo × PTDF_o) × GSK.
- Flow without exchange F0 = one-zone market flow − zonal PTDF × one-zone net positions; remaining available margin
  RAM = limit − F0 in each direction, but at least MIN_RAM = 70 % of the limit (EU Regulation 2019/943 Art. 16(8)).
  Constraint in the zone market: −RAM⁻ ≤ zonal PTDF × net positions ≤ RAM⁺.
Until 2026-12-01 this file also held the old zonal LP market (one zone per cluster, measured cross-border flows) and its
diagnosis options; deleted with the other old comparisons (Lukas; in git at 75f9781b).
"""

import numpy as np
import pandas as pd

from network import GRID

CNE_THRESHOLD = 0.05
MIN_RAM = 0.7


def cnecs(branches: pd.DataFrame, source) -> np.ndarray:
    """(line, outage) pairs enforced in the one-zone n-1 redispatch with the same line rule; outage −1 = n-0."""
    d = np.load(source)
    assert (d["line_id"] == np.asarray(branches["line_id"], dtype=str)).all(), "branch order changed since the run"
    return np.unique(np.column_stack([d["line"], d["outage"]]), axis=0)


class FlowBasedDomain:
    """Zones, zonal PTDF (CNEC × zone) and RAM (hours × CNEC) of one zone configuration, from the full-grid context
    g (n1_redispatch.build_context of the main one-zone run)."""

    def __init__(self, config: str, g: dict):
        from zone_pieces import merged_zone
        self.zones = sorted(pd.read_csv(GRID / "zone_configs.csv")[config].unique())
        zi = {z: i for i, z in enumerate(self.zones)}
        self.nZ = len(self.zones)
        h, mon, outages, m, branches = g["h"], g["mon"], g["outages"], g["m"], g["branches"]
        bus_zone = np.array([zi[z] for z in merged_zone(config, g["merged"], g["bus_list"])])
        cap = np.zeros(len(bus_zone))
        np.add.at(cap, g["pj"], g["ps"] * g["block_p_nom"][g["pb"]])
        cap = cap + g["re_bus"]  # exports also come from wind and solar (mean feed-in per substation)
        gsk = np.zeros((len(bus_zone), self.nZ))
        gsk[np.arange(len(bus_zone)), bus_zone] = cap
        gsk /= gsk.sum(axis=0, keepdims=True)
        pairs = cnecs(branches, g["cnec_source"])
        mi, ki = {l: i for i, l in enumerate(mon)}, {k: i for i, k in enumerate(outages)}
        rows, lodf = [], []
        for l, o in pairs:
            w = float(m[mi[l], ki[o]]) if o >= 0 else 0.0
            rows.append(h[l] + w * h[o] if o >= 0 else h[l])
            lodf.append(w)
        zptdf = np.array(rows) @ gsk  # CNEC × zone
        spread = zptdf.max(axis=1) - zptdf.min(axis=1)
        keep = spread >= CNE_THRESHOLD
        self.pairs, self.zptdf, lodf = pairs[keep], zptdf[keep], np.array(lodf)[keep]
        l, o = self.pairs[:, 0], self.pairs[:, 1]
        f0 = g["f0"]  # one-zone market flows on the full grid, hours × branches
        f_ref = f0[:, l] + np.where(o >= 0, lodf, 0.0) * f0[:, np.maximum(o, 0)]
        np_sq = np.zeros((len(f0), self.nZ))
        np.add.at(np_sq.T, bus_zone, g["p0"].T)  # one-zone net positions per zone
        f_no_ex = f_ref - np_sq @ self.zptdf.T
        # limit of the CNEC: rating in normal operation, n-1 limit × rating after an outage (main model: 120 %)
        n1_lim = g.get("n1_limit", np.ones(g["rating_t"].shape[1]))
        lim = g["rating_t"][:, l] * np.where(o >= 0, n1_lim[l], 1.0)
        self.ram_pos = np.maximum(lim - f_no_ex, MIN_RAM * lim)
        self.ram_neg = np.maximum(lim + f_no_ex, MIN_RAM * lim)
        print(f"flow-based domain {config}: {self.nZ} zones, {keep.sum()} of {len(pairs)} CNECs with a zone-to-zone "
              f"sensitivity ≥ {CNE_THRESHOLD:.0%}")
