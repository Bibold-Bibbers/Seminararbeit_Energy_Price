"""Grid model, dashboard: zonal day-ahead market with flow-based exchange limits for 1-4 German bidding zones.

Used by n1_redispatch.py --zones <config> (decided by Lukas 2026-10-28): the n-1 redispatch then starts from this
zonal dispatch instead of the one-zone market. Step 5 (zones.py) did the same for two zones with one link; with 3-4
zones power can take several paths, so the market here works with the EU flow-based method:

- Zones (city_zones.py, zone_configs.csv): every cluster in one zone (majority of its substations). Inside a zone no
  grid limits (copper plate).
- Market per hour: the 559 market blocks with the bounds and monthly costs of the one-zone market (must-run floor,
  monthly lignite availability), load, renewables and cross-border flows fixed as in the one-zone market; wind and
  solar may be curtailed in the market at curtail_bid: default 0 €/MWh since 2026-10-28 (decided by Lukas: new plants
  get no market premium in negative hours, EEG § 51; the zone means then match the nodal benchmark), sensitivity
  46 (a bid of −46 €/MWh = the redispatch compensation, as in step 5): same hours at the floor, lower level; a zone short of power pays PRICE_CAP
  (SDAC maximum clearing price) instead of being infeasible.
- Generation shift keys (GSK): one MW of net export of a zone is spread over the zone's conventional market capacity
  plus mean wind/solar feed-in by substation (default since 2026-10-28; gsk="conv" = conventional capacity only, as
  in step 5: then the north-west's exports were put on its gas plants although they are mostly wind, and the
  redispatch was 16.1 instead of 11.8 TWh for DE3 on every 4th day).
- Critical network elements with contingencies (CNECs): the line-outage pairs the one-zone n-1 redispatch had to
  enforce at least once in 2025 (CNEC_SOURCE; 404 pairs, the real bottlenecks; TSOs also select CNECs from
  operational experience), kept when a zone-to-zone exchange moves them by at least CNE_THRESHOLD (5 %, Core).
- Zonal PTDF of a CNEC (line l, outage o): (PTDF_l + LODF_lo × PTDF_o) × GSK.
- Flow without exchange F0 = one-zone market flow − zonal PTDF × one-zone net positions; remaining available margin
  RAM = limit − F0 in each direction, but at least MIN_RAM = 70 % of the limit (EU Regulation 2019/943 Art. 16(8)).
  Constraint: −RAM⁻ ≤ zonal PTDF × net positions ≤ RAM⁺.
- Zone price = dual of the zone balance. Blocks with the same type and cost in a zone share their output pro rata to
  free capacity (as market_run.share_equal_cost), since the LP splits ties arbitrarily.
Diagnosis option (2026-10-28): cnec="border" keeps only CNECs on lines that cross a zone border. Rejected: the
market then ignores the bottlenecks inside the zones and the redispatch doubles (DE3: 26.1 vs. 16.1 TWh).
With one zone all net positions are 0, so the dispatch equals the one-zone market (checked in the test).
"""

from lp_solver import LP
import numpy as np
import pandas as pd
import scipy.sparse as sp

from network import FIXED, GRID
from redispatch import CURTAIL_COST, CURTAILABLE

CNEC_SOURCE = GRID / "n1_redispatch_constraints_2025_n1v380.npz"  # one-zone main case, git-ignored
CNE_THRESHOLD = 0.05
MIN_RAM = 0.7
PRICE_CAP = 4000.0  # €/MWh, SDAC harmonised maximum clearing price
HOURS = 24


def cluster_zones(config: str) -> pd.Series:
    """Cluster -> zone (all substations of a cluster are in the same zone, see city_zones.py)."""
    z = pd.read_csv(GRID / "zone_configs.csv")
    out = z.groupby("cluster")[config].first()
    assert (z.groupby("cluster")[config].nunique() == 1).all(), \
        f"{config}: a cluster is split between zones (zones per substation: use zone_pieces.piece_zone)"
    return out


def cnecs(branches: pd.DataFrame, source=CNEC_SOURCE) -> np.ndarray:
    """(line, outage) pairs enforced in the one-zone n-1 redispatch with the same line rule; outage −1 = n-0."""
    d = np.load(source)
    assert (d["line_id"] == np.asarray(branches["line_id"], dtype=str)).all(), "branch order changed since the run"
    return np.unique(np.column_stack([d["line"], d["outage"]]), axis=0)


class ZonalMarket:
    """Inputs per hour from the PyPSA network of the one-zone market (cluster level) and the full-grid context."""

    def __init__(self, n, config: str, g: dict, gsk: str = "all", cnec: str = "all", curtail_bid: float = 0.0,
                 domain_only: bool = False):
        """domain_only (zone runs on the unit-commitment market, zonal_uc.py): only the flow-based domain (zones,
        zonal PTDF, RAM) with each substation in its own zone (g["bus_list"], g["merged"]; zones per substation since
        2026-11-23); n may be None. Otherwise the old LP zone market on the cluster network (one zone per cluster)."""
        self.curtail_bid = curtail_bid
        self.zones = sorted(pd.read_csv(GRID / "zone_configs.csv")[config].unique())
        zi = {z: i for i, z in enumerate(self.zones)}
        self.nZ = len(self.zones)
        if not domain_only:
            self._market_inputs(n, config, g, zi)
        self._domain(config, g, zi, gsk, cnec)

    def _market_inputs(self, n, config: str, g: dict, zi: dict) -> None:
        """Inputs of the old LP zone market (zonal_fb.py), per cluster of the cluster network."""
        gen = n.generators
        self.conv = list(g["dispatch"].columns)
        p_nom = gen.loc[self.conv, "p_nom"]
        self.p_min = (n.get_switchable_as_dense("Generator", "p_min_pu")[self.conv] * p_nom).values
        self.p_max = (n.get_switchable_as_dense("Generator", "p_max_pu")[self.conv] * p_nom).values
        self.cost = n.get_switchable_as_dense("Generator", "marginal_cost")[self.conv].values
        clusters = list(n.buses.index)
        zone_of = cluster_zones(config)
        cz = np.array([zi[zone_of[c]] for c in clusters])
        self.block_zone = np.array([zi[zone_of[b]] for b in gen.loc[self.conv, "bus"]])
        # fixed injection per zone: renewables, pumped storage, net imports at their actual values, minus load
        fixed = gen.index[gen.carrier.isin(FIXED + ["net_import"])]
        f = n.get_switchable_as_dense("Generator", "p_max_pu")[fixed] * gen.loc[fixed, "p_nom"]
        fz = f.T.groupby(gen.loc[fixed, "bus"].map(zone_of)).sum().T
        lz = n.loads_t.p_set.T.groupby(n.loads.bus.map(zone_of)).sum().T
        self.net_fixed = (fz.reindex(columns=self.zones, fill_value=0) - lz.reindex(columns=self.zones, fill_value=0)).values
        # curtailable wind and solar per cluster × technology
        cur = []
        for tech in CURTAILABLE:
            names = [f"{c} {tech}" for c in clusters]
            have = [x for x in names if x in gen.index]
            a = (n.get_switchable_as_dense("Generator", "p_max_pu")[have] * gen.loc[have, "p_nom"]).reindex(
                columns=names, fill_value=0).clip(lower=0)
            cur.append(a.values)
        self.curt_avail = np.stack(cur, axis=2)  # hours × clusters × K
        self.curt_zone = cz
        self.clusters = clusters
        # equal-cost groups (type + static cost + zone) for sharing ties
        key = gen.loc[self.conv, "carrier"] + " " + gen.loc[self.conv, "marginal_cost"].round(6).astype(str) + " " + \
            pd.Series(self.block_zone, index=self.conv).astype(str)
        self.groups = [np.array([self.conv.index(x) for x in v]) for v in key.groupby(key).groups.values() if len(v) > 1]

    def _domain(self, config: str, g: dict, zi: dict, gsk: str, cnec: str) -> None:
        """Flow-based domain: CNECs, zonal PTDF with generation shift keys, RAM per hour."""
        h, mon, outages, m, branches = g["h"], g["mon"], g["outages"], g["m"], g["branches"]
        if "bus_list" in g:  # zone per substation (zone_pieces.merged_zone)
            from zone_pieces import merged_zone
            bus_zone = np.array([zi[z] for z in merged_zone(config, g["merged"], g["bus_list"])])
        else:
            zone_of = cluster_zones(config)
            bus_zone = np.array([zi[zone_of[c]] for c in g["cluster_of"]])
        cap = np.zeros(len(bus_zone))
        np.add.at(cap, g["pj"], g["ps"] * g["block_p_nom"][g["pb"]])
        if gsk == "all":  # diagnosis: exports also come from wind and solar (mean feed-in per substation)
            cap = cap + g["re_bus"]
        gsk = np.zeros((len(bus_zone), self.nZ))
        gsk[np.arange(len(bus_zone)), bus_zone] = cap
        gsk /= gsk.sum(axis=0, keepdims=True)
        pairs = cnecs(branches, g.get("cnec_source", CNEC_SOURCE))
        mi, ki = {l: i for i, l in enumerate(mon)}, {k: i for i, k in enumerate(outages)}
        rows, lodf = [], []
        for l, o in pairs:
            w = float(m[mi[l], ki[o]]) if o >= 0 else 0.0
            rows.append(h[l] + w * h[o] if o >= 0 else h[l])
            lodf.append(w)
        zptdf = np.array(rows) @ gsk  # CNEC × zone
        spread = zptdf.max(axis=1) - zptdf.min(axis=1)
        keep = spread >= CNE_THRESHOLD
        if cnec == "border":  # diagnosis: only lines whose ends lie in different zones
            keep &= bus_zone[g["b0"][pairs[:, 0]]] != bus_zone[g["b1"][pairs[:, 0]]]
        self.pairs, self.zptdf, lodf = pairs[keep], zptdf[keep], np.array(lodf)[keep]
        l, o = self.pairs[:, 0], self.pairs[:, 1]
        f0 = g["f0"]  # one-zone market flows on the full grid, hours × branches
        f_ref = f0[:, l] + np.where(o >= 0, lodf, 0.0) * f0[:, np.maximum(o, 0)]
        np_sq = np.zeros((len(f0), self.nZ))
        np.add.at(np_sq.T, bus_zone, g["p0"].T)  # one-zone net positions per zone
        f_no_ex = f_ref - np_sq @ self.zptdf.T
        # limit of the CNEC: rating in normal operation, n-1 limit × rating after an outage (main model since
        # 2026-11-05: 120 %; strict n-1: 100 %)
        n1_lim = g.get("n1_limit", np.ones(g["rating_t"].shape[1]))
        lim = g["rating_t"][:, l] * np.where(o >= 0, n1_lim[l], 1.0)
        self.ram_pos = np.maximum(lim - f_no_ex, MIN_RAM * lim)
        self.ram_neg = np.maximum(lim + f_no_ex, MIN_RAM * lim)
        print(f"zonal market {config}: {self.nZ} zones, {keep.sum()} of {len(pairs)} CNECs with a zone-to-zone "
              f"sensitivity ≥ {CNE_THRESHOLD:.0%}, {len(getattr(self, 'groups', []))} equal-cost groups")

    def solve_day(self, day: int) -> dict:
        """One LP for the day's hours: columns per hour g (B), curtailment (C × K), net position (Z), scarcity (Z)."""
        hours = np.arange(day * HOURS, min((day + 1) * HOURS, len(self.cost)))
        B, C, K, Z = len(self.conv), len(self.clusters), len(CURTAILABLE), self.nZ
        nc = B + C * K + 2 * Z
        og, oc, on, os = 0, B, B + C * K, B + C * K + Z
        r, cl, v = [], [], []
        # zone balance: Σ g − Σ curt − NP + scarcity = −net_fixed
        r.append(self.block_zone), cl.append(og + np.arange(B)), v.append(np.ones(B))
        ck = np.repeat(self.curt_zone, K)
        r.append(ck), cl.append(oc + np.arange(C * K)), v.append(-np.ones(C * K))
        r.append(np.arange(Z)), cl.append(on + np.arange(Z)), v.append(-np.ones(Z))
        r.append(np.arange(Z)), cl.append(os + np.arange(Z)), v.append(np.ones(Z))
        r.append(np.full(Z, Z)), cl.append(on + np.arange(Z)), v.append(np.ones(Z))  # Σ NP = 0
        nK = len(self.pairs)
        rr, cc = np.nonzero(np.ones((nK, Z)))
        r.append(Z + 1 + rr), cl.append(on + cc), v.append(self.zptdf[rr, cc])
        nr = Z + 1 + nK
        one = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cl))), shape=(nr, nc))
        a = sp.block_diag([one] * len(hours), format="csc")
        lo, hi, cost, rlo, rhi = [], [], [], [], []
        for t in hours:
            lo.append(np.concatenate([self.p_min[t], np.zeros(C * K), np.full(Z, -np.inf), np.zeros(Z)]))
            hi.append(np.concatenate([np.maximum(self.p_max[t], self.p_min[t]), self.curt_avail[t].ravel(),
                                      np.full(Z, np.inf), np.full(Z, np.inf)]))
            cost.append(np.concatenate([self.cost[t], np.full(C * K, self.curtail_bid), np.zeros(Z), np.full(Z, PRICE_CAP)]))
            b = -self.net_fixed[t]
            rlo.append(np.concatenate([b, [0.0], -self.ram_neg[t]]))
            rhi.append(np.concatenate([b, [0.0], self.ram_pos[t]]))
        lp = LP(a, np.concatenate(cost), np.concatenate(lo), np.concatenate(hi), np.concatenate(rlo),
                np.concatenate(rhi))  # Gurobi, or HiGHS without a licence (lp_solver.py)
        x = lp.solve(f"zonal market day {day}").reshape(len(hours), nc)
        dual = lp.row_dual().reshape(len(hours), nr)
        g = x[:, og:oc]
        for idx in self.groups:  # ties: share pro rata to free capacity
            pmin, pmax = self.p_min[hours][:, idx], np.maximum(self.p_max[hours][:, idx], self.p_min[hours][:, idx])
            room = pmax - pmin
            above = (g[:, idx] - pmin).sum(axis=1, keepdims=True)
            tot = room.sum(axis=1, keepdims=True)
            g[:, idx] = pmin + np.divide(room * above, tot, out=np.zeros_like(room), where=tot > 0)
        return dict(hours=hours, g=g, curt=x[:, oc:on].reshape(len(hours), C, K), net_position=x[:, on:os],
                    scarcity=x[:, os:], price=dual[:, :Z], cnec_dual=dual[:, Z + 1:])
