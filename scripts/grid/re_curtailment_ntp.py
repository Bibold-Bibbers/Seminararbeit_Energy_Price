"""Grid model: the real renewable curtailment 2025 per cluster and hour, from the Netztransparenz redispatch measures.

Why (vault idea "Grid model - add back real RE curtailment from Netztransparenz", done 2026-10-28, decided by Lukas):
the model's wind/solar input is the SMARD feed-in, i.e. after the TSOs' curtailment. network.read_inputs() adds the
curtailment computed here back, so the market sees the feed-in before redispatch.

Measures: direction "Wirkleistungseinspeisung reduzieren", primary energy "Erneuerbar", reason redispatch (current,
voltage, curative); test runs left out. They cover the TSO-instructed curtailment (5.6 TWh; BNetzA 2025: 9.4 TWh,
~65 % = 6.1 TWh from transmission congestion; the rest is ordered by distribution operators and not in this data).

Location of a measure ("BETROFFENE_ANLAGE", 198 names, a substation or a grid cluster, rarely a park):
1. MANUAL: TSO abbreviations, offshore parks to their landing substation, state-wide entries (documented below)
2. name words (cleaned as in plant_connections.py) found in the OSM name of a model substation, preferring the
   instructing TSO's area
3. name words found in a municipality name (BKG VG250): the model substation nearest to it in that TSO's area
4. otherwise spread over the instructing TSO's clusters by their mean wind + solar feed-in
Technology: "OWP" / offshore park and "UW <landing point>" (see is_landing) -> wind_offshore; "PV" -> solar; otherwise onshore wind and solar in proportion to
their feed-in in that cluster and hour. Energy per hour: the measure's MWh spread evenly over its duration.

Outputs
- data/processed/grid/re_curtailment_ntp_hourly_2025.csv     time_utc, cluster, tech, MW (only nonzero)
- data/processed/grid/re_curtailment_ntp_locations_2025.csv  name, GWh, method, substation, cluster, technology

Run:  .venv/bin/python scripts/grid/re_curtailment_ntp.py   (~30 s, after fetch_redispatch_ntp.py)
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from city_zones import STATES  # noqa: E402
from network import GRID, ROOT, read_inputs  # noqa: E402
from plant_connections import model_substations, words  # noqa: E402

RAW = ROOT / "data" / "raw" / "grid" / "netztransparenz_redispatch_2025.csv"
TSO = {"50Hertz": "50Hertz", "Amprion": "Amprion", "TenneT DE": "TenneT", "TransnetBW": "TransnetBW"}
EXTRA_STOP = {"cluster", "owp", "shn", "ava", "nwak", "edis", "wind", "nord", "sued"}
# name -> substation word (or "state:<Land>"); TSO abbreviations and parks, from the TSOs' naming (assumptions)
MANUAL = {
    "50H OWP Baltic Eagle": "lubmin", "50H OWP Wikinger": "lubmin", "50H OWP Arkona": "lubmin",
    "50H OWP Arcadis Ost 1": "lubmin", "50H OWP Baltic 1+2": "bentwisch", "OWP Nordergründe": "inhausen",
    "50H_EDIS_CR_PAS": "pasewalk", "50H_EDIS_CR_NHG_Nord": "neuenhagen", "50H_EDIS_CR_GUE_Nord": "guestrow",
    "50H_AVA_CR_WOL": "wolmirstedt", "50H_AVA_CR_STW": "stendal", "50H_AVA_CR_FOE": "foerderstedt",
    "50H_MNS_CR_LAU_Nord": "lauchstaedt", "50H PV Witznitz": "pulgar", "EE Niedersachsen": "state:Niedersachsen", "EE Bayern": "state:Bayern",
    "Notfall-RD mit SHN": "state:Schleswig-Holstein",
}
CURT = ["wind_onshore", "wind_offshore", "solar"]
OFFSHORE = ROOT / "data" / "raw" / "grid" / "offshore_connections.csv"  # landing substations of the offshore parks


def landings() -> dict[str, tuple[float, float]]:
    """Cleaned landing name (e.g. 'doerpen') -> lat, lon of the landing point."""
    o = pd.read_csv(OFFSHORE).drop_duplicates("landing")
    return {w: (r["lat"], r["lon"]) for _, r in o.iterrows() for w in words(r["landing"])}


def is_landing(name: str, land: dict) -> str | None:
    """'UW Büttel', 'OWP UW Dörpen-West': the TSO's offshore curtailment at a landing point (2026-10-28: the measures
    without 'OWP' at the TenneT landing points add 1.43 TWh to the 1.93 TWh named offshore = 3.36 TWh, BNetzA offshore
    2025 3.35 TWh, so they are offshore too)."""
    if not (name.startswith("UW ") or name.startswith("OWP UW ")):
        return None
    ws = words(name) - EXTRA_STOP
    hit = [w for w in ws if w in land]
    return hit[0] if hit else None


def measures() -> pd.DataFrame:
    d = pd.read_csv(RAW, sep=";", dtype=str)
    d["MWh"] = d["GESAMTE_ARBEIT_MWH"].str.replace(".", "", regex=False).str.replace(",", ".").astype(float)
    d["start"] = pd.to_datetime(d["BEGINN_DATUM"] + " " + d["BEGINN_UHRZEIT"], format="%d.%m.%Y %H:%M")
    d["end"] = pd.to_datetime(d["ENDE_DATUM"] + " " + d["ENDE_UHRZEIT"], format="%d.%m.%Y %H:%M")
    assert (d["ZEITZONE_VON"] == "UTC").all() and (d["ZEITZONE_BIS"] == "UTC").all()
    keep = (d["PRIMAERENERGIEART"] == "Erneuerbar") & d["RICHTUNG"].str.contains("reduzieren") \
        & d["GRUND_DER_MASSNAHME"].str.contains("Redispatch|RD") & (d["end"] > d["start"])
    return d[keep].copy()


def locate(names: pd.DataFrame, subs: pd.DataFrame) -> pd.DataFrame:
    """Per name (and instructing TSO): method, substation, cluster or a list of clusters (state / TSO area)."""
    gem = gpd.read_file(STATES / "vg250_gem_population.gpkg").to_crs(CRS)
    gem["w"] = gem["municipality"].map(lambda n: words(n))
    gem_pt = gem.representative_point()
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    sub_pt = gpd.GeoSeries(gpd.points_from_xy(subs["X"], subs["Y"]), crs=CRS)
    land = landings()
    rows = []
    for _, r in names.iterrows():
        name, tso = r["BETROFFENE_ANLAGE"], TSO.get(r["ANWEISENDER_UENB"], "")
        own = subs[subs["tso_area"] == tso] if tso else subs
        hit, method = None, "TSO area"
        target = MANUAL.get(name)
        lw = is_landing(name, land)
        if lw:  # the model substation nearest to the landing point (as assign_clusters.py places offshore wind)
            p = gpd.GeoSeries(gpd.points_from_xy([land[lw][1]], [land[lw][0]]), crs=4326).to_crs(CRS).iloc[0]
            hit = subs.iloc[np.argmin(np.hypot(subs["X"] - p.x, subs["Y"] - p.y))]
            rows.append({**r, "method": "offshore landing", "bus": hit["bus_id"], "bus_name": hit["osm_name"],
                         "clusters": [hit["cluster"]], "offshore": True})
            continue
        if target and target.startswith("state:"):
            st = states[states["state"] == target[6:]].union_all()
            rows.append({**r, "method": "manual (state)", "clusters": sorted(set(subs.loc[sub_pt.within(st).values,
                                                                                            "cluster"]))})
            continue
        ws = {target} if target else words(name) - EXTRA_STOP
        for pool in (own, subs):  # substation names, own TSO area first
            m = pool[pool["words"].map(lambda w: bool(w & ws))]
            if len(m):
                hit, method = m.iloc[0], "manual" if target else "substation name"
                break
        if hit is None:  # a place name: the nearest substation of the TSO area
            g = gem[gem["w"].map(lambda w: bool(w & ws))]
            if len(g):
                p = gem_pt.loc[g["population"].idxmax()]
                hit, method = own.iloc[np.argmin(np.hypot(own["X"] - p.x, own["Y"] - p.y))], "place name"
        if hit is not None:
            rows.append({**r, "method": method, "bus": hit["bus_id"], "bus_name": hit["osm_name"],
                         "clusters": [hit["cluster"]]})
        else:
            rows.append({**r, "method": "TSO area", "clusters": sorted(set(own["cluster"]))})
    return pd.DataFrame(rows)


def main() -> None:
    d = measures()
    subs = model_substations()
    names = d.groupby(["BETROFFENE_ANLAGE", "ANWEISENDER_UENB"], as_index=False)["MWh"].sum()
    loc = locate(names, subs)
    loc["offshore"] = loc.get("offshore", pd.Series(False, index=loc.index)).fillna(False).astype(bool) \
        | loc["BETROFFENE_ANLAGE"].str.contains("OWP")
    series = read_inputs("clusters", add_back=False)[0]
    times = series.index
    clusters = sorted(series["load"].columns)
    feed = {t: series[t].reindex(columns=clusters, fill_value=0).clip(lower=0) for t in CURT}
    mean_re = (feed["wind_onshore"] + feed["solar"]).mean()

    out = np.zeros((len(times), len(clusters), len(CURT)))
    ci = {c: i for i, c in enumerate(clusters)}
    t0 = times[0]
    key = loc.set_index(["BETROFFENE_ANLAGE", "ANWEISENDER_UENB"])
    for _, m in d.iterrows():
        info = key.loc[(m["BETROFFENE_ANLAGE"], m["ANWEISENDER_UENB"])]
        cl = [ci[c] for c in info["clusters"]]
        dur = (m["end"] - m["start"]).total_seconds() / 3600
        h0 = int((m["start"].floor("h") - t0).total_seconds() // 3600)
        h1 = int(np.ceil((m["end"] - t0).total_seconds() / 3600))
        name = m["BETROFFENE_ANLAGE"]
        offshore = bool(info["offshore"])
        for h in range(max(h0, 0), min(h1, len(times))):
            a, b = max(m["start"], t0 + pd.Timedelta(hours=h)), min(m["end"], t0 + pd.Timedelta(hours=h + 1))
            mwh = m["MWh"] * (b - a).total_seconds() / 3600 / dur
            if mwh <= 0:
                continue
            w = mean_re.iloc[cl].values if len(cl) > 1 else np.ones(1)
            w = w / w.sum() if w.sum() > 0 else np.full(len(cl), 1 / len(cl))
            for c, wc in zip(cl, w):
                if offshore:
                    out[h, c, 1] += mwh * wc
                elif "PV" in name:
                    out[h, c, 2] += mwh * wc
                else:  # onshore wind and solar in proportion to their feed-in in that hour
                    on, so = feed["wind_onshore"].iat[h, c], feed["solar"].iat[h, c]
                    s = on + so
                    out[h, c, 0] += mwh * wc * (on / s if s > 0 else 1.0)
                    out[h, c, 2] += mwh * wc * (so / s if s > 0 else 0.0)

    # never above the installed capacity: feed-in + added curtailment ≤ capacity per cluster and hour; the surplus moves
    # to the clusters of the same TSO node with free capacity of that technology (offshore: the SMARD total per TSO
    # is split over the landing points by capacity, the real curtailment is concentrated at single landing points)
    cap = pd.read_csv(GRID / "re_capacity_clusters_2025.csv").pivot_table(index="cluster", columns="technology",
                                                                           values="MW", aggfunc="sum")
    node = np.array([c.rsplit("_", 1)[0] if c.split("_")[0] == "TenneT" else c.split("_")[0] for c in clusters])
    moved = dropped = 0.0
    for k, t in enumerate(CURT):
        room = (cap[t].reindex(clusters).fillna(0).values[None, :] - feed[t].values).clip(min=0)
        over = (out[:, :, k] - room).clip(min=0)
        if over.sum() == 0:
            continue
        out[:, :, k] -= over
        free = room - out[:, :, k]
        for nd in np.unique(node):
            sel = node == nd
            surplus = over[:, sel].sum(axis=1)
            f = free[:, sel]
            share = np.divide(f, f.sum(axis=1, keepdims=True), out=np.zeros_like(f), where=f.sum(axis=1, keepdims=True) > 0)
            put = np.minimum(surplus, f.sum(axis=1))
            out[:, sel, k] += share * put[:, None]
            moved += put.sum()
            dropped += (surplus - put).sum()
    print(f"above the installed capacity: {moved / 1e3:.1f} GWh moved to clusters of the same TSO node with free "
          f"capacity, {dropped / 1e3:.1f} GWh dropped")

    hh, cc, kk = np.nonzero(out > 0.05)
    res = pd.DataFrame({"time_utc": times[hh], "cluster": np.array(clusters)[cc], "tech": np.array(CURT)[kk],
                        "MW": out[hh, cc, kk].round(2)})
    res.to_csv(GRID / "re_curtailment_ntp_hourly_2025.csv", index=False)
    loc["GWh"] = (loc["MWh"] / 1e3).round(2)
    loc["clusters"] = loc["clusters"].map(lambda c: c[0] if len(c) == 1 else f"{len(c)} clusters")
    loc.drop(columns="MWh").sort_values("GWh", ascending=False).to_csv(
        GRID / "re_curtailment_ntp_locations_2025.csv", index=False)

    total = d["MWh"].sum() / 1e6
    print(f"{len(d):,} renewable curtailment measures, {total:.2f} TWh; in the hourly table "
          f"{res['MW'].sum() / 1e6:.2f} TWh (2025 only)")
    print(loc.groupby("method")["GWh"].sum().div(1e3).round(2).to_string())
    print(res.groupby("tech")["MW"].sum().div(1e6).round(2).to_string())
    node = res["cluster"].str.rsplit("_", n=1).str[0]
    print(res.groupby(node)["MW"].sum().div(1e6).round(2).to_string())


if __name__ == "__main__":
    main()
