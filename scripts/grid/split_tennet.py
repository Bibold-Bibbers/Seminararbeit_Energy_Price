"""Split SMARD's hourly TenneT series into the two model nodes TenneT_North and TenneT_South.

SMARD reports TenneT as one control area, from the North Sea coast to Bavaria; the model has two nodes there.
Every hourly TenneT series is split with a fixed share per series, so North + South = SMARD TenneT in every hour
and both halves keep SMARD's hourly profile. The other three control areas are measured directly and pass through.

Shares
- load: population of each municipality (BKG VG250-EW) x final electricity consumption per head of its state
  (Laenderarbeitskreis Energiebilanzen, table e400, newest year with a value). Population alone would ignore that
  e.g. Bavaria uses more electricity per head than Schleswig-Holstein. The same weights, summed per TSO area, are
  checked against the SMARD load of all four control areas (population-only shown for comparison).
- renewables: installed capacity per node on 1 Jul 2025 (re_capacity_nodes_2025.csv from assign_units.py);
  other_renewable (geothermal, landfill/sewage gas) follows biomass
- conventional: market + grid-reserve capacity of the EWI plants per node (plants_nodes_2025.csv)
- pumped storage: MaStR pumped-storage units in operation on 1 Jul 2025, German share, located by coordinates

Check of the capacity-share assumption: full-load hours per state = LAK gross renewable generation (table e360) /
MaStR capacity, 2023. Solar in BY yields ~10-20 % more per MW than in SH/NI, so the North's solar share is a few
points too high; LAK wind for SH/NI includes offshore and cannot test onshore. Not corrected (prototype).

Sources
- BKG VG250-EW (municipalities with population, boundaries 31 Dec), dl-de/by-2-0
- Laenderarbeitskreis Energiebilanzen, Endenergieverbrauch nach Energietraegern (e400), www.lak-energiebilanzen.de
- data/processed/grid/: smard_regions_hourly_2025.csv, node_areas.gpkg, re_capacity_nodes_2025.csv,
  plants_nodes_2025.csv; MaStR SQLite (fetch_mastr.py)

Output
- data/processed/grid/smard_nodes_hourly_2025.csv   time, node, series, MW for the five nodes (long format)
- data/processed/grid/tennet_split_shares.csv       share of TenneT_North per series and its basis
- data/processed/grid/municipality_load_weights.csv municipality, state, node, population, load weight

Run:  .venv/bin/python scripts/grid/split_tennet.py [--refresh]
"""

import argparse
import io
import shutil
import sqlite3
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_plants import NODES  # noqa: E402
from assign_units import CAPACITY, DB, REF_DATE, TABLES  # noqa: E402
from border_capacities import CRS, download  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid"
OUT = ROOT / "data" / "processed" / "grid"

BKG_EW_ZIP = "vg250-ew_12-31.utm32s.gpkg.ebenen.zip"
BKG_EW_URL = "https://daten.gdz.bkg.bund.de/produkte/vg/vg250-ew_ebenen_1231/aktuell/" + BKG_EW_ZIP
POPULATION_FILE = RAW / "states" / "vg250_gem_population.gpkg"
LAK_URL = "https://www.lak-energiebilanzen.de/wp/wp-admin/admin-post.php"
LAK_FILE = RAW / "lak_electricity_consumption_states.csv"
LAK_GEN_FILE = RAW / "lak_re_generation_states.csv"
LAK_YEARS = range(2018, 2025)
# full-load-hour check: newest year with LAK generation for both Bavaria and Lower Saxony
FLH_YEAR = 2023
FLH_STATES = ["Schleswig-Holstein", "Niedersachsen", "Nordrhein-Westfalen", "Brandenburg", "Hessen", "Bayern",
              "Baden-Württemberg"]
# LAK state numbers are alphabetical; VG250 state keys (SN_L) follow the official order
LAK_STATES = ["Baden-Württemberg", "Bayern", "Berlin", "Brandenburg", "Bremen", "Hamburg", "Hessen",
              "Mecklenburg-Vorpommern", "Niedersachsen", "Nordrhein-Westfalen", "Rheinland-Pfalz", "Saarland",
              "Sachsen", "Sachsen-Anhalt", "Schleswig-Holstein", "Thüringen"]
SN_L = {"01": "Schleswig-Holstein", "02": "Hamburg", "03": "Niedersachsen", "04": "Bremen",
        "05": "Nordrhein-Westfalen", "06": "Hessen", "07": "Rheinland-Pfalz", "08": "Baden-Württemberg",
        "09": "Bayern", "10": "Saarland", "11": "Berlin", "12": "Brandenburg", "13": "Mecklenburg-Vorpommern",
        "14": "Sachsen", "15": "Sachsen-Anhalt", "16": "Thüringen"}

RE_SERIES = {"wind_onshore": "wind_onshore", "wind_offshore": "wind_offshore", "solar": "solar",
             "biomass": "biomass", "hydro": "hydro", "other_renewable": "biomass"}
PLANT_TYPES = {"gas": ["CCGT", "OCGT"], "hard_coal": ["Coal"], "lignite": ["Lignite"],
               "other_conventional": ["Oil", "Other", "Waste"]}


def load_population(refresh):
    """Municipalities (land areas) with population, from BKG VG250-EW."""
    if refresh or not POPULATION_FILE.exists():
        zip_path = RAW / "states" / BKG_EW_ZIP
        download(BKG_EW_URL, zip_path, refresh)
        with zipfile.ZipFile(zip_path) as z:
            member = next(n for n in z.namelist() if n.endswith("DE_VG250.gpkg"))
            z.extract(member, RAW / "states")
        gpkg = RAW / "states" / member
        gem = gpd.read_file(gpkg, layer="vg250_gem")
        gem = gem[gem["GF"] == 4][["AGS", "GEN", "SN_L", "EWZ", "geometry"]]
        gem.rename(columns={"GEN": "municipality", "EWZ": "population"}).to_file(POPULATION_FILE, driver="GPKG")
        shutil.rmtree(gpkg.parent)
        zip_path.unlink()
    gem = gpd.read_file(POPULATION_FILE).to_crs(CRS)
    gem["state"] = gem["SN_L"].map(SN_L)
    return gem


def fetch_lak(table, variables, path, refresh):
    """Download one LAK table (all states, LAK_YEARS) as CSV; returns it as a frame (year as int, empty rows kept)."""
    if refresh or not path.exists():
        form = [("action", "dana_post"), ("abfrage", table), ("submit_csv", "x")]
        form += [(f"var[{i}]", v) for i, v in enumerate(variables)]
        form += [(f"Jahre[{i}]", str(y)) for i, y in enumerate(LAK_YEARS)]
        form += [(f"land[{i}]", str(i + 1)) for i in range(len(LAK_STATES))]
        req = urllib.request.Request(LAK_URL, data=urllib.parse.urlencode(form).encode(),
                                     headers={"User-Agent": "Mozilla/5.0"})
        print(f"download {path.name}")
        with urllib.request.urlopen(req) as r:
            path.write_bytes(r.read())
    text = path.read_bytes().decode("latin-1")
    df = pd.read_csv(io.StringIO(text), sep=";", skiprows=4)
    df = df.rename(columns={"Land": "state", "Jahr": "year"})
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df.dropna(subset=["year"]).astype({"year": int})


def load_lak(refresh):
    """Final electricity consumption per state and year [GWh] (LAK table e400, column Strom)."""
    df = fetch_lak("e400", ["andere_strom"], LAK_FILE, refresh)
    df = df.rename(columns={"Strom": "TJ"}).dropna(subset=["TJ"])
    df["GWh"] = df["TJ"] / 3.6
    return df


def load_lak_generation(refresh):
    """Gross renewable generation per state and year [GWh] (LAK table e360, incl. own use)."""
    df = fetch_lak("e360", ["erneuer_wasser", "erneuer_wind", "erneuer_pv", "erneuer_biomasse"], LAK_GEN_FILE,
                   refresh)
    return df.rename(columns={"Wasserkraft": "hydro", "Windkraft": "wind", "Photovoltaik": "solar",
                              "Biomasse 1)": "biomass"})


def state_full_load_hours(refresh, year=FLH_YEAR):
    """Full-load hours per state = LAK gross generation / MaStR capacity in operation on 1 Jul of that year.

    Tests the split's assumption that a MW in TenneT_North produces as much as a MW in TenneT_South.
    LAK 'Windkraft' includes offshore parks in the state they land in (NI, SH, MV), so onshore wind can only be
    compared between inland states.
    """
    lak = load_lak_generation(refresh)
    lak = lak[lak["year"] == year].set_index("state")
    con = sqlite3.connect(DB)
    ref = pd.Timestamp(f"{year}-07-01")
    caps = []
    for name, table in TABLES.items():
        extra = ", WindAnLandOderAufSee" if name == "wind" else ""
        df = pd.read_sql(f"select {CAPACITY[name]} as kW, Bundesland, Inbetriebnahmedatum, "
                         f"DatumEndgueltigeStilllegung, EinheitBetriebsstatus{extra} from {table}", con)
        start = pd.to_datetime(df["Inbetriebnahmedatum"], errors="coerce")
        end = pd.to_datetime(df["DatumEndgueltigeStilllegung"], errors="coerce")
        df = df[(start <= ref) & (end.isna() | (end > ref)) & (df["EinheitBetriebsstatus"] != "In Planung")]
        caps.append((df.groupby("Bundesland")["kW"].sum() / 1000).rename(name))  # MW
    cap = pd.concat(caps, axis=1)
    techs = ["wind", "solar", "biomass", "hydro"]
    flh = (lak[techs] / cap[techs] * 1000).reindex(FLH_STATES)  # GWh / MW * 1000 = h
    return flh


def corrected_north_share(share, flh, tech):
    """North share of generation if North and South differ in full-load hours like their main states."""
    north = flh.loc[["Schleswig-Holstein", "Niedersachsen"], tech].mean()
    south = flh.loc[["Bayern", "Hessen"], tech].mean()
    return share * north / (share * north + (1 - share) * south)


def load_weights(gem, lak):
    """Load weight per municipality = population x consumption per head of its state (newest LAK year)."""
    latest = lak.sort_values("year").groupby("state").last()
    state_pop = gem.groupby("state")["population"].sum()
    per_head = (latest["GWh"] * 1e6 / state_pop).rename("kWh_per_head")  # GWh -> kWh
    table = latest[["year", "GWh"]].join(state_pop).join(per_head)
    print("state consumption per head (LAK newest year, population BKG VG250-EW)\n"
          + table.round({"GWh": 0, "kWh_per_head": 0}).to_string())
    gem["load_weight"] = gem["population"] * gem["state"].map(per_head)
    return gem


def place_municipalities(gem):
    areas = gpd.read_file(OUT / "node_areas.gpkg").to_crs(CRS)
    pts = gem.set_geometry(gem.representative_point())
    hit = gpd.sjoin_nearest(pts[["AGS", "geometry"]], areas[["node", "geometry"]], how="left")
    gem["node"] = hit[~hit.index.duplicated()]["node"]
    return gem


def check_load_shares(gem, smard):
    """Modelled share of German load per control area vs. SMARD 2025, for population only and population x LAK."""
    tso = gem["node"].replace({"TenneT_North": "TenneT", "TenneT_South": "TenneT"})
    model = pd.DataFrame({"population only": gem.groupby(tso)["population"].sum(),
                          "population x LAK": gem.groupby(tso)["load_weight"].sum()})
    model = model / model.sum() * 100
    load = smard[(smard["series"] == "load") & (smard["region"] != "DE")].groupby("region")["MW"].sum()
    model["SMARD 2025"] = load / load.sum() * 100
    print("\nshare of German load per control area [%]\n" + model.round(1).to_string())


def pumped_storage_by_node():
    con = sqlite3.connect(DB)
    df = pd.read_sql("select coalesce(NettonennleistungDeutschland, Nettonennleistung) as kW, Laengengrad, "
                     "Breitengrad, Inbetriebnahmedatum, DatumEndgueltigeStilllegung, EinheitBetriebsstatus "
                     "from storage_extended where Technologie = 'Pumpspeicher'", con)
    start = pd.to_datetime(df["Inbetriebnahmedatum"], errors="coerce")
    end = pd.to_datetime(df["DatumEndgueltigeStilllegung"], errors="coerce")
    ref = pd.Timestamp(REF_DATE)
    df = df[(start <= ref) & (end.isna() | (end > ref)) & (df["EinheitBetriebsstatus"] != "In Planung")]
    df = df.dropna(subset=["Laengengrad", "Breitengrad"])
    pts = gpd.GeoDataFrame({"MW": df["kW"] / 1000}, crs="EPSG:4326",
                           geometry=gpd.points_from_xy(df["Laengengrad"], df["Breitengrad"])).to_crs(CRS)
    areas = gpd.read_file(OUT / "node_areas.gpkg").to_crs(CRS)
    hit = gpd.sjoin_nearest(pts, areas[["node", "geometry"]], how="left")
    hit = hit[~hit.index.duplicated()]
    return hit.groupby("node")["MW"].sum()


def north_shares(gem):
    """Share of TenneT_North in TenneT for every SMARD series, with the basis it comes from."""
    rows = []

    def add(series, north, south, basis):
        rows.append({"series": series, "north_share": north / (north + south) if north + south > 0 else 0.0,
                     "north": north, "south": south, "basis": basis})

    w = gem.groupby("node")["load_weight"].sum()
    add("load", w["TenneT_North"], w["TenneT_South"], "population x LAK consumption per head")

    re = pd.read_csv(OUT / "re_capacity_nodes_2025.csv").pivot(index="technology", columns="node", values="MW")
    for series, tech in RE_SERIES.items():
        add(series, re.at[tech, "TenneT_North"], re.at[tech, "TenneT_South"], f"MaStR {tech} capacity [MW]")

    plants = pd.read_csv(OUT / "plants_nodes_2025.csv")
    plants = plants[plants["role"].isin(["market", "grid_reserve"])]
    for series, types in PLANT_TYPES.items():
        cap = plants[plants["type"].isin(types)].groupby("node")["p_nom_MW"].sum()
        add(series, cap.get("TenneT_North", 0.0), cap.get("TenneT_South", 0.0),
            "EWI market + grid reserve capacity [MW] (" + "/".join(types) + ")")

    ps = pumped_storage_by_node()
    add("pumped_storage", ps.get("TenneT_North", 0.0), ps.get("TenneT_South", 0.0),
        "MaStR pumped-storage capacity [MW]")
    return pd.DataFrame(rows)


def split(smard, shares):
    tennet = smard[smard["region"] == "TenneT"]
    share = tennet["series"].map(shares.set_index("series")["north_share"])
    north = tennet.assign(region="TenneT_North", MW=tennet["MW"] * share)
    south = tennet.assign(region="TenneT_South", MW=tennet["MW"] * (1 - share))
    other = smard[smard["region"].isin(["50Hertz", "Amprion", "TransnetBW"])]
    nodes = pd.concat([other, north, south]).rename(columns={"region": "node"})
    nodes["node"] = pd.Categorical(nodes["node"], NODES)
    return nodes.sort_values(["series", "node", "time"])[["time", "node", "series", "MW"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="download BKG and LAK data again")
    args = parser.parse_args()

    smard = pd.read_csv(OUT / "smard_regions_hourly_2025.csv")
    gem = place_municipalities(load_weights(load_population(args.refresh), load_lak(args.refresh)))
    print(f"\npopulation {gem['population'].sum() / 1e6:.2f} M in {len(gem)} municipalities")
    check_load_shares(gem, smard)

    shares = north_shares(gem)
    print("\nTenneT_North share of SMARD TenneT\n"
          + shares.assign(north_share=(shares["north_share"] * 100).round(1))[["series", "north_share", "basis"]]
          .to_string(index=False))

    nodes = split(smard, shares)
    # check: North + South = SMARD TenneT, and the five nodes add up to the four control areas
    tennet = smard[smard["region"] == "TenneT"].groupby("series")["MW"].sum()
    halves = nodes[nodes["node"].astype(str).str.startswith("TenneT")].groupby("series")["MW"].sum()
    assert (halves - tennet).abs().max() < 1e-6 * tennet.abs().max()

    twh = nodes.groupby(["series", "node"], observed=True)["MW"].sum().unstack() / 1e6
    print("\nannual energy per node 2025 [TWh]\n" + twh.round(2).to_string())

    flh = state_full_load_hours(args.refresh)
    print(f"\nfull-load hours {FLH_YEAR} per state = LAK gross generation / MaStR capacity "
          "(wind in SH/NI includes offshore)\n" + flh.round(0).to_string())
    solar = shares.set_index("series").at["solar", "north_share"]
    print(f"solar North share {solar:.1%}; with SH/NI vs BY/HE full-load hours it would be "
          f"{corrected_north_share(solar, flh, 'solar'):.1%} (known limitation, not corrected)")

    nodes.to_csv(OUT / "smard_nodes_hourly_2025.csv", index=False)
    shares.round({"north_share": 4, "north": 1, "south": 1}).to_csv(OUT / "tennet_split_shares.csv", index=False)
    weights = gem.drop(columns="geometry")[["AGS", "municipality", "state", "node", "population", "load_weight"]]
    weights.round({"load_weight": 0}).to_csv(OUT / "municipality_load_weights.csv", index=False)


if __name__ == "__main__":
    main()
