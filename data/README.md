# Data: origin and construction of every input

All inputs are in `data/raw/`. Everything in `data/processed/` is written by the scripts from these inputs (or by the
download scripts of the grid model, see section 1); section 7 explains the file names of the model runs. The inputs
fall into six groups:

1. downloaded by a script: rerun the script with `--refresh` to download again
2. downloaded by hand, unchanged (no API)
3. converted from a hand-downloaded file by a script
4. transcribed by hand from publications (no machine-readable source exists)
5. made by hand: model decisions, documented row by row
6. not in git: too large for git (attached to the release `data-v1`), or behind a personal account

Dates are the download dates. Licences: see the main `README.md`.

## 1. Downloaded by a script

| File(s) in `data/raw/` | Source | Script |
|---|---|---|
| `wholesale_{DE-LU,ES,PL,IT-North}.csv` | Energy-Charts API (Fraunhofer ISE), day-ahead prices; original SMARD.de, OMIE, ENTSO-E | `scripts/fetch_prices.py` |
| `nrg_pc_204_c_KWH2500-4999.json` | Eurostat API, `nrg_pc_204_c` | `scripts/fetch_prices.py` |
| `nrg_pc_204_DE_DC_long.json`, `nrg_pc_204_c_DE_DC_long.json`, `wholesale_DE_long.csv` | Eurostat API (`nrg_pc_204`, `nrg_pc_204_c`); Energy-Charts API | `scripts/household_price_breakdown.py` |
| `public_power_DE_2025.json` | Energy-Charts API, public net generation and load 2025 | `scripts/plot_merit_order.py` |
| `gas_ttf_PNGASEUUSDM.csv`, `fx_usd_per_eur_ECB.csv`, `worldbank_pink_sheet_monthly.xlsx`, `eex_eua_auctions/` | FRED (IMF series PNGASEUUSDM), ECB exchange rates, World Bank Pink Sheet, EEX EUA auction reports | `scripts/fetch_fuel_co2_prices.py` |
| `grid/smard/` | SMARD.de chart-data API, hourly load and generation per TSO area | `scripts/grid/fetch_smard_regions.py` |
| `grid/osm_substations_DE.json` | OpenStreetMap Overpass API, German substations | `scripts/grid/tso_areas.py` |
| `grid/states/` | BKG VG250 (states, municipalities), with population | `scripts/grid/tso_areas.py`, `border_capacities.py`, `split_tennet.py` |
| `grid/osm_network_v0.7/` | PyPSA-Eur OSM network v0.7 (Zenodo record 18619025) | `scripts/grid/border_capacities.py` |
| `grid/cbpf/` | Energy-Charts API, cross-border physical flows 2025 | `scripts/grid/border_flows.py` |
| `grid/lak_electricity_consumption_states.csv`, `grid/lak_re_generation_states.csv` | Länderarbeitskreis Energiebilanzen | `scripts/grid/split_tennet.py` |
| `grid/entsoe_prices/`, `grid/entsoe_flows/` | ENTSO-E Transparency Platform API (personal token, section 6): day-ahead prices of the neighbours, physical flows between Germany and DK1 / DK2 | `scripts/grid/fetch_neighbour_prices.py`, `scripts/grid/fetch_entsoe_physical_flows.py` |
| `grid/entsoe_generation/`, `grid/entsoe_units/` | ENTSO-E Transparency Platform API: actual generation per unit 2025 (one file per control area and day), installed capacity per production unit | `scripts/grid/fetch_entsoe_generation.py`, `scripts/grid/check_units_entsoe.py` |
| `grid/mastr/combustion_units.csv` | MaStR combustion units, read from `EinheitenVerbrennung.xml` of the bulk export (release `data-v1`, section 6) | `scripts/grid/fetch_mastr_plants.py` |
| `grid/netztransparenz_redispatch_2025.csv` | Netztransparenz.de API, redispatch measures 2025 (needs API credentials, section 6) | `scripts/grid/fetch_redispatch_ntp.py` |

The ENTSO-E and MaStR downloads of the grid model write to `data/processed/grid/` (`fetch_entsoe_*.py`,
`fetch_neighbour_prices.py`, `fetch_mastr.py`, `fetch_mastr_plants.py`).

## 2. Downloaded by hand, unchanged

| File(s) | Source | Used by |
|---|---|---|
| `Grosshandelspreise_Strom_2021_2026.csv` | SMARD.de, "Marktdaten visualisieren" → Großhandelspreise, resolution year, 2021-2026, CSV export (no API for the annual zone averages) | `plot_wholesale_comparison.py` |
| `ewi_merit_order_tool_2025/English_Excel-Tool_EWI_Merit_Order_Tool_2025.xlsm`, `Dokumentation_EWI_Merit_Order_Tool_v2025.pdf` | EWI Merit-Order Tool 2025, version 2025.0 (Oct 2025), Institute of Energy Economics at the University of Cologne, www.ewi.uni-koeln.de | `convert_ewi_tool.py` |
| `grid/jao_sgm_8th/` | JAO, Core Static Grid Model, 8th release (2025-09), https://www.jao.eu/static-grid-model; `sgm_8th.zip` as downloaded, `For publication/` = its unpacked content | `grid/jao_lines.py` |
| `grid/entsoe_bzr_2025_maps/` | ENTSO-E, "Bidding Zone Review of the 2025 Target Year", Main Report, April 2025, Annex I: the map images of pp. 132-134 (`de2_annex_p132.jpg`, …), saved as images from the PDF | `grid/zones_from_maps.py` |
| `grid/bidding_zones_nordic.geojson` | outlines of DK1-2, NO1-5, SE1-4 from entsoe-py 1.0.0 (`entsoe/geo/geojson`, MIT licence), simplified to 0.01° (only drawn in the dashboard) | `grid/dashboard_data.py` |

## 3. Converted by a script

| File(s) | Construction |
|---|---|
| `ewi_merit_order_tool_2025/merit_order_2025.csv`, `plant_list_2025.csv` | `scripts/convert_ewi_tool.py`: the sheets "Merit Order" and "Power Plant List" of the EWI tool with its default assumptions, unchanged (`--check` confirms the CSVs equal the tool) |

## 4. Transcribed from publications

These numbers are only published in reports or web articles. They were typed in by hand; each file names its source.

| File | Source | Construction |
|---|---|---|
| `Tax_Levies_Household.csv` | BDEW, BDEW-Strompreisanalyse, table "Strompreis-Bestandteile für Haushalte" (average household, 3,500 kWh/year, new-customer tariffs), https://www.bdew.de/service/daten-und-grafiken/bdew-strompreisanalyse/ | Taxes and levies per year 2015-2026 in ct/kWh (annual means; column 1 = year). Copied from an edition before 21 Oct 2026; checked on 22 Dec 2026 against the October 2026 edition (p. 42): all taxes and levies identical to three decimals, only VAT 2026 differs (5.905 here, 5.949 there). The script ignores the VAT and total columns and recomputes VAT as 19 % of the other components |
| `grid/bnetza_congestion_management_2025.csv` | Bundesnetzagentur / SMARD.de, "Netzengpassmanagement im Q4 und Gesamtjahr 2025" (30 Mar 2026, provisional), https://www.smard.de/page/en/topic-article/5892/220534 | Annual volumes and costs 2025 and 2024 per category; column `note` gives the wording of the article |
| `grid/bnetza_congestion_management_2025_quarterly.csv` | the BNetzA quarterly SMARD articles on congestion management 2025; columns `source_original` / `source_revised` hold the SMARD article ids | Per quarter and category the original and, where published, the revised value; Q4 is published only as a total, its split is derived in `redispatch_costs.py` |
| `grid/bnetza_overloaded_elements_2023.csv` | Bundesnetzagentur, Quartalsberichte Netzengpassmanagement Q1-Q4 2023, table "Überlastete Netzelemente der ÜNB" | One row per element: substations along it, TSO, hours per quarter |
| `grid/redispatch_calculatory_prices.csv` | Netztransparenz.de, "Kalkulatorische Preise" of the TSOs, one row per validity period | Positive and negative redispatch price, price for renewables, grid reserve and CHP (€/MWh) |

## 5. Made by hand (model decisions)

Each file documents its rows itself (columns `source`, `note`, `reason`). The model reads them as they are.

| File | What and why |
|---|---|
| `grid/line_corrections.csv` | Corrections of OSM lines from the TSOs' JAO data (circuits, rating, reactance together). Only clear 1:1 matches between an OSM line and a JAO circuit pair of the same voltage between two named substations; the candidates come from `jao_lines.py` (`data/processed/grid/jao_vs_osm_lines.csv`). Columns `source` and `note` give the JAO and OSM values per line |
| `grid/substation_overrides.csv` | OSM substations missing from the OSM download (redrawn, retagged or shut down since the PyPSA-Eur snapshot): classified as working (10), converter (4), disused (2) or under construction (1), each with its OSM link and check date. Only real substations receive load and generation (`full_grid_flows.py`) |
| `grid/offshore_connections.csv` | Offshore wind park (name pattern in MaStR) → grid connection and onshore landing substation with coordinates, with a source per row. Offshore wind enters the grid where its cable lands, not at the park (`assign_clusters.py`) |
| `grid/ntp_plant_map.csv` | Regular expressions that match the plant names of the Netztransparenz redispatch data, of the model's units and of ENTSO-E to 49 sites (about 95 % of the energy). Only used to compare the model's redispatch with the real one (`compare_ntp_redispatch.py`, `compare_entsoe_dispatch.py`); unmatched names are reported |
| `grid/zone_corrections.csv` | One manual correction of the automatic reading of the ENTSO-E zone maps (`zones_from_maps.py` flags substations whose map colour is unclear; these were checked by eye), with the reason |
| `grid/unit_commitment_params.csv` | Unit-commitment parameters per plant type: minimum load, minimum up and down time and start-up cost from PyPSA-Eur `data/unit_commitment.csv` (sources: DIW Discussion Paper 1540, IRENA 2019, Agora Energiewende 2017). The no-load share (0.10 / 0.12 / 0.15) is an own assumption, marked as such in the file |

## 6. Not in git

| Input | Why | How to get it |
|---|---|---|
| Marktstammdatenregister (MaStR), ~9 GB | size | the snapshot the model used: `open-mastr.db.zst` and `EinheitenVerbrennung.xml.zst`, attached to the release `data-v1` of this repository (its notes give the folders and the unpack commands); `scripts/grid/fetch_mastr.py` downloads a new BNetzA bulk export (DL-DE-BY-2.0), which differs from that snapshot |
| ERA5 weather data | size, Copernicus account | the cutouts the model used: `de-2025-solar.nc` and `de-2025-wind.nc`, attached to the release `data-v1`; or `scripts/grid/re_era5_profiles.py --prepare` in the PyPSA-Eur environment (atlite); its result `data/processed/grid/re_era5_clusters_2025.csv` is included |
| ENTSO-E API token | personal | needed only for new downloads (the downloads the model used are included, section 1): free account at transparency.entsoe.eu, token in `data/raw/grid/entsoe_token.txt` |
| Netztransparenz.de API data | personal API credentials | API access via netztransparenz.de; client id and secret in `archive/netztransparenz/client_PW.txt` (see `fetch_redispatch_ntp.py`); the downloaded file is included |

## 7. File name suffixes of the model runs

| Suffix | Run |
|---|---|
| `_n1lim120_n1v380` | main model: one German bidding zone, n-1 on the 380 kV lines, 120 % of the rating after an outage |
| `_n1lim120_n1v380_z2`, `_z3_entsoe`, `_z3_tso`, `_z4_entsoe`, `_z4_tso`, `_z5_entsoe` | zone splits DE2, DE3, 3 TSO, DE4, 4 TSO and DE5 |
| `_nbfixed` | comparison: exchange with the neighbours fixed at the measured flows |
| `_flat70` | comparison: no n-1, every line at most 70 % of its rating |
| `_n1v220-380`, `_ranktso`, `_cc0` | tests: n-1 also on 220 kV; curtailment ranked at the calculatory price of the TSOs; no cost for changing a redispatch from hour to hour |

The folder `data/processed/grid/old_de3_de4_acer3_4/` holds DE3 and DE4 in their earlier delimitation. ENTSO-E's
configurations 12 and 13 replaced them on 15 December 2026. Files named `zonal_uc_test_*` are one-month tests (May)
of the zone markets.
