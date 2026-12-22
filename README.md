# Electricity prices in Germany: price analysis and grid model

Code and data of the Seminararbeit "Electricity prices in Germany" (Lukas and Max, University of Würzburg, 2026).

The code has two parts:

1. **Price analysis** (`scripts/`): household price components, wholesale prices of Germany and its neighbours,
   merit order and plant costs (thesis chapters 2 and 3).
2. **Grid model** (`scripts/grid/`): a PyPSA model of the German day-ahead market 2025 and the redispatch on the real
   220/380 kV transmission grid, for one German bidding zone and for splits into 2 to 5 zones (thesis chapters 5 and 6).

The interactive dashboard of the grid model is online at https://bibold-bibbers.github.io/Seminararbeit_Energy_Price/.

## Folder structure

```
scripts/            price analysis and figure scripts
scripts/grid/       grid model: inputs, market, redispatch, zones, validation, figures, dashboard data
tests/              data and model tests (pytest)
data/raw/           downloaded and hand-made inputs
data/processed/     model inputs built by the scripts and the model results (CSV)
figures/            figures as PDF (output of the plot scripts)
dashboard/          the dashboard page (its data files are written by scripts/grid/dashboard_data.py)
slurm/              job script and the job chain of the final model runs on the compute server
run_all.sh          runs every step from the raw data to the figures and tables (see below)
```

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -m "not slow"      # data and model tests, about 15 s
```

Run every script from the project root, e.g. `.venv/bin/python scripts/plot_merit_order.py`. Scripts read their
inputs from `data/` and use stored downloads where they exist; `--refresh` downloads again.

**Solver.** The grid model uses Gurobi (`gurobipy`, academic licence). Without a licence, set `GRID_SOLVER=highs` to use
the free HiGHS solver; it gives the same model but solves the unit-commitment market much more slowly.

**Data.** `data/README.md` documents every input: which script downloads it, which were downloaded or transcribed by
hand and from where, the hand-made model inputs and how they were built, and what this repository leaves out. The
companion repository https://github.com/Bibold-Bibbers/Seminararbeit_Energy_Price_Data holds the files that git
ignores here: the ENTSO-E downloads, the result caches of the model runs and the hourly redispatch results. Its
release `data-v1` holds the MaStR snapshot and the ERA5 cutouts that the model used.

## Reproducing the thesis

### Level 1: figures and tables from the included data (minutes)

| Thesis | Script |
|---|---|
| Household price components, Germany vs. comparison countries (figure) | `scripts/fetch_prices.py` |
| Household price components table (`tab:household`) | `scripts/household_price_breakdown.py`, then `scripts/household_price_table_tex.py` |
| Merit order 2025 | `scripts/plot_merit_order.py` |
| Gas plant cost vs. day-ahead price | `scripts/fetch_fuel_co2_prices.py`, then `scripts/plot_gas_plant_cost.py` |
| Day-ahead prices of the neighbours | `scripts/plot_wholesale_comparison.py` |
| Map of the modelled grid | `scripts/grid/plot_grid_network.py` |
| Bidding-zone splits | `scripts/grid/city_zones.py` |
| Quarterly redispatch costs vs. BNetzA | `scripts/grid/redispatch_costs.py` |
| Validation table (`tab:validation`) | `scripts/grid/validate_bnetza.py`, `scripts/grid/price_model_vs_actual.py` |
| Results per zone split and consumer view (`tab:zones`, `tab:consumers`) | `scripts/grid/zone_costs.py` |
| Dashboard screenshots | online dashboard (data from `scripts/grid/dashboard_data.py`) |

Two figures are taken from their publishers and have no script: the Eurostat industrial electricity prices and the
BNetzA congestion management costs. The ENTSO-E comparison table (`tab:entsoe`) quotes the Bidding Zone Review.

Several of these scripts and some tests read the result caches of the model runs (`data/processed/grid/*.npz`).
Git ignores these files here. Copy them from the companion repository, whose folder `data/` has the same layout.
`--ignore-existing` adds only the missing files and keeps the files of this repository:

```bash
git clone --depth 1 https://github.com/Bibold-Bibbers/Seminararbeit_Energy_Price_Data ../Seminararbeit_Energy_Price_Data
rsync -a --ignore-existing ../Seminararbeit_Energy_Price_Data/data/ data/
```

With these files, every script of this table runs, and so do `lignite_starts.py` and the figure scripts of the grid
model (`plot_n1_redispatch.py`, `plot_year_overview.py`, `plot_line_usage.py`, `dashboard_data.py`). Without them,
the scripts that read a cache stop until level 2 has rebuilt it. The figures use the fonts Latin Modern Sans and TeX
Gyre Heros; without them matplotlib falls back to its default font.

### Level 2: everything from the raw data (hours)

`run_all.sh` runs the whole chain in order and stops at the first error (log in `logs/`):

```bash
./run_all.sh --list            # the stages and their run times
./run_all.sh                   # all stages, about 15-20 h on 4 cores with Gurobi
./run_all.sh prices analysis   # only some stages
./run_all.sh --fresh           # solve every market again instead of reading the saved results
./run_all.sh --quick           # test of the chain: redispatch on every 4th day only
```

| Stage | What it runs |
|---|---|
| `prices` | price analysis of chapters 2-3 (`scripts/*.py`), incl. `convert_ewi_tool.py` |
| `mastr` | Marktstammdatenregister: download (`fetch_mastr.py`) and unpacking of the combustion units |
| `inputs` | grid-model inputs: TSO areas, borders, plants, 34 clusters, plant connections, JAO lines, real curtailment, ENTSO-E market data |
| `era5` | wind and solar profiles from ERA5 (only with `ERA5_PYTHON` set to the PyPSA-Eur environment) |
| `market` | one-zone day-ahead market (`n1_redispatch.py --market-only`) |
| `redispatch` | n-1 redispatch of the main model and its persistence |
| `variants` | test runs cited in the text: n-1 also on 220 kV (5.5), curtailment ranked at the TSO prices (5.7, `tab:validation`), change cost 0 (5.5), lignite starts (6.5) |
| `zones` | the six zone splits `z2 z3_entsoe z3_tso z4_entsoe z4_tso z5_entsoe`: zone market (`zonal_uc.py`) and redispatch |
| `analysis` | validation, costs, zone costs, prices, all grid figures and the dashboard data |
| `tests` | `pytest` |

By default the scripts use the downloads included in `data/`, so the results match the thesis; `--download` fetches
everything again (the sources revise their data, so new downloads can change the numbers). The final runs were done
on a Slurm cluster (`slurm/run.sbatch`, job chain in `slurm/submit_batch_20261203.sh` and
`slurm/resubmit_zones_20261204.sh`).

## Scripts

**Main model**

| Script | Content |
|---|---|
| `grid/network.py` | day-ahead market network: one German node, plants with unit commitment, wind and solar, neighbours at their real day-ahead price |
| `grid/n1_redispatch.py` | main run: market, then cost-based redispatch on the full grid (781 substations, n-1 on 380 kV at 120 %) |
| `grid/redispatch.py` | redispatch cost constants and the up/down limits per plant block |
| `grid/zonal_uc.py` | market with German bidding zones and flow-based exchange between them |

**Building blocks** (imported, not run): `full_grid_flows.py` (grid and DC power flow, placement of injections),
`n1_screening.py` (outages), `zonal_fb.py` (flow-based domain), `lp_solver.py` (Gurobi or HiGHS),
`check_bottlenecks.py` (comparison helpers), `market_run.py` (market helpers and the market backtest).

**Inputs:** `fetch_smard_regions.py`, `fetch_mastr.py`, `fetch_mastr_plants.py`, `fetch_neighbour_prices.py`,
`fetch_entsoe_forecast.py`, `fetch_entsoe_physical_flows.py`, `fetch_entsoe_generation.py`, `fetch_redispatch_ntp.py`,
`tso_areas.py`, `border_capacities.py`, `border_flows.py`, `split_tennet.py`, `jao_lines.py`, `cluster_network.py`,
`assign_units.py`, `assign_plants.py`, `assign_clusters.py`, `plant_connections.py`, `export_re_sites.py`,
`re_era5_profiles.py`, `re_curtailment_ntp.py`.

**Bidding zones:** `zones_from_maps.py` (zones from the ENTSO-E maps), `city_zones.py` (zone setups, cluster names),
`zone_pieces.py` (clusters cut by a zone border), `zone_costs.py` (cost and congestion rent per split).

**Validation:** `validate_bnetza.py` (BNetzA 2025 totals), `bottleneck_precision.py` (BNetzA 2023 overloaded
elements), `compare_ntp_redispatch.py` and `explain_redispatch_gap.py` (real TSO measures 2025),
`compare_entsoe_dispatch.py` (real plant output), `price_model_vs_actual.py`, `redispatch_persistence.py`,
`lignite_starts.py`, `check_placement.py`, `check_units_entsoe.py`.

**Results and figures:** `redispatch_costs.py`, `plot_n1_redispatch.py`, `plot_year_overview.py`,
`plot_line_usage.py`, `plot_grid_network.py`, `dashboard_data.py`.

**Price analysis** (`scripts/`): `fetch_prices.py`, `household_price_breakdown.py`, `household_price_table_tex.py`,
`plot_price_table.py`, `convert_ewi_tool.py` (EWI tool → CSV), `fetch_fuel_co2_prices.py`, `plot_gas_plant_cost.py`, `plot_plant_costs.py`,
`plot_merit_order.py`, `plot_wholesale_comparison.py`; `thesis_style.py` sets the common figure style.

## Data sources and licences

| Source | Data | Licence |
|---|---|---|
| Bundesnetzagentur, SMARD.de | load and generation per TSO area, wholesale prices, congestion management | CC BY 4.0 |
| Bundesnetzagentur, Marktstammdatenregister | power plants and renewable units | DL-DE-BY-2.0 |
| ENTSO-E Transparency Platform | neighbour prices, forecasts, physical flows, unit output | ENTSO-E terms of use (reuse with attribution) |
| Netztransparenz.de | redispatch measures 2025 | terms of the German TSOs |
| JAO, Static Grid Model | line ratings of the TSOs | JAO terms of use |
| PyPSA-Eur OSM network v0.7 / OpenStreetMap | 220/380 kV grid, substations | ODbL / CC BY 4.0 |
| BKG | federal states and municipalities | DL-DE-BY-2.0 |
| Eurostat (`nrg_pc_204`, `nrg_pc_204_c`) | household price components | CC BY 4.0 |
| Fraunhofer ISE, Energy-Charts | day-ahead prices, cross-border flows, public generation | CC BY 4.0 |
| EWI Merit-Order Tool 2025 | conventional plant list and costs | EWI terms (see the tool's documentation) |
| IMF / FRED, World Bank Pink Sheet, EEX, ECB | gas, coal and CO₂ prices, exchange rate | terms of the publishers |
| Länderarbeitskreis Energiebilanzen | consumption and renewable generation per state | terms of the publisher |
| Copernicus ERA5 | weather for wind and solar profiles | Copernicus licence |
