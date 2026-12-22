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

**Credentials and large inputs (not included):**

| Input | Needed by | How to get it |
|---|---|---|
| ENTSO-E API token | `scripts/grid/fetch_entsoe_*.py`, `fetch_neighbour_prices.py` | free account at transparency.entsoe.eu; save the token in `data/raw/grid/entsoe_token.txt` |
| Marktstammdatenregister (MaStR), ~9 GB | plant and unit placement, `n1_redispatch.py`, zone runs | `scripts/grid/fetch_mastr.py` (downloads the BNetzA bulk export into SQLite) |
| ERA5 weather data | `scripts/grid/re_era5_profiles.py` | Copernicus CDS account; run the script in the PyPSA-Eur environment (atlite) with `--prepare`. Its output `data/processed/grid/re_era5_clusters_2025.csv` is included |
| EWI Merit-Order Tool 2025 (Excel and documentation) | source of `data/raw/ewi_merit_order_tool_2025/*.csv` | download from the EWI website (University of Cologne); the plant list and merit order derived from it are included |
| ENTSO-E Bidding Zone Review 2025, Annex I maps | `scripts/grid/zones_from_maps.py` | ENTSO-E website; the resulting zone of every substation (`data/processed/grid/zone_configs.csv`) is included |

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

The submitted copy includes the result caches of the final model runs that these scripts and the tests read
(`data/processed/grid/*.npz`: the one-zone and zone markets, the main redispatch run and its n-1 constraints, ~45 MB); in the git
repository they are ignored. Other figure scripts of the grid model (`plot_n1_redispatch.py`, `plot_year_overview.py`,
`plot_line_usage.py`, `dashboard_data.py`) read further caches and need level 2 first. The figures use the fonts
Latin Modern Sans and TeX Gyre Heros; without them matplotlib falls back to its default font.

### Level 2: full model run (hours)

Steps 1-5 build the inputs; their outputs are included, so a rerun of the model can start at step 6.

1. **Inputs per TSO area:** `fetch_smard_regions.py`, `fetch_mastr.py`, `tso_areas.py`, `border_capacities.py`,
   `assign_units.py`, `assign_plants.py`, `split_tennet.py`, `border_flows.py`; fuel and CO₂ prices from
   `scripts/fetch_fuel_co2_prices.py`
2. **34 grid clusters:** `cluster_network.py`, `assign_clusters.py`
3. **Wind and solar per cluster:** `export_re_sites.py`, then `re_era5_profiles.py` (PyPSA-Eur environment)
4. **Full grid and plant placement:** `fetch_mastr_plants.py`, `plant_connections.py`, `jao_lines.py`,
   `fetch_redispatch_ntp.py`, `re_curtailment_ntp.py`, `check_placement.py`
5. **Market data:** `fetch_entsoe_forecast.py`, `fetch_neighbour_prices.py`, `fetch_entsoe_physical_flows.py`
6. **Main model (one bidding zone):**
   ```bash
   python scripts/grid/n1_redispatch.py --market-only            # day-ahead market, ~50 min
   python scripts/grid/n1_redispatch.py --every 1 --workers 4    # n-1 redispatch, ~55 min
   ```
   `--every 4` runs every fourth day as a quick test. `scripts/grid/market_run.py --months 5` tests the market alone
   (~2 min).
7. **Bidding-zone splits:** `zones_from_maps.py`, `city_zones.py`, `zone_pieces.py`, then for each split
   `c` in `z2 z3_entsoe z3_tso z4_entsoe z4_tso z5_entsoe`:
   ```bash
   python scripts/grid/zonal_uc.py --config c                       # zone market, 1.5-2 h
   python scripts/grid/n1_redispatch.py --every 1 --workers 4 --zones c
   ```
8. **Analysis and figures:** `validate_bnetza.py`, `plot_n1_redispatch.py`, `redispatch_costs.py`, `zone_costs.py`,
   `price_model_vs_actual.py`, `plot_year_overview.py`, `plot_line_usage.py`, `compare_ntp_redispatch.py`,
   `plot_grid_network.py`, `dashboard_data.py`

All scripts of steps 1-8 are in `scripts/grid/`. The final runs were done on a Slurm cluster (`slurm/run.sbatch`, job
chain in `slurm/submit_batch_20261203.sh` and `slurm/resubmit_zones_20261204.sh`); on a laptop the full set takes about
a day.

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
`plot_price_table.py`, `fetch_fuel_co2_prices.py`, `plot_gas_plant_cost.py`, `plot_plant_costs.py`,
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
