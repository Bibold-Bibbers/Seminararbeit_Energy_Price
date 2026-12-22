#!/usr/bin/env bash
# Reproduce all results of the thesis: price analysis, grid-model inputs, the one-zone model, the test variants cited
# in the text, the six bidding-zone splits, and all figures and tables. Run from anywhere; see README.md.
#
#   ./run_all.sh                    all stages in order (about 15-20 h on 4 cores with Gurobi; most of it the six zone splits)
#   ./run_all.sh prices analysis    only these stages (the order on the command line does not matter)
#   ./run_all.sh --list             list the stages with their run times
#   ./run_all.sh --dry-run ...      print the commands without running them
#
# Options
#   --download   download the inputs again (passes --refresh to the download scripts). Without it the scripts use the
#                downloads included in data/raw/ and data/processed/, so the results match the thesis; new downloads
#                can differ, because the sources revise their data
#   --fresh      move the saved model results (data/processed/grid/*.npz) aside first, so every market is solved again;
#                without it a market whose inputs and code are unchanged is read from its saved result
#   --quick      redispatch only on every 4th day (test of the whole chain; numbers differ from the thesis)
#
# Environment
#   PYTHON=...       Python of the project (default .venv/bin/python)
#   GRID_SOLVER=highs  use the free HiGHS solver instead of Gurobi (much slower for the unit-commitment markets)
#   WORKERS=4        parallel days in the redispatch
#   ERA5_PYTHON=...  Python of the PyPSA-Eur environment with atlite; only then stage era5 recomputes the wind and
#                    solar profiles from ERA5 (else the included data/processed/grid/re_era5_clusters_2025.csv is used)
#
# Each stage writes its log to logs/run_all_<time>.log; the script stops at the first failing step.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-.venv/bin/python}
WORKERS=${WORKERS:-4}
G=scripts/grid
R=$G/n1_redispatch.py
ZONES="z2 z3_entsoe z3_tso z4_entsoe z4_tso z5_entsoe"
MASTR_DIR=data/raw/grid/mastr
MASTR_DB=$MASTR_DIR/data/sqlite/open-mastr.db

STAGES=(prices mastr inputs era5 market redispatch variants zones analysis tests)
about() {  # one line per stage (bash 3 compatible, as on macOS)
  case $1 in
    prices) echo "price analysis: household prices, merit order, plant costs, neighbours (~1 min)" ;;
    mastr) echo "Marktstammdatenregister: download if missing (~2.5 GB, ~30 min) and unpack the combustion units" ;;
    inputs) echo "grid-model inputs: TSO areas, borders, plants, 34 clusters, full grid, curtailment, market data (~15 min)" ;;
    era5) echo "wind and solar per cluster from ERA5 (only with ERA5_PYTHON; ~1 h plus the ERA5 download)" ;;
    market) echo "one-zone day-ahead market with unit commitment (~50 min)" ;;
    redispatch) echo "n-1 redispatch of the main model, full year (~55 min)" ;;
    variants) echo "test runs cited in the text: n-1 on 220 kV, TSO ranking, change cost 0, persistence, lignite starts (~3 h)" ;;
    zones) echo "six bidding-zone splits: zone market and redispatch each (~2.5 h per split)" ;;
    analysis) echo "validation, costs, zone costs, prices, figures and dashboard data (~5 min)" ;;
    tests) echo "data and model tests (~1 min)" ;;
    *) return 1 ;;
  esac
}

DRY=0; REFRESH=""; FRESH=0; EVERY=1; CHOSEN=()
for a in "$@"; do
  case $a in
    --list) for s in "${STAGES[@]}"; do printf '  %-11s %s\n' "$s" "$(about "$s")"; done; exit 0 ;;
    --dry-run) DRY=1 ;;
    --download) REFRESH="--refresh" ;;
    --fresh) FRESH=1 ;;
    --quick) EVERY=4 ;;
    -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
    -*) echo "unknown option $a" >&2; exit 2 ;;
    *) about "$a" >/dev/null || { echo "unknown stage $a (see --list)" >&2; exit 2; }; CHOSEN+=("$a") ;;
  esac
done
if [[ ${#CHOSEN[@]} -eq 0 ]]; then CHOSEN=("${STAGES[@]}"); fi
wanted() { local s; for s in "${CHOSEN[@]}"; do [[ $s == "$1" ]] && return 0; done; return 1; }

mkdir -p logs
LOG=logs/run_all_$(date +%Y%m%d_%H%M%S).log
run() {  # run one step, log it, stop on failure
  echo "+ $*" | tee -a "$LOG"
  [[ $DRY -eq 1 ]] && return 0
  local t0=$SECONDS
  "$@" >>"$LOG" 2>&1 || { echo "FAILED: $* (see $LOG)" >&2; exit 1; }
  echo "  done in $((SECONDS - t0)) s" | tee -a "$LOG"
}
py() { run "$PY" "$@"; }

[[ -x $PY || $DRY -eq 1 ]] || { echo "no Python at $PY: create the environment first (README.md, Setup)" >&2; exit 1; }
echo "stages: ${CHOSEN[*]}; log: $LOG"

if [[ $FRESH -eq 1 ]]; then
  OLD=data/processed/grid/saved_results_$(date +%Y%m%d_%H%M%S)
  run mkdir -p "$OLD"
  run find data/processed/grid -maxdepth 1 -name '*.npz' -exec mv {} "$OLD"/ \;
fi

for stage in "${STAGES[@]}"; do
  wanted "$stage" || continue
  echo "=== $stage: $(about "$stage")" | tee -a "$LOG"
  case $stage in
  prices)
    py scripts/fetch_prices.py $REFRESH                 # household price components, wholesale prices (figure)
    py scripts/household_price_breakdown.py $REFRESH    # German household price per year
    py scripts/household_price_table_tex.py             # its LaTeX table
    py scripts/plot_price_table.py
    py scripts/convert_ewi_tool.py                      # EWI Merit-Order Tool -> CSV
    py scripts/plot_merit_order.py $REFRESH
    py scripts/plot_wholesale_comparison.py
    py scripts/fetch_fuel_co2_prices.py $REFRESH        # gas, coal, CO2 prices (also input of the grid model)
    py scripts/plot_gas_plant_cost.py
    py scripts/plot_plant_costs.py
    ;;
  mastr)
    if [[ ! -s $MASTR_DB ]]; then  # -s: an empty file (left by a failed sqlite open) counts as missing
      if [[ -f $MASTR_DB.zst ]]; then run zstd -d --long=27 "$MASTR_DB.zst" -o "$MASTR_DB"
      else py $G/fetch_mastr.py --keep-zip; fi
    fi
    # fetch_mastr_plants.py reads EinheitenVerbrennung.xml from the bulk zip (open-mastr drops that file)
    if [[ ! -f $MASTR_DIR/combustion_zip/EinheitenVerbrennung.xml ]]; then
      zip=$(ls "$MASTR_DIR"/data/xml_download/*.zip 2>/dev/null | head -1 || true)
      [[ -n $zip || $DRY -eq 1 ]] || { echo "MaStR bulk zip missing: run $G/fetch_mastr.py --keep-zip" >&2; exit 1; }
      run unzip -o -j "${zip:-<bulk zip>}" EinheitenVerbrennung.xml -d "$MASTR_DIR/combustion_zip"
    fi
    ;;
  inputs)
    py $G/fetch_smard_regions.py $REFRESH       # load and generation per TSO area
    py $G/tso_areas.py $REFRESH                 # substations -> TSO areas (OSM, BKG)
    py $G/border_capacities.py $REFRESH         # PyPSA-Eur OSM grid, capacities between the areas
    py $G/assign_units.py                       # MaStR renewable units -> areas
    py $G/assign_plants.py                      # EWI plants -> areas
    py $G/split_tennet.py $REFRESH              # TenneT -> North / South
    py $G/border_flows.py $REFRESH              # cross-border flows per area
    py $G/cluster_network.py                    # the 34 clusters
    py $G/assign_clusters.py                    # load, renewables, plants -> clusters
    py $G/export_re_sites.py                    # wind and solar sites for ERA5 (stage era5)
    py $G/fetch_mastr_plants.py                 # combustion units from the MaStR XML
    py $G/plant_connections.py                  # real grid connection per plant
    py $G/jao_lines.py                          # OSM lines vs. TSO data (candidates for line_corrections.csv)
    py $G/fetch_redispatch_ntp.py $REFRESH      # real redispatch measures 2025
    py $G/re_curtailment_ntp.py                 # real renewable curtailment, added back to the market offer
    py $G/check_placement.py                    # check of the placement on real substations
    py $G/fetch_entsoe_forecast.py $REFRESH     # extra wind/solar offer (ENTSO-E)
    py $G/fetch_neighbour_prices.py $REFRESH    # neighbours' day-ahead prices
    py $G/fetch_entsoe_physical_flows.py $REFRESH  # DK1 / DK2 flows
    py $G/fetch_entsoe_generation.py $REFRESH   # real unit output (validation, lignite starts)
    ;;
  era5)
    if [[ -n ${ERA5_PYTHON:-} ]]; then
      run "$ERA5_PYTHON" $G/re_era5_profiles.py --prepare
      run "$ERA5_PYTHON" $G/re_era5_profiles.py
    else
      echo "  skipped: ERA5_PYTHON not set, using the included re_era5_clusters_2025.csv" | tee -a "$LOG"
    fi
    ;;
  market)
    py $R --market-only
    ;;
  redispatch)
    py $R --every $EVERY --workers "$WORKERS"
    py $G/redispatch_persistence.py --sfx _n1lim120_n1v380
    ;;
  variants)
    py $R --every $EVERY --workers "$WORKERS" --n1-voltages 220,380   # n-1 also on 220 kV (section 5.5)
    py $R --every $EVERY --workers "$WORKERS" --curtail-rank tso      # curtailment ranked at the TSO prices (5.7, tab. validation)
    py $R --every $EVERY --workers "$WORKERS" --change-cost 0         # without the change cost (5.5)
    py $G/redispatch_persistence.py --sfx _n1lim120_n1v380_cc0
    py $G/lignite_starts.py                                           # lignite starts, model vs. ENTSO-E (6.5)
    ;;
  zones)
    py $G/zones_from_maps.py      # zone per substation from the ENTSO-E maps
    py $G/city_zones.py           # zone setups and the zone map figure
    py $G/zone_pieces.py          # clusters cut by a zone border
    for z in $ZONES; do
      py $G/zonal_uc.py --config "$z"
      py $R --every $EVERY --workers "$WORKERS" --zones "$z"
    done
    ;;
  analysis)
    py $G/validate_bnetza.py
    py $G/redispatch_costs.py
    py $G/zone_costs.py
    py $G/price_model_vs_actual.py
    py $G/compare_ntp_redispatch.py
    py $G/plot_n1_redispatch.py
    py $G/plot_year_overview.py
    py $G/plot_line_usage.py
    py $G/plot_grid_network.py
    py $G/dashboard_data.py
    ;;
  tests)
    py -m pytest -q
    ;;
  esac
done
echo "all stages done: ${CHOSEN[*]} (log: $LOG)"
