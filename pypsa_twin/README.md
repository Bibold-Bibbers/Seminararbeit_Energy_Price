# Digital twin (separate model, PyPSA-Eur based)

Second model next to the thesis grid model (`scripts/grid/`), which stays unchanged. Goal: German 220/380 kV grid
for 2025 with storage, unit commitment and linked hours; zone configurations Z1, DE2–DE5 and nodal, each as market
→ redispatch; dashboard with every line; comparison with the thesis model in `COMPARISON.md`.

## Decisions (Lukas, 2026-11-03)

- Base PyPSA-Eur v2026.09.0 (reasons: `PRIOR_WORK.md`); solver Gurobi
- Neighbours: one node each, priced at its real day-ahead price (option B), limited by border capacity
  - since 2026-11-05 (Lukas): default `--neighbours measured` in `twin_redispatch.py`: each neighbour node injects the
    measured flow (physical split over its lines, cross-border lines unlimited), NL split into north (Diele) and south
    (`neighbour_split.csv`; one NL node was a bypass past Emsland), LU its own node; countertrading at the neighbour nodes. Other modes:
    `curve` (old default), `fixed` (thesis rule, capacity split), `price`. `twin_zones.py` still uses the curves
- Onshore wind: own ERA5 profile per bus, scaled to the SMARD total per TSO area and hour; PV stays per TSO area
- Dashboard shows every line, not only bottlenecks

Open: where PyPSA-Eur and its data live, network resolution, rolling-horizon length, UC in the redispatch stage
(all marked `OPEN` in `config.yaml`; `run.py` stops until they are set).

## Steps

1. Setup (this folder, environment, test network) · 2. Network and plants · 3. Wind per bus (ERA5) ·
4. Neighbours (option B) · 5. Storage + UC, rolling horizon · 6. Zones: market → redispatch ·
7. Validation + `COMPARISON.md` · 8. Dashboard

## Environment

PyPSA-Eur uses pixi; the exact versions are in its `pixi.lock` (Gurobi included). `environment.yaml` here is a
copy of PyPSA-Eur's conda file for reference. Location (Lukas 2026-11-03: everything on the Mac): `~/Documents/Code/Uni/pypsa-eur`, outside the repo.
Setup:

```
git clone --branch v2026.09.0 https://github.com/PyPSA/pypsa-eur.git <dir>
cd <dir> && pixi install
```

This environment has its own PyPSA/linopy versions, different from the thesis `.venv`. Code reused from
`scripts/grid/` has to run in both, or the twin reads its outputs (CSV) instead of importing it.

## Test build (step 1, 2026-11-03)

```
cd ~/Documents/Code/Uni/pypsa-eur
pixi run snakemake --configfile ../Seminararbeit_Energy_Price/pypsa_twin/pypsa_eur_config/config.twin-test.yaml \
  -j 4 resources/twin-test/networks/clustered.nc
```

91 s, 1.4 GB downloads. Base network: 785 German buses, 1,019 German lines. Clustered: 31 buses (18 DE).

## Step 2: network and German injections (2026-11-03)

```
.venv/bin/python pypsa_twin/export_thesis_inputs.py           # thesis env, ~100 s -> pypsa_twin/data/ (121 MB)
cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/twin_network.py
```

Test week: market without limits 16 s; every line and transformer ≤ 70 % 18 s. Results: `RESULTS.md` progress log.

## Step 3: onshore wind per substation (ERA5, 2026-11-03)

```
.venv/bin/python pypsa_twin/export_wind_turbines.py                     # thesis env, ~1 min
cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/wind_era5.py
```

Needs `~/.cdsapirc` (Copernicus CDS, ERA5 licence accepted). First run downloads the cutout (44 min queue, 174 MB),
then ~1 min. `twin_network.py --wind thesis` uses the old split for comparison.
