#!/bin/bash
# Resubmit the zone part of the 2026-12-03 batch after the zonal_uc fix (c7ed05cc). The one-zone runs of that batch
# (mkt_1z, mkt_nbfixed, rd_1z, rd_nbfixed, rd_flat70) finished and are kept. Runs on the KiRegio login host.
# Sizes from the measured CPU use of 2026-12-03: markets 1 CPU (100 % busy), redispatch 4 CPUs / 4 workers (73 %).
set -euo pipefail
cd ~/Seminararbeit_Energy_Price
S() { sbatch --parsable "$@"; }
R=scripts/grid/n1_redispatch.py
MKT="-c 1 --mem 12G"
RD="-c 4 --mem 12G"

# smoke: one day of the five-zone market (cache suffix _test), so a broken fix fails in minutes, not after 6 jobs
s=$(S $MKT --time=00:20:00 -J smoke_z5 slurm/run.sbatch python scripts/grid/zonal_uc.py --config z5_entsoe --test-days 1)
echo "smoke=$s"

all=""
lane=(x x x); i=0  # zone redispatch in 3 lanes of 2 (at most 12 CPUs at once)
for z in z2 z3_entsoe z3_tso z4_entsoe z4_tso z5_entsoe; do
  m=$(S $MKT --time=04:00:00 -J mkt_$z -d afterok:$s slurm/run.sbatch python scripts/grid/zonal_uc.py --config $z)
  k=$((i % 3)); dep="afterok:$m"; [ "${lane[$k]}" != x ] && dep="$dep,afterany:${lane[$k]}"
  r=$(S $RD --time=01:30:00 -J rd_$z -d $dep slurm/run.sbatch python $R --every 1 --workers 4 --zones $z)
  lane[$k]=$r; all="$all:$m:$r"; i=$((i + 1))
  echo "$z market=$m redispatch=$r"
done

post="python scripts/grid/validate_bnetza.py && python scripts/grid/zone_costs.py && python scripts/grid/redispatch_costs.py \
&& python scripts/grid/price_model_vs_actual.py && python scripts/grid/plot_n1_redispatch.py \
&& python scripts/grid/plot_n1_redispatch.py --sfx _flat70 && python scripts/grid/dashboard_data.py"
p=$(sbatch --parsable -c 1 --mem 16G --time=01:00:00 -J post -d afterok${all} --output=slurm/logs/%x-%j.out \
  --wrap "cd ~/Seminararbeit_Energy_Price && echo start \$(date) && uv run --no-sync bash -c '$post' && echo end \$(date)")
echo "post=$p"
