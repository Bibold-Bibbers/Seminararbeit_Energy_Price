#!/bin/bash
# Batch rerun 2026-12-03 (bid 0 + batch 2026-12-01). Runs on the KiRegio login host; only sbatch calls.
# CPU use: markets at 1 CPU (the alert only counts jobs > 1 CPU), redispatch at 4 CPUs / 4 workers (68-72 % last time).
set -euo pipefail
cd ~/Seminararbeit_Energy_Price
S() { sbatch --parsable "$@"; }
R=scripts/grid/n1_redispatch.py
MKT="-c 1 --mem 12G"
RD="-c 4 --mem 12G"

a1=$(S $MKT --time=03:00:00 -J mkt_1z -d afterok:31422 slurm/run.sbatch python $R --market-only)
b1=$(S $MKT --time=03:00:00 -J mkt_nbfixed -d afterok:31422 slurm/run.sbatch python $R --neighbours measured --market-only)
a2=$(S $RD --time=02:00:00 -J rd_1z -d afterok:$a1 slurm/run.sbatch python $R --every 1 --workers 4)
b2=$(S $RD --time=02:00:00 -J rd_nbfixed -d afterok:$b1 slurm/run.sbatch python $R --every 1 --workers 4 --neighbours measured)
c=$(S $RD --time=02:30:00 -J rd_flat70 -d afterok:$a1 slurm/run.sbatch python $R --every 1 --workers 4 --flat-limit 0.7)
echo "a1=$a1 b1=$b1 a2=$a2 b2=$b2 c=$c"

# zone markets need the CNEC file of the one-zone redispatch (a2); zone redispatch in 3 lanes of 2 (max 12 CPUs)
all="$a2:$b2:$c"
lane=(x x x); i=0
for z in z2 z3_entsoe z3_tso z4_entsoe z4_tso z5_entsoe; do
  m=$(S $MKT --time=04:00:00 -J mkt_$z -d afterok:$a2 slurm/run.sbatch python scripts/grid/zonal_uc.py --config $z)
  k=$((i % 3)); dep="afterok:$m"; [ "${lane[$k]}" != x ] && dep="$dep,afterany:${lane[$k]}"
  r=$(S $RD --time=01:30:00 -J rd_$z -d $dep slurm/run.sbatch python $R --every 1 --workers 4 --zones $z)
  lane[$k]=$r; all="$all:$m:$r"; i=$((i + 1))
  echo "$z market=$m redispatch=$r"
done

post="python scripts/grid/validate_bnetza.py && python scripts/grid/zone_costs.py && python scripts/grid/redispatch_costs.py \
&& python scripts/grid/price_model_vs_actual.py && python scripts/grid/plot_n1_redispatch.py \
&& python scripts/grid/plot_n1_redispatch.py --sfx _flat70 && python scripts/grid/dashboard_data.py"
p=$(sbatch --parsable -c 1 --mem 16G --time=01:00:00 -J post -d afterok:$all --output=slurm/logs/%x-%j.out \
  --wrap "cd ~/Seminararbeit_Energy_Price && echo start \$(date) && uv run --no-sync bash -c '$post' && echo end \$(date)")
echo "post=$p"
