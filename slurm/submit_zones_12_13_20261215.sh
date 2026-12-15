#!/bin/bash
# DE3 / DE4 as ENTSO-E's assessed fallback configurations ID 12 / 13 (Lukas 2026-12-15; city_zones.py): rebuild the
# zone pieces (needs the unpacked MaStR, which the server keeps), then the two zone markets and their redispatch, then
# the zone costs and the dashboard data. Runs on the KiRegio login host.
# Sizes as in the 2026-12-04 batch: markets 1 CPU (1.3-2 h), redispatch 4 CPUs / 4 workers (about 35 min).
set -euo pipefail
cd ~/Seminararbeit_Energy_Price
S() { sbatch --parsable "$@"; }
R=scripts/grid/n1_redispatch.py

p=$(S -c 1 --mem 16G --time=00:30:00 -J zone_pieces slurm/run.sbatch python scripts/grid/zone_pieces.py)
echo "zone_pieces=$p"

all=""
for z in z3_entsoe z4_entsoe; do
  m=$(S -c 1 --mem 12G --time=03:00:00 -J mkt_$z -d afterok:$p slurm/run.sbatch python scripts/grid/zonal_uc.py --config $z)
  r=$(S -c 4 --mem 12G --time=01:30:00 -J rd_$z -d afterok:$m slurm/run.sbatch python $R --every 1 --workers 4 --zones $z)
  all="$all:$m:$r"
  echo "$z market=$m redispatch=$r"
done

post="python scripts/grid/zone_costs.py && python scripts/grid/dashboard_data.py"
q=$(sbatch --parsable -c 1 --mem 16G --time=00:45:00 -J post -d afterok${all} --output=slurm/logs/%x-%j.out \
  --wrap "cd ~/Seminararbeit_Energy_Price && echo start \$(date) && uv run --no-sync bash -c '$post' && echo end \$(date)")
echo "post=$q"
