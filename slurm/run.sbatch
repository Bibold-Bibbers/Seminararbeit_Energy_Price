#!/bin/bash
# Generic job for the grid model: sbatch slurm/run.sbatch <command...>
# e.g. sbatch --time=00:30:00 slurm/run.sbatch python scripts/grid/redispatch.py --level clusters
#SBATCH --job-name=grid
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
cd ~/Seminararbeit_Energy_Price
source .venv/bin/activate
export GRID_SOLVER=highs  # no Gurobi licence on KiRegio (named-user licence on the Mac only); lp_solver.py
echo "host $(hostname), start $(date)"
srun "$@" || exit $?  # a failed run must fail the job (Slurm dependencies use the exit code)
echo "end $(date)"
