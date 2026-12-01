#!/bin/bash
# Generic job for the grid model: sbatch slurm/run.sbatch <command...>
# e.g. sbatch --time=01:00:00 -c 4 --mem 12G slurm/run.sbatch python scripts/grid/n1_redispatch.py --every 4 --workers 4
# CPU-only jobs go to the partition cpu by themselves (d3-server-use skill). Solver: Gurobi (academic WLS licence in
# ~/gurobi.lic since 2026-11-20), HiGHS only if GRID_SOLVER=highs is set (lp_solver.py). stderr goes into the --output
# log as well. The runs are under 24 h and need no checkpoints.
#SBATCH --job-name=grid
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
cd ~/Seminararbeit_Energy_Price
echo "host $(hostname), start $(date)"
srun uv run --no-sync "$@" || exit $?  # a failed run must fail the job (Slurm dependencies use the exit code)
echo "end $(date)"
