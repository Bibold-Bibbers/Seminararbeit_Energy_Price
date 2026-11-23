# Archived: the old 34-cluster model (archived 2026-11-23, Lukas)

The first grid model (steps 3-5, October 2026): redispatch on 34 clusters with equivalent lines between them and 106
"critical" real lines limited individually (80 % / 70 % of rating), and step 5 (two-zone split, zonal and nodal runs)
on it. It was the comparison model after the full-grid n-1 model became the main model (2026-10-27) and is no longer
used (Lukas: "I don't want the clustered one").

What is here
- `scripts/`: `critical_lines.py`, `zones.py`, `compare_zones.py`, `plot_zones.py`, and the full old versions of
  `check_bottlenecks.py` (its old-model check) and `plot_grid_network.py` (right panel with critical lines, Figure 2
  critical lines vs. BNetzA) as they were before the archive
- `tests/`: `test_zones.py`, `test_redispatch_clusters.py` (from `tests/test_clusters.py`); not run by the suite
- `figures/`: `grid_bottlenecks_model_vs_bnetza.pdf`, `grid_bottlenecks_critical_vs_bnetza.pdf`, `grid_zones_2025.pdf`

What stays in the main code
- the 34 clusters themselves (`cluster_network.py`, `assign_clusters.py`, `market_run.py --level clusters`): the
  input layer and the market of the main model
- `scripts/grid/redispatch.py`: its building blocks are imported by `n1_redispatch.py`, `zonal_fb.py`,
  `redispatch_costs.py`, `zone_costs.py`; its own runs on clusters are part of this archive
- `scripts/grid/check_bottlenecks.py`: only the shared helpers (substations, BNetzA elements, map styling)
- the summary tables of the old runs in `data/processed/grid/` (git) and their numbers in RESULTS.md

The archived scripts assume their old place (`parents[2]` = repo root) and are not maintained. Their large
git-ignored outputs (hourly files of the cluster redispatch, critical lines, zonal / nodal runs) can be deleted; rerun
from git history if ever needed.
