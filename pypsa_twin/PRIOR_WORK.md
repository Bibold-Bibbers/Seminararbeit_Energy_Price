# Prior work and choice of base model

Status 2026-11-03. Short by design; details go into the thesis chapter.

## Base model: PyPSA-Eur (decided by Lukas, 2026-11-03)

| | PyPSA-Eur | PyPSA-DE (Ariadne) |
|---|---|---|
| What | Open model of the European power (and sector-coupled) system; Snakemake workflow from raw data to network | Built on PyPSA-Eur, adds German data, policies (nuclear/coal phase-out, net zero 2045) and Ariadne scenarios |
| Purpose | Capacity expansion, but can run one operating year with fixed capacities, electricity only | Transition pathways 2020–2045 in 5-year steps, myopic foresight |
| Grid | OSM-based transmission grid (`base_network: osm`), clustered to N buses | Same, typically ~30 regions in DE + neighbours (arXiv 2510.09414) |
| Weather | atlite + ERA5 cutouts | Same |

Why PyPSA-Eur: the twin models one operating year (2025: dispatch, UC, storage, redispatch), not investment
pathways; PyPSA-DE's pathway and sector machinery would have to be switched off. The comparison with PyPSA-DE
that Robin asked for stays possible as a separate comparison (same code family, same network source).

Pinned version: **PyPSA-Eur v2026.09.0** (commit `c8209014`), environment from its `pixi.lock` (Gurobi included).
The thesis model already uses the PyPSA-Eur OSM network (`data/raw/grid/osm_network_v0.7`), so both models start
from nearly the same lines.

## ENTSO-E Bidding Zone Review (target year 2025, published 2025)

- Alternative DE-LU configurations studied: DE2, DE3, DE4, DE5 (2–5 zones). The thesis model already has DE2–DE4
  from the BZR 2025 Annex I maps (`scripts/grid/city_zones.py`, `zone_configs.csv`); **DE5 is new** for the twin.
- Result as reported: DE5 has the highest net socioeconomic benefit, ~EUR 339 m/year for 2025 (market welfare +
  cost of operational security). Reports disagree on the recommendation (TSO proposal vs. keep status quo);
  **check the main report's Central Europe chapter before citing.**
- Sources: [BZR of the 2025 Target Year](https://eepublicdownloads.blob.core.windows.net/public-cdn-container/clean-documents/Network%20codes%20documents/NC%20CACM/BZR/2025/Bidding_Zone_Review_of_the_2025_Target_Year.pdf),
  [Technical Report 2025](https://eepublicdownloads.blob.core.windows.net/public-cdn-container/clean-documents/Publications/Position%20papers%20and%20reports/2025/ENTSO-E_Bidding_Zone_Configuration_Technical_Report_2025.pdf),
  [Webinar 2025-05-06](https://eepublicdownloads.blob.core.windows.net/public-cdn-container/clean-documents/Network%20codes%20documents/NC%20CACM/BZR/2025/250506_BZ_Study_Public_Webinar.pdf)

## Academic work (to read and cite; not yet checked in detail)

- Egerer et al. (ELMOD): nodal vs. zonal for Germany, market + redispatch two-stage setup
- Challenges in finding stable price zones in Europe ([arXiv 2404.06489](https://arxiv.org/html/2404.06489v4))
- PyPSA-DE paper ([arXiv 2510.09414](https://arxiv.org/pdf/2510.09414)); price formation in a highly renewable
  system ([arXiv 2509.10092](https://arxiv.org/pdf/2509.10092))

## Open data used

| Source | Use in the twin | Already in the thesis repo |
|---|---|---|
| OSM grid via PyPSA-Eur | Network | yes (v0.7) |
| MaStR (`open-mastr`) | Plants, wind turbine sites | yes |
| SMARD | Load, wind/PV totals per TSO area (scaling target) | yes |
| ENTSO-E (`entsoe-py`) | Neighbour day-ahead prices (option B), per-unit generation | token yes, prices to fetch |
| Netztransparenz | Redispatch validation | yes (2025) |
| ERA5 via atlite / Copernicus CDS | Onshore wind profile per bus | **no: needs a CDS account and a 2025 cutout** |
