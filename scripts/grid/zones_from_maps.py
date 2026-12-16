"""Grid model, zones: the zone of every substation in the ENTSO-E splits, read from the maps of the Bidding Zone Review.

Decided by Lukas 2026-11-23: the ENTSO-E splits follow the maps in Annex I of ENTSO-E, "Bidding Zone Review of the
2025 Target Year", Main Report, April 2025, pp. 132-134 (images in data/raw/grid/entsoe_bzr_2025_maps/):
- DE2 = p. 132 (ACER ID 2), DE3 = p. 133 first map (ACER configuration 3, "DE3 (Spectral P1)"), DE4 = p. 133 second
  map (configuration 4), DE5 = p. 134 (ACER ID 14). The p. 133 maps are ACER's default configurations 3 / 4 (they
  cut the Ruhr); ENTSO-E assessed the Amprion-aligned fallbacks 12 / 13 instead (report pp. 98-99, Figure 63). Since
  2026-12-15 (Lukas) the model's DE3 / DE4 are these fallbacks, derived in city_zones.py from the readings of the
  configuration-3 and DE5 maps; the configuration-4 reading is kept here but no longer used
- each map shows the nodes of ENTSO-E's model as coloured dots on a lon/lat grid. The grid lines (6-16 °E, 48-54 °N)
  were located in each image; lon is linear in the pixel column, lat linear in the Mercator ordinate (fit residual
  below 2 px, about 2 km)
- zone of a substation = colour of the nearest map dot, using only dot centres (a coloured pixel whose 3x3
  neighbourhood has the same colour; the soft JPEG edges of the dots are left out); colours by hue (orange 0-28,
  yellow 28-65, green 65-165, blue 180-245, purple 255-340 degrees; saturation > 110, value > 70)
- clarity = share of dot-centre pixels within about 10 km that have the same colour; below 0.75 the substation was
  checked by hand on check plots (Lukas 2026-11-23: all fine except one correction, data/raw/grid/zone_corrections.csv)

Output: data/processed/grid/zone_map_reading.csv (config, bus_id, zone, clarity, corrected)
Run:  .venv/bin/python scripts/grid/zones_from_maps.py   (~10 s)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from network import GRID  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MAPS_DIR = ROOT / "data" / "raw" / "grid" / "entsoe_bzr_2025_maps"
CORRECTIONS = ROOT / "data" / "raw" / "grid" / "zone_corrections.csv"
OUT = GRID / "zone_map_reading.csv"
LONS, LATS = [6, 8, 10, 12, 14, 16], [54, 52, 50, 48]
HUE = {"orange": [(0, 28), (340, 361)], "yellow": [(28, 65)], "green": [(65, 165)], "blue": [(180, 245)],
       "purple": [(255, 340)]}
RADIUS_PX = 8  # ~10 km on these maps
# config: image, pixel column of the 6..16 °E grid lines, pixel row of the 54..48 °N grid lines, colour -> zone
MAPS = {
    "z2": ("de2_annex_p132.jpg", [158, 267, 376, 484, 594, 703], [130, 315, 487, 655],
           {"blue": "North", "orange": "South"}),
    "z3_entsoe": ("de3_annex_p133.jpg", [155, 268, 379, 491, 603, 715], [131, 321, 498, 669],
                  {"blue": "North-West", "orange": "East", "yellow": "South"}),
    "z4_entsoe": ("de4_annex_p133.jpg", [155, 267, 379, 491, 605, 717], [130, 317, 498, 667],
                  {"blue": "North-West", "orange": "West", "yellow": "East", "purple": "South"}),
    "z5_entsoe": ("de5_annex_p134.jpg", [149, 260, 372.5, 481, 593, 704], [128, 312, 487, 653],
                  {"blue": "North-West", "orange": "West", "yellow": "East", "purple": "South",
                   "green": "Schleswig-Holstein"}),
}


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def read_map(config: str, subs: pd.DataFrame) -> pd.DataFrame:
    f, cols, rows, names = MAPS[config]
    hsv = np.asarray(Image.open(MAPS_DIR / f).convert("RGB").convert("HSV")).astype(int)
    hue, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1], hsv[..., 2]
    keys = list(names)
    cls = np.full(hue.shape, -1)
    for k_i, k in enumerate(keys):
        for lo, hi in HUE[k]:
            cls[(hue >= lo) & (hue < hi) & (s > 110) & (v > 70)] = k_i
    ax_, bx = np.polyfit(LONS, cols, 1)
    ay, by = np.polyfit(merc(np.array(LATS)), rows, 1)
    cls[:, int(ax_ * 16.4 + bx):] = -1  # legend right of the map
    centre = np.zeros_like(cls, dtype=bool)
    for k_i in range(len(keys)):
        m = cls == k_i
        centre |= m & (ndimage.uniform_filter(m.astype(float), size=3) > 0.99)
    yy, xx = np.nonzero(centre)
    lab = cls[yy, xx]
    out = []
    for r in subs.itertuples():
        px, py = ax_ * r.x + bx, ay * merc(r.y) + by
        d = np.hypot(xx - px, yy - py)
        i = int(np.argmin(d))
        near = d < RADIUS_PX
        out.append({"config": config, "bus_id": r.bus_id, "zone": names[keys[lab[i]]],
                    "clarity": round(float((lab[near] == lab[i]).mean()) if near.any() else 1.0, 2)})
    return pd.DataFrame(out)


def main() -> None:
    subs = pd.read_csv(GRID / "buses_nodes.csv")[["bus_id", "x", "y"]]
    t = pd.concat([read_map(c, subs) for c in MAPS], ignore_index=True)
    corr = pd.read_csv(CORRECTIONS)
    t["corrected"] = False
    for r in corr.itertuples():
        hit = (t["config"] == r.config) & (t["bus_id"] == r.bus_id)
        assert hit.sum() == 1, (r.config, r.bus_id)
        t.loc[hit, ["zone", "corrected"]] = [r.zone, True]
    t.to_csv(OUT, index=False)
    for c, g in t.groupby("config", sort=False):
        print(f"{c:10s} {g['zone'].value_counts().to_dict()}  unclear (< 0.75): {(g['clarity'] < 0.75).sum()}, "
              f"corrected: {g['corrected'].sum()}")


if __name__ == "__main__":
    main()
