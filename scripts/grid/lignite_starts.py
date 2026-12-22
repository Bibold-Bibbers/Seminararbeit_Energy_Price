"""Lignite starts per unit and year: final market (market_uc_nbspread_2025.npz) vs. ENTSO-E actual output (A73).
Thesis 6.5 (Lukas 2026-12-15: numbers on the final model). Same method as the check of 2026-11-07: the 21 lignite units >= 100 MW matched by name; real on = output >= 10 % of the
unit's p99 (missing hours keep the previous state); a start = off -> on between consecutive hours (UTC)."""
import re
import numpy as np
import pandas as pd

G = "data/processed/grid/"
z = np.load(G + "market_uc_nbspread_2025.npz", allow_pickle=True)
uc = pd.Series(z["uc"])
status = pd.DataFrame(z["status"], columns=uc)
units = pd.read_csv(G + "entsoe_generation_units_2025.csv")
units = units[units.fuel == "lignite"]
gen = pd.read_csv(G + "entsoe_generation_2025.csv", index_col=0, usecols=lambda c: c in set(units.eic) or c == units.columns[0] or c.startswith("time"))

def norm(s):
    s = re.sub(r"\(.*?\)|Kraftwerk|KW|Block", " ", s)
    return " ".join(s.split()).lower()

model_names = {norm(l.split(" | ")[1]): l for l in uc if "Lignite" in l and " | " in l}

def starts(on: np.ndarray) -> int:
    return int(((on[1:]) & (~on[:-1])).sum())

def off_spells(on: np.ndarray) -> list:
    out, run = [], 0
    for v in on:
        if not v: run += 1
        elif run: out.append(run); run = 0
    return out

rows = []
for _, u in units.iterrows():
    key = norm(u["name"])
    lab = model_names.get(key)
    assert lab is not None, f"no model unit for {u['name']}"
    m_on = status[lab].values > 0.5
    g = gen[u.eic]
    r_on = (g >= 0.1 * g.quantile(0.99)).where(g.notna()).ffill().fillna(False).astype(bool).values
    rows.append(dict(unit=u["name"], model_starts=starts(m_on), real_starts=starts(r_on),
                     model_on_share=m_on.mean(), real_on_share=r_on.mean(),
                     model_median_off_h=np.median(off_spells(m_on)) if off_spells(m_on) else np.nan,
                     real_median_off_h=np.median(off_spells(r_on)) if off_spells(r_on) else np.nan))
d = pd.DataFrame(rows)
print(d.round(2).to_string(index=False))
print(f"\nunits {len(d)}; mean starts per unit and year: model {d.model_starts.mean():.1f}, real {d.real_starts.mean():.1f}; "
      f"median off-spell (median over units): model {d.model_median_off_h.median():.0f} h, real {d.real_median_off_h.median():.0f} h")
d.to_csv(G + "lignite_starts_2025.csv", index=False)
