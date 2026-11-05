"""Digital twin: redispatch per week, model vs. the real TSO measures 2025 (Netztransparenz).

For every week with a twin_redispatch summary (rd_summary_<start>_<end>_<suffix>.csv in data/results/), the real
current-related measures of the same week: reasons "Strombedingter Redispatch", "Strom- und Spannungsbedingter RD"
and "Strombedingter Countertrade DE-…" (voltage-only measures, test runs and reserve test starts excluded), counted by
the start day of a measure.
- up      = model plants up + grid reserve   vs. real "erhöhen", without countertrading ("Börse")
- down    = model conventional plants down   vs. real "reduzieren", Konventionell + Sonstiges
- curtail = model wind/PV curtailment        vs. real "reduzieren", Erneuerbar
- ct      = model countertrading export      vs. real countertrading (all directions)
Real up also contains the replacement of distribution-grid curtailment (not in the TSO down list), so the up/down
comparison is approximate; the curtailment is TSO-ordered only (the model has no distribution grid).

Year projection: sample mean per week × 52.14 against BNetzA 2025 (Knowledge note "Congestion management in Germany
2025", as in validate_bnetza.py: up incl. countertrading ~11.0 TWh, conventional down ~6.2, curtailment from
transmission congestion ~6.1 TWh).

Run (any env with pandas):  python pypsa_twin/twin_vs_real.py [--suffix resmarkup_thesis_nbmeasured_nlsplit]  (curves: resmarkup_thesis)
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "data" / "results"
NTP = HERE.parent / "data" / "raw" / "grid" / "netztransparenz_redispatch_2025.csv"
BNETZA = {"up_incl_ct_TWh": 11.0, "down_TWh": 6.2, "curtail_TWh": 6.1}  # validate_bnetza.py reference (approx.)


def real_week(d: pd.DataFrame, start: str, end: str) -> dict:
    w = d[(d["t"] >= start) & (d["t"] < end)]
    up = w["RICHTUNG"].str.endswith("erhöhen")
    ct = w["GRUND_DER_MASSNAHME"].str.contains("Countertrade")
    gwh = lambda m: w.loc[m, "GESAMTE_ARBEIT_MWH"].sum() / 1e3  # noqa: E731
    return dict(up_real=gwh(up & ~ct), down_real=gwh(~up & ~ct & (w["PRIMAERENERGIEART"] != "Erneuerbar")),
                curtail_real=gwh(~up & ~ct & (w["PRIMAERENERGIEART"] == "Erneuerbar")), ct_real=gwh(ct))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="resmarkup_thesis_nbmeasured_nlsplit")
    args = ap.parse_args()
    d = pd.read_csv(NTP, sep=";", decimal=",")
    d = d[d["GRUND_DER_MASSNAHME"].str.startswith(("Strombedingter", "Strom- und Spannungsbedingter"))].copy()
    d["t"] = pd.to_datetime(d["BEGINN_DATUM"], format="%d.%m.%Y")
    rows = []
    for f in sorted(RES.glob(f"rd_summary_*_{args.suffix}.csv")):
        start, end = f.stem.split("_")[2:4]
        s = pd.read_csv(f).set_index("variant").loc["paid"]
        rows.append(dict(week=start, up_model=s["up_GWh"] + s["reserve_GWh"], down_model=s["down_GWh"],
                         curtail_model=s["curtail_GWh"], ct_model=s["ct_export_GWh"] + s["ct_import_GWh"],
                         spill_model=s["spill_GWh"], cost_model_m=s["net_cost_m"], **real_week(d, start, end)))
    t = pd.DataFrame(rows).set_index("week")
    for k in ("up", "down", "curtail", "ct"):
        t[f"{k}_ratio"] = t[f"{k}_model"] / t[f"{k}_real"].where(t[f"{k}_real"] > 0.5)
    cols = [c for k in ("up", "down", "curtail", "ct") for c in (f"{k}_model", f"{k}_real", f"{k}_ratio")]
    print("GWh per week, model (twin, one zone) vs. real TSO measures:")
    print(t[cols + ["spill_model"]].round(2).to_string())
    tot = t[[c for c in cols if not c.endswith("ratio")]].sum()
    print("\nsample total [GWh]:", ", ".join(f"{k} {tot[f'{k}_model']:.0f} vs. {tot[f'{k}_real']:.0f} "
                                              f"({tot[f'{k}_model'] / tot[f'{k}_real']:.2f}×)"
                                              for k in ("up", "down", "curtail", "ct")))
    f = 52.14 / len(t)
    print(f"year projection (× {f:.2f}) [TWh]: up incl. countertrading {(tot['up_model'] + tot['ct_model']) * f / 1e3:.1f}"
          f" (real sample {(tot['up_real'] + tot['ct_real']) * f / 1e3:.1f}, BNetzA ~{BNETZA['up_incl_ct_TWh']}), "
          f"conventional down {tot['down_model'] * f / 1e3:.1f} (real {tot['down_real'] * f / 1e3:.1f}, BNetzA "
          f"~{BNETZA['down_TWh']}), curtailment {tot['curtail_model'] * f / 1e3:.1f} (real TSO "
          f"{tot['curtail_real'] * f / 1e3:.1f}, BNetzA transmission ~{BNETZA['curtail_TWh']})")
    t.to_csv(RES / f"twin_vs_real_{args.suffix}.csv")


if __name__ == "__main__":
    main()
