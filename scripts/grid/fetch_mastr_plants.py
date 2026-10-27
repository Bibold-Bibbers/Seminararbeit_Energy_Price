"""Conventional power plants from the MaStR bulk export, read directly from EinheitenVerbrennung.xml.

Why: open-mastr 0.17.4 drops the whole file "EinheitenVerbrennung.xml" when one field holds two numbers ("2467 2473"
as a scalar of type int64), so combustion_extended stays empty (2026-10-27). This script reads the file itself and
keeps only the fields the grid model needs to place the large plants at their real grid connection (full-grid upgrade,
phase B).

Input (git-ignored): data/raw/grid/mastr/combustion_zip/EinheitenVerbrennung.xml, extracted from the MaStR
"Gesamtdatenexport" zip of 2026-10-27 (Bundesnetzagentur, Marktstammdatenregister, DL-DE-BY-2.0).

Output (git-ignored): data/raw/grid/mastr/combustion_units.csv  one row per unit: MaStR number, name, location number,
status, net and gross capacity, coordinates, postcode, state, energy carrier code.

Run:  .venv/bin/python scripts/grid/fetch_mastr_plants.py
"""

from pathlib import Path
from xml.etree.ElementTree import iterparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MASTR = ROOT / "data" / "raw" / "grid" / "mastr"
XML = MASTR / "combustion_zip" / "EinheitenVerbrennung.xml"
OUT = MASTR / "combustion_units.csv"
FIELDS = ["EinheitMastrNummer", "NameStromerzeugungseinheit", "NameKraftwerk", "LokationMaStRNummer",
          "EinheitBetriebsstatus", "Nettonennleistung", "Bruttoleistung", "Laengengrad", "Breitengrad", "Postleitzahl",
          "Ort", "Bundesland", "Energietraeger", "Hauptbrennstoff", "Inbetriebnahmedatum", "DatumEndgueltigeStilllegung"]


def main() -> None:
    rows, row = [], None
    for event, el in iterparse(XML, events=("start", "end")):
        if event == "start" and el.tag == "EinheitVerbrennung":
            row = {}
        elif event == "end":
            if el.tag == "EinheitVerbrennung":
                rows.append(row)
                row = None
                el.clear()
            elif row is not None and el.tag in FIELDS:
                row[el.tag] = el.text
    df = pd.DataFrame(rows, columns=FIELDS)
    for col in ["Nettonennleistung", "Bruttoleistung", "Laengengrad", "Breitengrad"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.to_csv(OUT, index=False)
    print(f"{len(df):,} combustion units, {df['Nettonennleistung'].sum() / 1e6:.1f} GW net; with coordinates: "
          f"{df['Laengengrad'].notna().sum():,} units, "
          f"{df.loc[df['Laengengrad'].notna(), 'Nettonennleistung'].sum() / 1e6:.1f} GW -> {OUT}")


if __name__ == "__main__":
    main()
