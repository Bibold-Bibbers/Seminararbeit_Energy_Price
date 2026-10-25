"""Full Marktstammdatenregister (MaStR) export for the grid model, mirrored into a local SQLite database.

Source
- Bundesnetzagentur, Marktstammdatenregister, "Gesamtdatenexport" (bulk XML, updated daily, DL-DE-BY-2.0),
  downloaded and parsed with open-mastr. Only the unit tables the grid model needs are imported:
  wind, solar, biomass, hydro and storage.

Output (not in git, see .gitignore)
- data/raw/grid/mastr/data/sqlite/open-mastr.db   SQLite database, one table per technology
- data/raw/grid/mastr/data/xml_download/          bulk zip (~2.5 GB), deleted after a successful import

Used to split TenneT's SMARD series into TenneT_North and TenneT_South by installed capacity per federal state.

Run:  .venv/bin/python scripts/grid/fetch_mastr.py [--keep-zip]
"""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "grid" / "mastr"
TABLES = ["wind", "solar", "biomass", "hydro", "storage"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-zip", action="store_true", help="keep the bulk zip after the import")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    os.environ["OUTPUT_PATH"] = str(RAW)  # open-mastr reads this on import
    from open_mastr import Mastr

    db = Mastr()
    db.download(data=TABLES, date="today")

    if not args.keep_zip:
        for zip_file in (RAW / "data" / "xml_download").glob("*.zip"):
            zip_file.unlink()
            print(f"deleted {zip_file.name}")
    print(f"database: {RAW / 'data' / 'sqlite' / 'open-mastr.db'}")


if __name__ == "__main__":
    main()
