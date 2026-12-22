"""Tables of the EWI Merit-Order Tool 2025 as CSV: the plant list and the merit order with the tool's default assumptions.

Source: EWI Merit-Order Tool 2025 (Institute of Energy Economics at the University of Cologne, version 2025.0,
Oct 2025), file English_Excel-Tool_EWI_Merit_Order_Tool_2025.xlsm, downloaded from https://www.ewi.uni-koeln.de
(Merit-Order Tool 2025) into data/raw/ewi_merit_order_tool_2025/. The tool is not changed: its sheets are read with
the values Excel stored at the last save, i.e. with the default fuel and CO2 prices of the "Start" sheet.

Output (data/raw/ewi_merit_order_tool_2025/, read by plot_merit_order.py and grid/assign_plants.py)
  merit_order_2025.csv  sheet "Merit Order": 648 blocks incl. the aggregated units < 10 MW without MaStR number
  plant_list_2025.csv   sheet "Power Plant List": 691 units incl. 43 reserve units, with efficiencies

Each sheet has a title block above the table. The table starts at the row whose first filled cell is the first column
name and ends at the first empty row. Empty columns on the left and right are dropped, and so are the 10 empty
template rows ("(optional)") at the end of the plant list, where a user of the tool can add plants.

Usage: python scripts/convert_ewi_tool.py [--check]   (--check compares with the CSVs on disk instead of writing)
"""
import argparse
import csv
import io
import warnings
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EWI = ROOT / "data" / "raw" / "ewi_merit_order_tool_2025"
TOOL = EWI / "English_Excel-Tool_EWI_Merit_Order_Tool_2025.xlsm"
SHEETS = {"Merit Order": ("MaStR-Nr.", "merit_order_2025.csv"),
          "Power Plant List": ("Included in the Merit Order?", "plant_list_2025.csv")}


def read_table(ws, first_column: str) -> pd.DataFrame:
    """The table of one sheet: header row = the row whose first filled cell is first_column; rows until the first
    row without any value."""
    rows = list(ws.iter_rows(values_only=True))
    for i, row in enumerate(rows):
        filled = [c for c in row if c is not None]
        if filled and str(filled[0]).strip() == first_column:
            start = next(j for j, c in enumerate(row) if c is not None)
            header = [str(c).replace("\n", " ").strip() if c is not None else None for c in row[start:]]
            width = max(j for j, c in enumerate(header) if c is not None) + 1
            data = []
            for r in rows[i + 1:]:
                cells = list(r[start:start + width])
                if all(c is None for c in cells):
                    break
                data.append(cells)
            table = pd.DataFrame(data, columns=header[:width])
            # the plant list ends with 10 empty template rows ("(optional)") for plants a user adds
            return table[table.iloc[:, 1] != "(optional)"].reset_index(drop=True)
    raise ValueError(f"{ws.title}: no header row starting with {first_column!r}")


def as_csv(table: pd.DataFrame) -> str:
    """The table as CSV text in the format of Excel's own CSV export: cell values as Excel shows them (whole numbers
    without a decimal point), Windows line endings."""
    def cell(v):
        if v is None or (isinstance(v, float) and v != v):  # empty cell (None, or NaN after pandas)
            return ""
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(table.columns)
    for row in table.itertuples(index=False):
        writer.writerow([cell(v) for v in row])
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the CSVs on disk, write nothing")
    args = parser.parse_args()
    # openpyxl warns that it drops the data validation of the .xlsm (irrelevant for reading values)
    warnings.filterwarnings("ignore", message="Data Validation extension", category=UserWarning)
    wb = openpyxl.load_workbook(TOOL, read_only=True, data_only=True)
    for sheet, (first, name) in SHEETS.items():
        table = read_table(wb[sheet], first)
        out = EWI / name
        if args.check:
            # compare as written: the CSV text of the new table against the file
            new = pd.read_csv(io.StringIO(as_csv(table)))
            old = pd.read_csv(out)
            pd.testing.assert_frame_equal(new, old, check_dtype=False, rtol=1e-9)
            print(f"{name}: same as on disk ({len(old)} rows)")
        else:
            out.write_bytes(as_csv(table).encode("utf-8"))
            print(f"{name}: {len(table)} rows -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
