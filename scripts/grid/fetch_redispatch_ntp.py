"""Grid model: all redispatch measures 2025 of the German TSOs from the Netztransparenz API.

One row per measure: start and end (UTC), reason (current / voltage), direction (increase / reduce feed-in), mean and
maximum MW, total MWh, instructing and requesting TSO, affected plant (or grid area), primary energy type
(Konventionell / Erneuerbar / Sonstiges). Used to add the real renewable curtailment back onto the SMARD feed-in
(which is after curtailment; vault idea "Grid model - add back real RE curtailment from Netztransparenz") and to
compare the model's redispatch with the real one per plant.

Source: Netztransparenz.de (50Hertz, Amprion, TenneT, TransnetBW), API ds.netztransparenz.de/api/v1/data/redispatch.
Credentials: archive/netztransparenz/client_PW.txt (git-ignored; line "Client_ID: ...", the secret on its own line),
looked up in this checkout or the main checkout of a git worktree.

Output: data/raw/grid/netztransparenz_redispatch_2025.csv (raw, ";"-separated as delivered)

Run:  .venv/bin/python scripts/grid/fetch_redispatch_ntp.py [--refresh]   (~1 min)
"""

import argparse
import io
import subprocess
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "grid" / "netztransparenz_redispatch_2025.csv"
TOKEN_URL = "https://identity.netztransparenz.de/users/connect/token"
API = "https://ds.netztransparenz.de/api/v1/data/redispatch"


def credentials() -> tuple[str, str]:
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True)
    main = (ROOT / common.stdout.strip()).resolve().parent if common.returncode == 0 else ROOT
    for base in (ROOT, main):
        f = base / "archive" / "netztransparenz" / "client_PW.txt"
        if f.exists():
            lines = [x.strip() for x in f.read_text().splitlines() if x.strip()]
            cid = next(x.split(":", 1)[1].strip() for x in lines if x.lower().startswith("client_id"))
            return cid, next(x for x in lines if not x.lower().startswith("client_"))
    raise FileNotFoundError("archive/netztransparenz/client_PW.txt")


def token() -> str:
    cid, secret = credentials()
    r = requests.post(TOKEN_URL, timeout=60, data={"grant_type": "client_credentials", "client_id": cid,
                                                     "client_secret": secret})
    r.raise_for_status()
    return r.json()["access_token"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    if OUT.exists() and not ap.parse_args().refresh:
        print(f"{OUT} exists (use --refresh)")
        return
    tok = token()
    parts = []
    for start in pd.date_range("2025-01-01", "2025-12-01", freq="MS"):
        end = start + pd.offsets.MonthBegin(1)
        url = f"{API}/{start:%Y-%m-%dT%H:%M:%S}/{end:%Y-%m-%dT%H:%M:%S}"
        r = requests.get(url, headers={"Authorization": f"Bearer {tok}"}, timeout=300)
        if r.status_code == 401:  # token valid for 1 h
            tok = token()
            r = requests.get(url, headers={"Authorization": f"Bearer {tok}"}, timeout=300)
        r.raise_for_status()
        parts.append(pd.read_csv(io.StringIO(r.text), sep=";", dtype=str))
        print(f"{start:%Y-%m}: {len(parts[-1]):,} measures")
    df = pd.concat(parts, ignore_index=True).drop_duplicates()
    OUT.write_text(df.to_csv(sep=";", index=False))
    print(f"{len(df):,} measures -> {OUT}")


if __name__ == "__main__":
    main()
