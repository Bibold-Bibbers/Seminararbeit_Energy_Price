"""Step 1: download the German spot market price (Spotmarktpreis, § 3 Nr. 42a EEG) and the German grid load.

Sources
- Spot price: Netztransparenz.de Web API (the four German TSOs), endpoint Spotmarktpreise.
  Day-ahead price of the German bidding zone, volume-weighted across exchanges; hourly until
  30 Sep 2025, quarter-hourly from 1 Oct 2025. Unit ct/kWh.
- Load: Energy-Charts API (Fraunhofer ISE), public_power, series "Load", 15-min resolution, MW.
  Used as weight in step 2 (weight_spot_prices.py), since exchange volumes are not freely available.

Archived: the prices match SMARD (scripts/fetch_prices.py) except on 26 Jun 2024 (EPEX decoupling).
Credentials are read from client_PW.txt next to this script (line "Client_ID: ..." plus the secret on its own line).

Run:  .venv/bin/python archive/netztransparenz/fetch_netztransparenz.py
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RAW = HERE / "data" / "raw"
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_prices import get_json  # noqa: E402

TOKEN_URL = "https://identity.netztransparenz.de/users/connect/token"
NTP_API = "https://ds.netztransparenz.de/api/v1/data/Spotmarktpreise"
ENERGY_CHARTS_POWER = "https://api.energy-charts.info/public_power"

START = date(2021, 10, 1)  # five years back, from the start of a month


def read_credentials() -> tuple[str, str]:
    lines = [l.strip() for l in (HERE / "client_PW.txt").read_text().splitlines() if l.strip()]
    client_id = next(l.split(":", 1)[1].strip() for l in lines if l.lower().startswith("client_id"))
    secret = next(l for l in lines if not l.lower().startswith("client_id"))
    return client_id, secret


def get_token() -> str:
    client_id, secret = read_credentials()
    r = requests.post(TOKEN_URL, timeout=60, data={
        "grant_type": "client_credentials", "client_id": client_id, "client_secret": secret})
    r.raise_for_status()
    return r.json()["access_token"]


def month_starts() -> list[pd.Timestamp]:
    """Request boundaries (UTC). Starts one day early so the first local (Berlin) month is complete."""
    months = list(pd.date_range(START, date.today(), freq="MS"))
    return [months[0] - pd.Timedelta(days=1)] + months[1:] + [pd.Timestamp(date.today())]


def fetch_spot() -> pd.DataFrame:
    """Spot prices in ct/kWh, one row per delivery period, timestamps in UTC."""
    token = get_token()
    starts = month_starts()
    parts = []
    for a, b in zip(starts[:-1], starts[1:]):
        url = f"{NTP_API}/{a:%Y-%m-%dT%H:%M:%S}/{b:%Y-%m-%dT%H:%M:%S}"
        r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=120)
        if r.status_code == 401:  # token is valid for 1 h
            token = get_token()
            r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=120)
        r.raise_for_status()
        rows = [l.split(";") for l in r.text.strip().splitlines()[1:]]
        print(f"  {a:%Y-%m}: {len(rows)} periods")
        parts += rows

    df = pd.DataFrame(parts, columns=["date", "from", "tz_from", "to", "tz_to", "price"])
    assert set(df["tz_from"]) == {"UTC"}, "unexpected time zone in API response"
    start = pd.to_datetime(df["date"] + " " + df["from"], format="%d.%m.%Y %H:%M", utc=True)
    end = pd.to_datetime(df["date"] + " " + df["to"], format="%d.%m.%Y %H:%M", utc=True)
    end = end.where(end > start, end + pd.Timedelta(days=1))  # period ending at midnight
    out = pd.DataFrame({
        "start_utc": start,
        "end_utc": end,
        "spot_ct_kwh": pd.to_numeric(df["price"].str.replace(",", "."), errors="coerce"),
    })
    return out.drop_duplicates("start_utc").sort_values("start_utc").reset_index(drop=True)


def fetch_load() -> pd.DataFrame:
    """German grid load in MW at 15-min resolution, timestamps in UTC."""
    parts = []
    for year in range(START.year, date.today().year + 1):
        start = max(date(year, 1, 1), START)
        end = min(date(year, 12, 31), date.today())
        d = get_json(ENERGY_CHARTS_POWER, {"country": "de", "start": start.isoformat(), "end": end.isoformat()})
        load = next(p["data"] for p in d["production_types"] if p["name"] == "Load")
        idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
        parts.append(pd.DataFrame({"start_utc": idx, "load_mw": load}))
        print(f"  load {year}: {len(idx)} quarter-hours")
    df = pd.concat(parts).dropna()
    return df.drop_duplicates("start_utc").sort_values("start_utc").reset_index(drop=True)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    print("Netztransparenz spot prices")
    spot = fetch_spot()
    spot.to_csv(RAW / "spotmarktpreis_DE_netztransparenz.csv", index=False)
    print(f"  -> {len(spot)} rows, {spot.start_utc.min()} .. {spot.start_utc.max()}")

    print("Energy-Charts load")
    load = fetch_load()
    load.to_csv(RAW / "load_DE_15min.csv", index=False)
    print(f"  -> {len(load)} rows, {load.start_utc.min()} .. {load.start_utc.max()}")


if __name__ == "__main__":
    main()
