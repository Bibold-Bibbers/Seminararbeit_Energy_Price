"""Digital twin pipeline entry point (skeleton, step 1).

Usage:
    .venv/bin/python pypsa_twin/run.py --test      # one week, few buses
    .venv/bin/python pypsa_twin/run.py             # full year

Steps follow pypsa_twin/README.md. Only the config check exists yet; every later step raises until it is built.
"""
import argparse
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
STEPS = ["network", "wind", "neighbours", "storage_uc", "zones", "validation", "dashboard"]


def load_config(test: bool) -> dict:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    if test:
        cfg["network"]["clusters_de"] = cfg["test_mode"]["clusters_de"]
    return cfg


def open_values(cfg: dict, prefix: str = "") -> list[str]:
    """Keys still set to OPEN (decisions not made yet)."""
    out = []
    for key, val in cfg.items():
        if isinstance(val, dict):
            out += open_values(val, f"{prefix}{key}.")
        elif val == "OPEN":
            out.append(prefix + key)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="one week, few buses")
    ap.add_argument("--step", choices=STEPS, help="run only this step")
    args = ap.parse_args()

    cfg = load_config(args.test)
    missing = open_values(cfg)
    if missing:
        raise SystemExit("Open decisions in config.yaml: " + ", ".join(missing))
    for step in [args.step] if args.step else STEPS:
        raise NotImplementedError(f"step '{step}' is not built yet")


if __name__ == "__main__":
    main()
