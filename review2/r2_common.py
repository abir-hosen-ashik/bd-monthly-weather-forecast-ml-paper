"""Shared set-up for the round-2 analyses: reuse the round-1 pipeline in ../../new/code."""
import importlib
import json
import sys
from pathlib import Path

R2 = Path(__file__).resolve().parents[1]
NEW_CODE = R2.parent / "new" / "code"
sys.path.insert(0, str(NEW_CODE))

import common  # noqa: E402  (round-1 configuration and metrics)

OUT = R2 / "results"
FIG = R2 / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
pf = importlib.import_module("10_panel_forecast")
nat = importlib.import_module("20_national")


def tuned_params():
    log = json.loads((common.RESULTS / "panel" / "tuning.json").read_text())
    return {(r["Target"], r["Model"]): r["best"] for r in log if "best" in r}


def tuning_log():
    return json.loads((common.RESULTS / "panel" / "tuning.json").read_text())
