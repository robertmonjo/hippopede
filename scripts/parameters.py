"""Parameters of the analysis, read from parameters.json at the root of the package.

parameters.json holds every literature value and every analysis choice (grids, bounds, tolerances, random seeds,
cuts), each with its unit and source (a reference, or the section of the paper that states the choice).  Universal
constants, unit conversions, model definitions and plot styling are written where they are used.
"""

from __future__ import annotations

import json
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "parameters.json"
P = {k: v["value"] for k, v in json.loads(FILE.read_text(encoding="utf-8")).items()}
