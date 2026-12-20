"""Reference point of the paper: the minimum of the average over the light cone fitted jointly to the
chronometers, the unbinned Pantheon+ supernovae and the CatWISE dipole excess (Fig. ball).

The fit itself is done by plot_ball_zoom_unbinned.py on the refined map near the minima (run_all.py --extended,
output json/ball_zoom_unbinned_wide.json, key 'best_cc_sn_catwise').  This script copies that point, the present
time t0, the observer sector theta_obs and the asymptotic projection index alpha_high, to
json/reference_point.json, from which every result quoted at the reference point is computed: the sector
kinematics and Fig. 2, the fixed-t0 rows of Table 2, the redshift reach of the directional construction and the
comparison with reported dipoles.  load() returns the same values to other scripts.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON = ROOT / "json"   # numerical outputs; figs/ holds the figures of the paper
SOURCE = "ball_zoom_unbinned_wide.json"
KEY = "best_cc_sn_catwise"


def load():
    """(t0, theta_obs [deg], alpha_high) of json/reference_point.json; run this script first."""
    p = JSON / "reference_point.json"
    if not p.exists():
        raise FileNotFoundError("json/reference_point.json not found: run scripts/reference_point.py")
    d = json.loads(p.read_text())
    return d["t0"], d["theta_obs"], d["alpha_high"]


def main():
    best = json.loads((JSON / SOURCE).read_text())[KEY]
    out = {"t0": float(best["t0"]), "theta_obs": float(best["theta_obs"]), "alpha_high": float(best["alpha_high"]),
           "dchi2_cc_sn": float(best["dchi2_cc_sn"]),
           "source": f"json/{SOURCE}, '{KEY}': minimum of chronometers + unbinned Pantheon+ + CatWISE amplitude"}
    (JSON / "reference_point.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
