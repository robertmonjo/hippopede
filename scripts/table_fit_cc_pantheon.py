"""Table 2 of the paper (tab:fit): chi-square of the chronometers and binned Pantheon+ supernovae for flat LCDM, the
hyperconical history with constant index, the projected hyperconical model (the projected axial sector) and the
average over the light cone at the t0 of the reference point for several observer sectors.  Reads
json/fit_cc_pantheon.json (written by fit_cc_pantheon.py, which also holds the rows not shown in the table) and
writes the tabular to tables/fit_cc_pantheon.tex, which the manuscript includes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))   # shared modules of the analysis
import projected_hyperconical as PH  # noqa: E402


def signed(v):
    return "$%+.2f$" % v


def line(label, ah, r):
    return f"{label} & {ah} & {r['chi2_cc']:.2f} & {r['chi2_sn']:.2f} & {signed(r['dchi2'])} & {signed(r['dAIC'])} \\\\"


def main():
    fit = json.loads((ROOT / "json" / "fit_cc_pantheon.json").read_text())
    ah = json.loads((ROOT / "json" / "fit_alpha_high.json").read_text())["alpha_high"]
    rows = {r["model"]: r for r in fit["rows"]}
    cones = sorted((r for r in fit["rows"] if r["model"].startswith("light cone ")), key=lambda r: r["theta_obs"])
    lc = rows["LCDM"]
    out = [r"\begin{tabular}{lrrrrr}", r"\hline",
           r"Model & $\alpha_{\mathrm{high}}$ & $\chi^2_{\mathrm{CC}}$ & $\chi^2_{\mathrm{SN}}$ & $\Delta\chi^2$ & $\Delta\mathrm{AIC}$ \\", r"\hline",
           f"Flat $\\Lambda$CDM & -- & {lc['chi2_cc']:.2f} & {lc['chi2_sn']:.2f} & 0 & 0 \\\\",
           line(r"Hyperconical, $\alpha=%.3f$" % PH.ALPHA_LOW, "--", rows["hyperconical, constant alpha_low"]),
           line("Projected hyperconical", "%.3f" % ah, rows["hyperconical, alpha(z)"]),
           r"\multicolumn{6}{l}{\textit{Average over the light cone, $t_0=%.2f$}} \\" % fit["reference_t0"]]
    for r in cones:
        out.append(line(r"$\vartheta_{\mathrm{obs}}=%g^\circ$" % round(r["theta_obs"], 1), "%.3f" % r["alpha_high"], r))
    out += [r"\hline", r"\end{tabular}"]
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / "fit_cc_pantheon.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
