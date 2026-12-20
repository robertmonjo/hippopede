"""Table 2 of the paper (tab:fit): chi-square of the chronometers and binned Pantheon+ supernovae for flat LCDM, the
hyperconical history with constant index, the projected sectors as independent histories at the t0 of the reference
point, and the average over the light cone at the reference point.  Reads json/fit_cc_pantheon.json (written by
fit_cc_pantheon.py, which also holds the rows not shown in the table) and json/fit_alpha_high.json, and writes the
tabular to tables/fit_cc_pantheon.tex.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))   # shared modules of the analysis
import projected_hyperconical as PH  # noqa: E402

SECTORS = (0, 1, 2, 5, 10, 20, 45, 60)


def signed(v):
    return "$%+.2f$" % v


def line(label, cc, sn, dchi2, daic):
    return f"{label} & {cc:.2f} & {sn:.2f} & {signed(dchi2)} & {signed(daic)} \\\\"


def main():
    fit = json.loads((ROOT / "json" / "fit_cc_pantheon.json").read_text())
    ah = json.loads((ROOT / "json" / "fit_alpha_high.json").read_text())["alpha_high"]
    rows = {r["model"]: r for r in fit["rows"]}
    t0 = fit["reference_t0"]
    lc = rows["LCDM"]
    hc = rows["hyperconical, constant alpha_low"]
    cone = rows["light cone, reference point"]
    out = [r"\begin{tabular}{lrrrr}", r"\hline",
           r"Model & $\chi^2_{\mathrm{CC}}$ & $\chi^2_{\mathrm{SN}}$ & $\Delta\chi^2$ & $\Delta\mathrm{AIC}$ \\", r"\hline",
           f"Flat $\\Lambda$CDM & {lc['chi2_cc']:.2f} & {lc['chi2_sn']:.2f} & 0 & 0 \\\\",
           line(r"Hyperconical, $\alpha=%.3f$" % PH.ALPHA_LOW, hc["chi2_cc"], hc["chi2_sn"], hc["dchi2"], hc["dAIC"]),
           r"\multicolumn{5}{l}{\textit{Projected sectors, $\alpha_{\mathrm{high}}=%.3f$, $t_0=%.2f$}} \\" % (ah, t0)]
    for th in SECTORS:
        r = rows[f"projected {th}"]
        out.append(line(f"$\\vartheta={th}^\\circ$", r["chi2_cc"], r["chi2_sn"], r["dchi2"], r["dAIC"]))
    out.append(r"\multicolumn{5}{l}{\textit{Average over the light cone, $\alpha_{\mathrm{high}}=%.3f$, $t_0=%.2f$}} \\"
               % (cone["alpha_high"], cone["t0"]))
    out.append(line(r"$\vartheta_{\mathrm{obs}}=%.1f^\circ$" % cone["theta_obs"], cone["chi2_cc"], cone["chi2_sn"],
                    cone["dchi2"], cone["dAIC"]))
    out += [r"\hline", r"\end{tabular}"]
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / "fit_cc_pantheon.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
