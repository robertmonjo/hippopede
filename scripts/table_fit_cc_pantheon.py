"""Table 2 of the paper (tab:fit): chi-square of the chronometers and binned Pantheon+ supernovae for flat LCDM, the
hyperconical history with constant index, the projected sectors at the reference t0 and the history averaged over
sectors.  Reads json/fit_cc_pantheon.json and json/fit_sector_average.json (written by fit_cc_pantheon.py and
fit_sector_average.py, which also hold the rows not shown in the table) and writes the tabular to
tables/fit_cc_pantheon.tex.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTORS = (0, 1, 2, 5, 10, 20, 45, 60)


def signed(v):
    return "$%+.2f$" % v


def line(label, cc, sn, dchi2, daic):
    return f"{label} & {cc:.2f} & {sn:.2f} & {signed(dchi2)} & {signed(daic)} \\\\"


def main():
    fit = json.loads((ROOT / "json" / "fit_cc_pantheon.json").read_text())
    avg = json.loads((ROOT / "json" / "fit_sector_average.json").read_text())
    ah = json.loads((ROOT / "json" / "fit_alpha_high.json").read_text())["alpha_high"]
    rows = {r["model"]: r for r in fit["rows"]}
    t0 = fit["figure_t0"]
    lc = rows["LCDM"]
    hc = rows["hyperconical, constant alpha_low"]
    out = [r"\begin{tabular}{lrrrr}", r"\hline",
           r"Model & $\chi^2_{\mathrm{CC}}$ & $\chi^2_{\mathrm{SN}}$ & $\Delta\chi^2$ & $\Delta\mathrm{AIC}$ \\", r"\hline",
           f"Flat $\\Lambda$CDM & {lc['chi2_cc']:.2f} & {lc['chi2_sn']:.2f} & 0 & 0 \\\\",
           line(r"Hyperconical, $\alpha=%.3f$" % avg["cases"]["high"]["alpha_low"], hc["chi2_cc"], hc["chi2_sn"], hc["dchi2"], hc["dAIC"]),
           r"\multicolumn{5}{l}{\textit{Projected sectors, $\alpha_{\mathrm{high}}=%.3f$, $t_0=%.2f$}} \\" % (ah, t0)]
    for th in SECTORS:
        r = rows[f"projected {th}"]
        out.append(line(f"$\\vartheta={th}^\\circ$", r["chi2_cc"], r["chi2_sn"], r["dchi2"], r["dAIC"]))
    out.append(r"\multicolumn{5}{l}{\textit{Average over sectors}} \\")
    for case in ("axial_alpha", "high"):
        c = avg["cases"][case]
        out.append(line(r"$\alpha_{\mathrm{high}}=%.3f$, $t_0=%.2f$" % (c["alpha_high"], c["t0"]),
                        c["chi2_cc"], c["chi2_sn"], c["dchi2"], c["dAIC"]))
    out += [r"\hline", r"\end{tabular}"]
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / "fit_cc_pantheon.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
