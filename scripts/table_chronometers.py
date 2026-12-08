"""Table 1 of the paper (tab:datasets): the cosmic-chronometer measurements used by the likelihood (the rows of
data/cc_compilation/cc_compilation.csv with use_default = 1, as read by data_loaders.load_cc), in two columns ordered
by redshift.  Redshifts are rounded to three decimals.  Marks: (a) D4000n measurements of Moresco et al., whose
stellar-population covariance enters the likelihood; (b) the correlated measurements of Loubser et al. (DESI DR1).
Writes the tabular to tables/chronometers.tex.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIB = {"Zhang2014": "zhang2014hubble", "Jimenez2003": "jimenez2003ages", "Simon2005": "simon2005dark",
       "Moresco2012": "moresco2012improved", "Moresco2015": "moresco2015raising", "Moresco2016": "moresco2016six",
       "Loubser2025a": "loubser2025bcg", "Loubser2025b": "loubser2025desi", "Ratsimbazafy2017": "ratsimbazafy2017salt",
       "Stern2010": "stern2010chronometers", "Tomasetti2025": "tomasetti2026clusters",
       "Tomasetti2023": "tomasetti2023vandels", "Borghi2022": "borghi2022toward"}


def cell(r):
    key = r["reference_key"]
    sp, sm = float(r["sigma_total_plus"]), float(r["sigma_total_minus"])
    err = r"$\pm%s$" % float(sp) if sp == sm else "$^{+%.2f}_{-%.2f}$" % (sp, sm)
    mark = "$^{a}$" if key.startswith("Moresco") else "$^{b}$" if key == "Loubser2025b" else ""
    return r"%s & %s%s%s & \cite{%s}" % (round(float(r["z"]), 3), float(r["H"]), err, mark, BIB[key])


def main():
    with open(ROOT / "data" / "cc_compilation" / "cc_compilation.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["use_default"].strip() == "1"]
    rows.sort(key=lambda r: float(r["z"]))
    half = (len(rows) + 1) // 2
    out = [r"\begin{tabular}{llr@{\qquad}llr}", r"\hline", r"$z$ & $H(z)$ & Ref. & $z$ & $H(z)$ & Ref. \\", r"\hline"]
    for i in range(half):
        right = cell(rows[half + i]) if half + i < len(rows) else " & & "
        out.append(f"{cell(rows[i])} & {right} \\\\")
    out += [r"\hline", r"\end{tabular}"]
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / "chronometers.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(rows)} chronometers written to tables/chronometers.tex")


if __name__ == "__main__":
    main()
