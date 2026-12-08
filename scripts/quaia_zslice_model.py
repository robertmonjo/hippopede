"""Redshift dependence of the quasar dipole excess: Quaia slices vs the hippopede shape.

Data: dipole_zslices/results.json (Quaia G<20.0, |b|>30 deg, selection function applied;
excess = measured dipole minus kinematic expectation along the CMB dipole, per slice).
Model: for an observer at small theta_obs the count dipole is D_i = theta_obs f_i(t0) along a
common sky direction u.  f_i is the dipole of quasar_dipole_fit.dipole for a flat p(z) inside
slice i, with the slice's own count slope x_i, at theta_obs = 1 deg (the dipole is linear in
theta_obs for small offsets, so the fitted amplitude a is theta_obs in degrees).  Reference t0
from json/t0_summary.json plus a grid of values.
Fit: chi2 = sum_i |e_i - a f_i u|^2 / sigma_i^2 (per-component mock errors), minimised
analytically over a and u.  The same is done for a redshift-independent shape f_i = 1.
Only slices inside the model tables (z <= 2.1) are used.  With --theta-obs the slice dipoles are also
computed at those observer sectors (f_theta, |D_i| without the linear approximation).
Writes json/quaia_zslice_model.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
from parameters import P  # noqa: E402

import pantheon_offaxis_direction as T  # noqa: E402
import sector_geometry as G  # noqa: E402
import quasar_dipole_fit as Q  # noqa: E402

THETA_OBS: list[float] = []   # optional observer sectors [deg] for f_theta


def load_slices():
    r = json.loads((ROOT / "dipole_zslices" / "results.json").read_text())
    rows = []
    for s in r["slices"]:
        if not isinstance(s["z_range"], list):
            continue  # full sample
        lo, hi = s["z_range"]
        if hi > P["QUAIA_SLICE_Z_MAX"]:
            continue  # full sample and slices beyond the tables
        d = s["dip"]
        rows.append({"z": (lo, hi), "x": s["x"], "e": np.array(d["excess_vec"]),
                     "sig": d["sigma_mocks_per_component"], "amp": d["excess_amp"]})
    return rows


def shape(tab, zlo, zhi, x, theta=1.0):
    zq = Q.Z_Q
    p = ((zq >= zlo) & (zq <= zhi)).astype(float)
    p /= np.trapezoid(p, zq)
    return Q.dipole(tab, theta, x, p)[0]


def fit(e, sig, f):
    w = 1.0 / sig**2
    S = np.sum((w * f)[:, None] * e, axis=0)
    F = np.sum(w * f * f)
    chi2 = float(np.sum(w * np.sum(e * e, axis=1)) - S @ S / F)
    a = float(np.linalg.norm(S) / F)
    return chi2, a, S / np.linalg.norm(S)


def options():
    """--from-average-fit: alpha_high of fit_sector_average.py, a dense grid of t0 and outputs with the
    suffix _sector_average_alpha (used by plot_observer_sky.py --landscape)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-average-fit", action="store_true")
    ap.add_argument("--alpha-high", type=float, default=None, help="any alpha_high; outputs get the suffix _ah<value>")
    ap.add_argument("--t0-range", nargs=2, type=float, default=tuple(P["DIPOLE_T0_RANGE"]), metavar=("MIN", "MAX"),
                    help="range of the t0 grid (geometric) with --alpha-high or --from-average-fit")
    ap.add_argument("--t0-n", type=int, default=10, help="number of t0 values in that grid")
    ap.add_argument("--theta-obs", nargs="+", type=float, default=None, help="observer sectors [deg] (default THETA_OBS)")
    ap.add_argument("--out-suffix", default="", help="appended to the output suffix, e.g. _wide")
    args = ap.parse_args()
    if args.theta_obs is not None:
        THETA_OBS[:] = args.theta_obs
    if args.alpha_high is not None:
        ah, suffix = args.alpha_high, "_ah" + f"{args.alpha_high:g}".replace(".", "p") + args.out_suffix
    elif args.from_average_fit:
        ah = json.loads((ROOT / "json" / "fit_sector_average.json").read_text())["cases"]["high"]["alpha_high"]
        suffix = "_sector_average_alpha"
    else:
        return None, ""
    T.set_alpha_high(ah)
    return [float(t) for t in np.round(np.geomspace(*args.t0_range, args.t0_n), 3)], suffix


def main():
    t0_list, suffix = options()
    rows = load_slices()
    e = np.array([r["e"] for r in rows]); sig = np.array([r["sig"] for r in rows])
    print("slices:", [r["z"] for r in rows], " excess amplitudes:", [round(r["amp"], 4) for r in rows])
    chi2_0 = float(np.sum(np.sum(e * e, axis=1) / sig**2))
    c_const, a_const, _ = fit(e, sig, np.ones(len(rows)))
    print(f"no dipole: chi2={chi2_0:.2f} (dof {3 * len(rows)});  constant shape: chi2={c_const:.2f}, amplitude={a_const:.4f}")
    out = {"slices": [{"z": r["z"], "x": r["x"], "excess_amp": r["amp"], "sigma": r["sig"]} for r in rows],
           "chi2_null": chi2_0, "chi2_const": c_const, "amp_const": a_const, "model": {}}
    t_ref = float(json.loads((ROOT / "json" / "t0_summary.json").read_text())["figure_t0"])
    out["reference_t0"] = t_ref
    for t0 in (t0_list or sorted({t_ref, *P["DIPOLE_T0_VALUES"]})):
        tab = T.e_table(t0)
        f = np.array([shape(tab, *r["z"], r["x"]) for r in rows])
        c, a, u = fit(e, sig, np.abs(f))
        pred = a * np.abs(f)
        print(f"t0={t0}: f(1 deg)={np.round(np.abs(f), 5)}  best theta_obs={a:.2f} deg  pred={np.round(pred, 4)}  "
              f"chi2={c:.2f}  (constant {c_const:.2f}; delta={c - c_const:+.2f})"
              + ("" if a <= G.THETA_OBS_MAX_DEG else f"  [theta_obs beyond {G.THETA_OBS_MAX_DEG:g} deg]"))
        out["model"][str(t0)] = {"f_1deg": np.abs(f).tolist(), "theta_obs": a, "pred": pred.tolist(), "chi2": c,
                                 "within_observer_range": bool(a <= G.THETA_OBS_MAX_DEG)}
        if THETA_OBS:
            out["theta_obs_grid"] = list(THETA_OBS)
            out["model"][str(t0)]["f_theta"] = [[abs(shape(tab, *r["z"], r["x"], th)) for r in rows] for th in THETA_OBS]
    (ROOT / "json" / f"quaia_zslice_model{suffix}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
