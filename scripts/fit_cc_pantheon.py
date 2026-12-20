"""Table 2: chi-square comparison of expansion histories with CC + binned Pantheon+.

Likelihood: likelihood.py (H0 and the SN amplitude minimised analytically; full SN covariance).  The GaPP band of
Fig. 2 is a reconstruction from these same data and is not fitted.

Models: flat LCDM (Omega_m free); the projected hyperconical history, which is the projected axial sector, with
constant alpha = alpha_low and with the running index alpha(z) (alpha_high from fit_alpha_high.py); the unprojected
sectors as histories of the whole sky, at the t0 of the reference point (reference_point.py) and with t0 free; and
the average over the light cone of an observer (light_cone_ball.py) at the t0 of the reference point, for the
observer sector of the reference point and the sectors TABLE_LIGHT_CONE_THETA_OBS of parameters.json, with
alpha_high fitted to these data for each observer sector within ALPHA_HIGH_BOUNDS.  For the light-cone average the
binned supernovae constrain the average comoving distance of the ball.  Run with HIPPOPEDE_THETA_MAX_DEG=90, as for
the light-cone fit itself, so that the ball can include every sector of the lobe; the largest observer sector at
which the average is defined at the reference t0 (the ball needs only sectors whose histories reach the highest
redshift of the data) is also reported.
Delta AIC = Delta chi2 + 2 Delta k, with k counting H0, the SN amplitude, alpha_high when the projection uses the
fitted running index, Omega_m for LCDM and t0 when free; the light-cone rows count H0, the amplitude, alpha_high,
t0 and theta_obs.
Writes json/fit_cc_pantheon.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import light_cone_ball as LB  # noqa: E402
import likelihood as L  # noqa: E402
import projected_hyperconical as PH  # noqa: E402
import reference_point as R  # noqa: E402
from parameters import P  # noqa: E402

SECTORS = [0, 15, 30, 45, 60]   # unprojected sectors (Sect. 4.2)


def chi2_tot(E_fn):
    return sum(L.total(E_fn)[:2])


def row(name, E_fn, k, extra=None):
    c_cc, c_sn, h0 = L.total(E_fn)
    out = {"model": name, "chi2_cc": c_cc, "chi2_sn": c_sn, "chi2": c_cc + c_sn, "k": k, "H0": h0}
    zmax_data = float(max(L.CC[0].max(), L.Z_SN.max()))
    if not np.isfinite(c_cc + c_sn):
        # the history ends below the highest data redshift; report its reach instead of a chi2
        zz = np.linspace(0.0, zmax_data, 4001)
        e = np.asarray(E_fn(zz), float)
        bad = ~np.isfinite(e) | (e <= 0)
        out.update({"chi2_cc": None, "chi2_sn": None, "chi2": None, "H0": None,
                    "history_ends_at_z": float(zz[np.argmax(bad)]), "highest_data_z": zmax_data})
    out.update(extra or {})
    return out


def best_t0(th, projected):
    grid = np.geomspace(1.0, 60.0, 40)
    c = [chi2_tot(L.e_sector(th, t, projected)) for t in grid]
    i = int(np.nanargmin(c))
    r = minimize_scalar(lambda t: chi2_tot(L.e_sector(th, t, projected)),
                        bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded")
    return float(r.x)


def light_cone_chi2(ah, t0, theta_obs):
    p = LB.chi2_parts(ah, t0, theta_obs)
    return np.inf if p is None else float(p[0] + p[1])


def _chi2_on_thetas(args):
    """chi2 of the light-cone average at one alpha_high for every observer sector of thetas (the sector histories
    depend on alpha_high and t0 only, so they are computed once per call)."""
    ah, t0, thetas = args
    out = []
    for th in thetas:
        out.append(light_cone_chi2(ah, t0, th))
        LB._W_CACHE.clear()   # the weights of one observer sector are not needed again in this call
        LB._M_CACHE.clear()
    return out


def _refine(args):
    """alpha_high that minimises the light-cone chi2 at one observer sector, inside the bracket of the scan."""
    t0, th, lo, hi = args
    r = minimize_scalar(lambda a: light_cone_chi2(a, t0, th), bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    return float(r.x)


def light_cone_rows(t0, thetas, reach_thetas, workers):
    """Rows of the light-cone average at the observer sectors thetas, with alpha_high fitted to these data, and the
    largest sector of reach_thetas at which the average is defined for some alpha_high within ALPHA_HIGH_BOUNDS.
    A scan over ALPHA_HIGH_BOUNDS brackets the minimum, which a bounded search then refines."""
    lo, hi = P["ALPHA_HIGH_BOUNDS"]
    grid = np.arange(lo, hi + 1e-12, P["TABLE_ALPHA_HIGH_STEP"])
    every = list(thetas) + [th for th in reach_thetas if th not in thetas]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        C = np.array(list(ex.map(_chi2_on_thetas, [(a, t0, every) for a in grid])))   # C[alpha, theta]
        brackets = []
        for j, th in enumerate(thetas):
            if not np.isfinite(C[:, j]).any():
                raise ValueError(f"light-cone average not defined at theta_obs = {th} deg, t0 = {t0}")
            i = int(np.argmin(C[:, j]))
            brackets.append((t0, th, grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]))
        alphas = list(ex.map(_refine, brackets))
    defined = [th for j, th in enumerate(every) if th in reach_thetas and np.isfinite(C[:, j]).any()]
    rows = []
    for th, ah in zip(thetas, alphas):
        c_cc, c_sn, h0 = LB.chi2_parts(ah, t0, th)
        inside = LB.THETA[LB.weights(ah, th)[:, -1] > 0]  # sectors in the ball at the highest redshift of the data
        rows.append({"model": f"light cone {th:g}", "chi2_cc": c_cc, "chi2_sn": c_sn, "chi2": c_cc + c_sn, "k": 5,
                     "H0": float(h0), "t0": t0, "theta_obs": th, "alpha_high": ah,
                     "ball_sectors_deg": [float(inside.min()), float(inside.max())]})
    return rows, (max(defined) if defined else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    t0_ref, theta_ref, _ = R.load()
    rows = []
    res = minimize_scalar(lambda om: chi2_tot(L.e_lcdm(om)), bounds=(0.05, 0.8), method="bounded")
    rows.append(row("LCDM", L.e_lcdm(res.x), 3, {"Omega_m": float(res.x)}))
    const = lambda z: PH.E_of_z(np.asarray(z, float), PH.alpha_const(PH.ALPHA_LOW))
    rows.append(row("hyperconical, constant alpha_low", const, 2))
    rows.append(row("hyperconical, alpha(z)", L.e_hyperconical(), 3))
    for th in SECTORS:
        rows.append(row(f"unprojected {th}", L.e_sector(th, t0_ref, False), 2, {"theta": th, "t0": t0_ref}))
        if th > 0:
            t = best_t0(th, False)
            rows.append(row(f"unprojected {th} t0 free", L.e_sector(th, t, False), 3, {"theta": th, "t0": t}))
    thetas = sorted({0.0, float(theta_ref), *map(float, P["TABLE_LIGHT_CONE_THETA_OBS"])})
    reach = list(np.arange(max(thetas), P["TABLE_THETA_OBS_REACH_MAX"] + 1e-9, P["TABLE_THETA_OBS_REACH_STEP"]))
    cones, theta_max = light_cone_rows(t0_ref, thetas, reach, args.workers)
    rows += cones
    ref = rows[0]["chi2"] + 2 * rows[0]["k"]
    for r in rows:
        r["dchi2"] = None if r["chi2"] is None else r["chi2"] - rows[0]["chi2"]
        r["dAIC"] = None if r["chi2"] is None else r["chi2"] + 2 * r["k"] - ref
    out = {"N_CC": len(L.CC[0]), "N_SN_bins": len(L.Z_SN), "reference_t0": t0_ref, "reference_theta_obs": theta_ref,
           "light_cone_theta_obs_max": theta_max, "rows": rows}
    (ROOT / "json" / "fit_cc_pantheon.json").write_text(json.dumps(out, indent=1))
    print(f"N_CC={out['N_CC']}  N_SN={out['N_SN_bins']}  reference t0={t0_ref}  theta_obs={theta_ref}")
    for r in rows:
        ex = {k: round(v, 4) for k, v in r.items() if k in ("Omega_m", "t0", "alpha_high")}
        if r["chi2"] is None:
            print(f"{r['model']:34s} history ends at z = {r['history_ends_at_z']:.3f} < {r['highest_data_z']:.3f} {ex}")
            continue
        print(f"{r['model']:34s} {r['chi2_cc']:8.2f} {r['chi2_sn']:8.2f} {r['chi2']:8.2f} k={r['k']} "
              f"dchi2={r['dchi2']:+8.2f} dAIC={r['dAIC']:+8.2f} H0={r['H0']:6.2f} {ex}")
    print("largest observer sector with a defined light-cone average at the reference t0:", theta_max)


if __name__ == "__main__":
    main()
