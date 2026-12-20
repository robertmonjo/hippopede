"""(t0, theta_obs) map of the light-cone ball model with the unbinned Pantheon+ supernovae.

At every (t0, theta_obs) of a fine grid the chi2 of the chronometers and the 1579 unbinned supernovae
(fit_ball_unbinned.Point: ball average modulated along each line of sight, axis opposite to the CatWISE
excess) is profiled over alpha_high (parabola through the lowest of A_GRID and its neighbours).
Colour: that chi2 relative to flat LCDM with the same data.  Green: CatWISE amplitude chi2 <= 1 at the
same alpha_high (band) and its best theta_obs (line).  Orange: theta_obs that minimises the chi2 of the
Quaia slice amplitudes.  Light green: CC + SN + CatWISE, minimum and 68/95% regions (Delta = 2.30, 6.18).
Red dashed: alpha_high of the profile (--alpha-levels); --highlight-alpha is drawn solid and thicker.
Default window t0 1.4-2.2, theta_obs 0-3 deg; --t0-range, --nt, --theta-max, --theta-step (or an irregular
--theta-nodes), --alpha-range and --tag change it.  At each (alpha_high, t0) the largest feasible theta_obs
(every sector of the ball tabulated, sector_geometry.THETA_MAX_DEG, and reaching the redshift) is located
by bisection between the computed nodes; the overview map is run with HIPPOPEDE_THETA_MAX_DEG=90.  The figure is drawn
on a regular grid (--display-theta-step, --nt-fine) by monotone piecewise-cubic (PCHIP) interpolation in
(theta_obs / theta_max(t0), ln t0); the CatWISE and Quaia chi2 are formed at every point of that grid from the
interpolated dipole amplitudes.  --best-all-json takes the minimum with the Quaia slices from
refine_overview_minimum.py.  --dipole-alphas and --dipole-suffix select the dipole runs (quasar_dipole_fit.py and
quaia_zslice_model.py with --out-suffix); Quaia runs made with --theta-obs are used without the linear
approximation.  Writes json/ball_zoom_unbinned<tag>.json and figs/hippopede_ball_zoom_unbinned<tag>.(png|pdf).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import fit_ball_unbinned as F  # noqa: E402
import light_cone_ball as OB  # noqa: E402

FIG = ROOT / "figs"
JSON = ROOT / "json"   # numerical outputs; figs/ holds the figures of the paper
GREEN = "#1a9641"   # CatWISE: neither of the colours of the chi2 scale
LIGHT = "#7CFC7C"   # CC + SN + CatWISE region
QUAIA = "#F2A900"   # Quaia line (yellow-orange) and band (yellow)
QUAIA_BAND = "#FFE14D"
A_GRID = np.round(np.arange(0.29, 0.4101, 0.01), 3)
T_GRID = np.round(np.geomspace(1.4, 2.2, 33), 4)
TH_GRID = np.round(np.arange(0.0, 3.0001, 0.1), 2)


def set_grids(t_range, nt, theta_nodes, alpha_range=(0.29, 0.41), dipoles=None):
    global T_GRID, TH_GRID, A_GRID
    T_GRID = np.round(np.geomspace(t_range[0], t_range[1], nt), 4)
    TH_GRID = np.round(np.asarray(theta_nodes, float), 3)
    A_GRID = np.round(np.arange(alpha_range[0], alpha_range[1] + 1e-4, 0.01), 3)
    if dipoles:
        F.set_dipole_runs(*dipoles)


def task(args):
    ah, t0 = args
    p = F.Point(ah, t0)
    n_ax = F.axis_opposite_catwise()

    def c_at(th):
        v = sum(p.chi2(th, n_ax))
        OB._W_CACHE.clear(); OB._M_CACHE.clear()   # weights are not reused across theta_obs (45 MB each)
        return v

    c = [c_at(th) for th in TH_GRID]
    # largest feasible theta_obs: bisection between the last finite node and the next one
    fin = np.isfinite(c)
    if not fin.any():
        edge = np.nan
    elif fin.all():
        edge = float(TH_GRID[-1])
    else:
        k = int(np.where(fin)[0].max())
        lo, hi = float(TH_GRID[k]), float(TH_GRID[min(k + 1, len(TH_GRID) - 1)])
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.isfinite(c_at(mid)) else (lo, mid)
        edge = lo
    OB._T_CACHE.clear(); OB._W_CACHE.clear(); OB._M_CACHE.clear()
    return ah, t0, c, edge


def profile(C):
    """min over alpha_high of C[alpha, theta, t0] (parabola) and the alpha_high there."""
    na, nth, nt = C.shape
    P, A = np.full((nth, nt), np.nan), np.full((nth, nt), np.nan)
    for i in range(nth):
        for j in range(nt):
            c = C[:, i, j]
            if not np.isfinite(c).any():
                continue
            k = int(np.nanargmin(c))
            a, v = A_GRID[k], c[k]
            if 0 < k < na - 1 and np.isfinite(c[k - 1]) and np.isfinite(c[k + 1]):
                d2 = c[k - 1] - 2 * c[k] + c[k + 1]
                if d2 > 0:
                    x = 0.5 * (c[k - 1] - c[k + 1]) / d2
                    a, v = A_GRID[k] + x * (A_GRID[1] - A_GRID[0]), c[k] - 0.25 * (c[k - 1] - c[k + 1]) * x
            P[i, j], A[i, j] = v, a
    return P, A


def on_alpha_edge(C):
    """1 where the lowest chi2 over alpha_high is at an end of its feasible range (an end of A_GRID, or the
    largest alpha_high whose sectors stay within the 70 deg cut): alpha_high is not resolved there; 0 elsewhere."""
    fin = np.isfinite(C)
    k = np.argmin(np.where(fin, C, np.inf), axis=0)
    first = np.argmax(fin, axis=0)
    last = len(A_GRID) - 1 - np.argmax(fin[::-1], axis=0)
    return np.where(fin.any(axis=0), ((k == first) | (k == last)).astype(float), np.nan)


_QZ = None


def _quaia_runs():
    """f_k(t0) of the three Quaia slices for every dipole run, and the measured amplitudes."""
    global _QZ
    if _QZ is None:
        _QZ = {}
        for a in F.DIPOLE_ALPHAS:
            qz = json.loads((JSON / ("quaia_zslice_model_ah" + f"{a:g}".replace(".", "p") + F.DIPOLE_SUFFIX + ".json")).read_text())
            amp = np.array([x["excess_amp"] for x in qz["slices"]])
            sig = np.array([x["sigma"] for x in qz["slices"]])
            tq = sorted((float(k), v) for k, v in qz["model"].items())
            lt = np.log([x[0] for x in tq])
            if "theta_obs_grid" in qz:   # |D_i| at each theta_obs: [t0, theta, slice]
                _QZ[a] = (lt, np.array([x[1]["f_theta"] for x in tq], float), amp, sig, np.array(qz["theta_obs_grid"], float))
            else:                        # f_i at 1 deg, linear in theta_obs: [t0, slice]
                _QZ[a] = (lt, np.array([x[1]["f_1deg"] for x in tq], float), amp, sig, None)
    return _QZ


def quaia_chi2(ah, t0, theta):
    """chi2 of the three Quaia slice amplitudes for the model amplitude |D_i|(alpha_high, t0, theta_obs),
    interpolated in alpha_high, ln t0 and theta_obs between the dipole runs.  Runs that hold only f_i at
    1 deg use D_i = f_i theta_obs (linear in theta_obs, valid up to 35 deg)."""
    runs = _quaia_runs()
    al = np.array(F.DIPOLE_ALPHAS)
    if not al[0] <= ah <= al[-1]:
        return np.nan
    k = min(int(np.searchsorted(al, ah, side="right")) - 1, len(al) - 2)
    w = (ah - al[k]) / (al[k + 1] - al[k])
    ds = []
    for a in (al[k], al[k + 1]):
        lt, f, amp, sig, g = runs[a]
        if g is None:
            if theta > 35.0:
                return np.nan
            ds.append(np.array([np.interp(np.log(t0), lt, f[:, j], left=np.nan, right=np.nan) for j in range(f.shape[1])]) * theta)
            continue
        x = np.log(t0)
        n = min(int(np.searchsorted(lt, x, side="right")) - 1, len(lt) - 2) if x <= lt[-1] + 1e-12 else len(lt)
        if not 0 <= n < len(lt) - 1:
            return np.nan
        u = (x - lt[n]) / (lt[n + 1] - lt[n])
        row = (1 - u) * f[n] + u * f[n + 1]   # [theta, slice]
        ok = np.isfinite(row).all(axis=1)
        if not ok.any() or theta > g[ok].max():
            return np.nan
        ds.append(np.array([np.interp(theta, g[ok], row[ok, j]) for j in range(row.shape[1])]))
    d = (1 - w) * ds[0] + w * ds[1]
    return float(np.sum(((d - amp) / sig) ** 2))


def pchip(x, y, xq, clamp=False):
    """Monotone piecewise-cubic interpolation of y(x) at xq (linear for two nodes); outside [x0, xn] the
    end values with clamp, NaN otherwise."""
    x, y, xq = np.asarray(x, float), np.asarray(y, float), np.asarray(xq, float)
    m = np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 2:
        return np.full(xq.shape, np.nan)
    xe = np.clip(xq, x[0], x[-1])
    v = np.interp(xe, x, y) if len(x) == 2 else PchipInterpolator(x, y, extrapolate=False)(xe)
    return v if clamp else np.where((xq >= x[0]) & (xq <= x[-1]), v, np.nan)


def _run_fine(lt, f, g, TF, THF):
    """Field f[t0, theta] of one dipole run on the display grid: PCHIP in theta_obs at each t0 of the run,
    then in ln t0 at each theta_obs.  NaN where the run has no value."""
    tmp = np.full((len(lt), len(THF)), np.nan)
    for n in range(len(lt)):
        m = np.isfinite(f[n])
        if m.sum() >= 2:
            tmp[n] = pchip(g[m], f[n, m], THF)
    out = np.full((len(THF), len(TF)), np.nan)
    x = np.log(TF)
    for i in range(len(THF)):
        m = np.isfinite(tmp[:, i])
        if m.sum() >= 2:
            out[i] = pchip(lt[m], tmp[m, i], x)
    return out


def _alpha_mix(fields_by_alpha, Af):
    """sum_k w_k(alpha) field_k with the linear weights of alpha between the dipole runs; NaN outside."""
    al = np.array(F.DIPOLE_ALPHAS)
    acc, bad = np.zeros_like(Af), ~((Af >= al[0]) & (Af <= al[-1]))
    for k, fk in enumerate(fields_by_alpha):
        lo = al[k - 1] if k > 0 else al[k]
        hi = al[k + 1] if k < len(al) - 1 else al[k]
        w = np.zeros_like(Af)
        if k > 0:
            s = (Af >= lo) & (Af <= al[k])
            w[s] = (Af[s] - lo) / (al[k] - lo)
        if k < len(al) - 1:
            s = (Af >= al[k]) & (Af <= hi)
            w[s] = (hi - Af[s]) / (hi - al[k])
        use = w > 0
        bad |= use & ~np.isfinite(fk)
        acc += np.where(use, w * np.nan_to_num(fk), 0.0)
    acc[bad] = np.nan
    return acc


def dipole_chi2_fine(TF, THF, Af):
    """CatWISE and Quaia chi2 on the display grid at alpha_high = Af (the CC + SN profile, interpolated):
    |D| of every dipole run interpolated to each point, mixed in alpha_high, then squared."""
    F.catwise_chi2(F.DIPOLE_ALPHAS[0], 2.0, 1.0)   # loads the CatWISE runs
    cw_runs, q_runs = [], []
    for a in F.DIPOLE_ALPHAS:
        lt, Dabs, g, dgeo, sig = F._DIP[a]
        cw_runs.append(_run_fine(lt, Dabs, g, TF, THF))
        lq, f, amp, qsig, qg = _quaia_runs()[a]
        if qg is None:   # f_i at 1 deg, linear in theta_obs (valid up to 35 deg)
            fs = [np.where(THF[:, None] <= 35.0, THF[:, None] * pchip(lq, f[:, j], np.log(TF))[None, :], np.nan)
                  for j in range(f.shape[1])]
        else:
            fs = [_run_fine(lq, f[:, :, j], qg, TF, THF) for j in range(f.shape[2])]
        q_runs.append(fs)
    cw = ((_alpha_mix(cw_runs, Af) - dgeo) / sig) ** 2
    q = sum(((_alpha_mix([r[j] for r in q_runs], Af) - amp[j]) / qsig[j]) ** 2 for j in range(len(amp)))
    return cw, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--t0-range", nargs=2, type=float, default=(1.4, 2.2))
    ap.add_argument("--nt", type=int, default=33)
    ap.add_argument("--theta-max", type=float, default=3.0)
    ap.add_argument("--theta-step", type=float, default=0.1)
    ap.add_argument("--theta-nodes", nargs="+", type=float, default=None, help="irregular theta_obs nodes [deg]")
    ap.add_argument("--alpha-range", nargs=2, type=float, default=(0.29, 0.41))
    ap.add_argument("--display-theta-step", type=float, default=None, help="default: the computed nodes")
    ap.add_argument("--nt-fine", type=int, default=600, help="t0 values of the display grid (geometric)")
    ap.add_argument("--alpha-levels", nargs="+", type=float, default=(0.32, 0.34, 0.36, 0.38, 0.40))
    ap.add_argument("--highlight-alpha", type=float, default=None)
    ap.add_argument("--hatch-unresolved", action="store_true", help="hatch where alpha_high is at an end of its feasible range")
    ap.add_argument("--no-title", action="store_true", help="no title inside the figure (it goes in the caption)")
    ap.add_argument("--no-quaia", action="store_true", help="joint region of CC + SN + CatWISE only: no Quaia band, line or minimum")
    ap.add_argument("--plot-t0-max", type=float, default=None, help="right edge of the figure (the grid is not cut)")
    ap.add_argument("--markers-json", default=None,
                    help="json file of a finer map (this script, e.g. ball_zoom_unbinned_wide.json) whose CC + SN and "
                         "CC + SN + CatWISE minima replace the ones of this grid in the figure")
    ap.add_argument("--best-all-json", default=None,
                    help="json file (refine_overview_minimum.py) whose continuous minimum with the Quaia slices replaces the "
                         "grid one in the figure; drawn only inside the window")
    ap.add_argument("--dipole-alphas", nargs="+", type=float, default=None)
    ap.add_argument("--dipole-suffix", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-figure", action="store_true", help="write the JSON only; the figure is not saved")
    a = ap.parse_args()
    nodes = a.theta_nodes if a.theta_nodes else np.arange(0.0, a.theta_max + 1e-9, a.theta_step)
    dip = (a.dipole_alphas, a.dipole_suffix) if a.dipole_alphas else None
    grids = (a.t0_range, a.nt, [float(x) for x in nodes], a.alpha_range, dip)
    set_grids(*grids)
    path = JSON / f"ball_zoom_unbinned{a.tag}.json"
    EDGE = None
    if a.reuse and path.exists():
        d = json.loads(path.read_text())
        C, c_l = np.array(d["chi2_raw"], float), d["lcdm_chi2"]
        if d.get("theta_edge") is not None:
            EDGE = np.array(d["theta_edge"], float)
    else:
        _, c_l = F.lcdm_reference()
        C = np.full((len(A_GRID), len(TH_GRID), len(T_GRID)), np.nan)
        EDGE = np.full((len(A_GRID), len(T_GRID)), np.nan)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=set_grids, initargs=grids) as ex:
            for ah, t0, c, e in ex.map(task, [(float(x), float(y)) for x in A_GRID for y in T_GRID]):
                ka, kt = int(np.argmin(np.abs(A_GRID - ah))), int(np.argmin(np.abs(T_GRID - t0)))
                C[ka, :, kt], EDGE[ka, kt] = c, e
                print(f"alpha_high {ah:g} t0 {t0:g} done", flush=True)
    C = np.where(np.isfinite(C), C, np.nan)
    P, A = profile(C)
    # dipoles at every alpha of the grid, then on the profile
    CW = np.full_like(C, np.nan)
    for k, ah in enumerate(A_GRID):
        for i, th in enumerate(TH_GRID):
            for j, t0 in enumerate(T_GRID):
                CW[k, i, j] = F.catwise_chi2(ah, t0, th)
    PJ, AJ = profile(C + CW)
    # all four data sets: CC + SN + CatWISE + Quaia (amplitudes of the three slices), profiled over alpha_high
    QW = np.full_like(C, np.nan)
    for k, ah in enumerate(A_GRID):
        for i, th in enumerate(TH_GRID):
            for j, t0 in enumerate(T_GRID):
                QW[k, i, j] = quaia_chi2(ah, t0, th)
    PQ, AQ = profile(C + CW + QW)
    iq, jq = np.unravel_index(np.nanargmin(PQ), PQ.shape)
    best_all = {"t0": float(T_GRID[jq]), "theta_obs": float(TH_GRID[iq]), "alpha_high": float(AQ[iq, jq]),
                "dchi2_cc_sn": float(np.interp(AQ[iq, jq], A_GRID, C[:, iq, jq]) - c_l),
                "chi2_catwise": F.catwise_chi2(AQ[iq, jq], T_GRID[jq], TH_GRID[iq]),
                "chi2_quaia": quaia_chi2(AQ[iq, jq], T_GRID[jq], TH_GRID[iq])}
    print("CC + SN + CatWISE + Quaia minimum:", best_all, flush=True)
    cw_on_profile = np.array([[F.catwise_chi2(A[i, j], T_GRID[j], TH_GRID[i]) if np.isfinite(A[i, j]) else np.nan
                               for j in range(len(T_GRID))] for i in range(len(TH_GRID))])
    # Quaia on the profile: best theta_obs for each t0 and the 1-sigma band (chi2 within 1 of that minimum)
    QG = np.array([[quaia_chi2(A[i, j], T_GRID[j], TH_GRID[i]) if np.isfinite(A[i, j]) else np.nan
                    for j in range(len(T_GRID))] for i in range(len(TH_GRID))])
    has_q = np.isfinite(QG).any(axis=0)
    qmin = np.where(has_q, np.nanmin(np.where(np.isfinite(QG), QG, np.inf), axis=0), np.nan)
    quaia = np.array([TH_GRID[int(np.nanargmin(QG[:, j]))] if has_q[j] else np.nan for j in range(len(T_GRID))])
    dq = QG - qmin[None, :]
    # summary: every data set within its own 1 sigma (CC + SN: 68% region of its minimum for two parameters)
    in_ccsn = (P - np.nanmin(P)) <= 2.30
    in_cat = cw_on_profile <= 1.0
    in_quaia = dq <= 1.0
    summary = np.where(np.isfinite(P), in_ccsn & in_cat & in_quaia, False)
    summ = None
    if summary.any():
        ii, jjj = np.where(summary)
        summ = {"t0": [float(T_GRID[jjj].min()), float(T_GRID[jjj].max())], "theta_obs": [float(TH_GRID[ii].min()), float(TH_GRID[ii].max())],
                "dchi2_cc_sn_range": [float((P - c_l)[summary].min()), float((P - c_l)[summary].max())],
                "quaia_chi2_range": [float(QG[summary].min()), float(QG[summary].max())]}
    print("summary region (all within 1 sigma):", summ, flush=True)
    i, j = np.unravel_index(np.nanargmin(P), P.shape)
    ij, jj = np.unravel_index(np.nanargmin(PJ), PJ.shape)
    res = {"lcdm_chi2": c_l, "alpha_grid": A_GRID.tolist(), "t0": T_GRID.tolist(), "theta_obs": TH_GRID.tolist(),
           "chi2_raw": np.round(C, 4).tolist(), "theta_edge": None if EDGE is None else np.round(EDGE, 4).tolist(),
           "dipole_alphas": list(F.DIPOLE_ALPHAS), "dipole_suffix": F.DIPOLE_SUFFIX, "alpha_profiled": np.round(A, 5).tolist(), "best_cc_sn": {"t0": float(T_GRID[j]), "theta_obs": float(TH_GRID[i]), "alpha_high": float(A[i, j]), "dchi2": float(P[i, j] - c_l)},
           "best_cc_sn_catwise": {"t0": float(T_GRID[jj]), "theta_obs": float(TH_GRID[ij]), "alpha_high": float(AJ[ij, jj]),
                                  "dchi2_cc_sn": float(P[ij, jj] - c_l), "total_minus_lcdm_cc_sn": float(PJ[ij, jj] - c_l)},
           "summary_all_within_1sigma": summ, "best_cc_sn_catwise_quaia": best_all}
    path.write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k.startswith("best")}, indent=1))

    plt.rcParams.update({"font.size": 11, "mathtext.fontset": "dejavuserif", "font.family": "DejaVu Serif"})
    fig, ax = plt.subplots(figsize=(8.2, 6.0), dpi=180)
    D = P - c_l
    # Display only: the fields are interpolated in ln t0 onto TF, and the edge of the allowed region,
    # the largest theta_obs with a finite chi2 at each computed t0, is interpolated between the columns,
    # so that the white region has a continuous edge instead of one step per column.
    TF = np.geomspace(T_GRID[0], min(T_GRID[-1], a.plot_t0_max or np.inf), a.nt_fine)   # display grid in t0
    THF = TH_GRID if a.display_theta_step is None else np.round(np.arange(0.0, TH_GRID[-1] + 1e-9, a.display_theta_step), 4)
    fin = np.isfinite(P)
    thmax = np.array([TH_GRID[fin[:, c]].max() if fin[:, c].any() else np.nan for c in range(len(T_GRID))])
    if EDGE is not None:   # feasibility edge from the bisection, the largest over alpha_high
        has = np.isfinite(EDGE).any(axis=0)
        thmax = np.where(has, np.nanmax(np.where(np.isfinite(EDGE), EDGE, -np.inf), axis=0), np.nan)
    okc = np.isfinite(thmax)
    thmax_f = np.interp(np.log(TF), np.log(T_GRID[okc]), thmax[okc], left=np.nan)

    U = np.linspace(0.0, 1.0, max(801, len(THF)))

    def fine(Z, fill=None):
        """Interpolation aligned with the edge: at each computed t0 the field is written as a function of
        u = theta_obs / theta_max(t0), interpolated in ln t0 at fixed u, and mapped back to theta_obs.
        Each step is a monotone piecewise-cubic (PCHIP) interpolation, continuous in value and slope."""
        Zu = np.full((len(U), len(T_GRID)), np.nan)
        for c in range(len(T_GRID)):
            m = np.isfinite(Z[:, c])
            if okc[c] and m.sum() >= 2:
                Zu[:, c] = pchip(TH_GRID[m], Z[m, c], U * thmax[c], clamp=True)
        Zuf = np.full((len(U), len(TF)), np.nan)
        for r in range(len(U)):
            m = np.isfinite(Zu[r])
            if m.sum() >= 2:
                Zuf[r] = pchip(np.log(T_GRID[m]), Zu[r, m], np.log(TF))
        out = np.full((len(THF), len(TF)), np.nan)
        for c in range(len(TF)):
            if np.isfinite(thmax_f[c]) and np.isfinite(Zuf[:, c]).sum() >= 2:
                m = np.isfinite(Zuf[:, c])
                out[:, c] = pchip(U[m] * thmax_f[c], Zuf[m, c], THF)
        out[~(THF[:, None] <= thmax_f[None, :])] = np.nan
        return out if fill is None else np.where(np.isfinite(out), out, fill)

    Df = fine(D)
    PPf, TZf = fine(P - np.nanmin(P), 1e9), fine(PJ - np.nanmin(PJ), 1e9)
    # CatWISE and Quaia on the fine grid: the dipole amplitudes of the runs are interpolated to every point
    # (alpha_high of the CC + SN profile there), and the chi2 is formed afterwards, so that the edges of the
    # bands are not the interpolation of a squared quantity between the nodes
    CWf, QGf = dipole_chi2_fine(TF, THF, fine(A))
    outside = ~(THF[:, None] <= thmax_f[None, :])
    CWf[outside], QGf[outside] = np.nan, np.nan
    CWf = np.where(np.isfinite(CWf), CWf, 1e9)
    # Quaia and the summary region on the fine grid: the minimum over theta_obs of the Quaia chi2 is
    # taken at every fine t0, and the extent of the summary region is measured there
    hasf = np.isfinite(QGf).any(axis=0)
    qminf = np.where(hasf, np.nanmin(np.where(np.isfinite(QGf), QGf, np.inf), axis=0), np.nan)
    DQf = QGf - qminf[None, :]
    # best theta_obs of Quaia at each t0; omitted where it lies on the upper edge of the allowed region
    top = np.array([np.where(np.isfinite(QGf[:, c]))[0].max() if hasf[c] else -1 for c in range(len(TF))])
    quaia_f = np.array([THF[int(np.nanargmin(QGf[:, c]))] if hasf[c] and THF[int(np.nanargmin(QGf[:, c]))] < THF[top[c]] - 1.0
                        else np.nan for c in range(len(TF))])
    DQf = np.where(np.isfinite(DQf), DQf, 1e9)
    crit = np.maximum(np.maximum(PPf / 2.30, CWf), DQf)
    inside = (crit <= 1.0) & (not a.no_quaia)
    if a.no_quaia:
        # extent of the joint CC + SN + CatWISE regions (68% and 95%, two parameters) on the display grid
        for name, lev in (("cc_sn_catwise_68", 2.30), ("cc_sn_catwise_95", 6.18)):
            r_in = TZf <= lev
            if r_in.any():
                ii, cc = np.where(r_in)
                res[name] = {"t0": [float(TF[cc].min()), float(TF[cc].max())], "theta_obs": [float(THF[ii].min()), float(THF[ii].max())],
                             "dchi2_cc_sn_range": [float(np.nanmin(np.where(r_in, Df, np.nan))), float(np.nanmax(np.where(r_in, Df, np.nan)))],
                             "grid": "interpolated (display grid)"}
        path.write_text(json.dumps(res))
        print("CC + SN + CatWISE regions:", {k: res[k] for k in ("cc_sn_catwise_68", "cc_sn_catwise_95") if k in res}, flush=True)
    if inside.any():
        ii, cc = np.where(inside)
        res["summary_all_within_1sigma"] = {
            "t0": [float(TF[cc].min()), float(TF[cc].max())], "theta_obs": [float(THF[ii].min()), float(THF[ii].max())],
            "dchi2_cc_sn_range": [float(np.nanmin(np.where(inside, Df, np.nan))), float(np.nanmax(np.where(inside, Df, np.nan)))],
            "quaia_chi2_range": [float(np.nanmin(np.where(inside, QGf, np.nan))), float(np.nanmax(np.where(inside, QGf, np.nan)))],
            "grid": "interpolated (display grid)"}
        path.write_text(json.dumps(res))
        print("summary region on the fine grid:", res["summary_all_within_1sigma"], flush=True)
    # alpha_high for the red contours, interpolated like the other fields; not drawn where the lowest chi2
    # over A_GRID lies at one of its ends (alpha_high not resolved), interpolated as a 0/1 field
    Af = fine(A)
    Ah = Af.copy()   # the highlighted level is drawn also where alpha_high is not resolved (inside the hatching)
    unres = fine(on_alpha_edge(C), 1.0) > 0.5
    Af[unres] = np.nan
    from matplotlib.colors import TwoSlopeNorm
    # colour scale saturated at -1 and +3 (arrows on the bar)
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=3.0)
    pc = ax.pcolormesh(TF, THF, Df, shading="gouraud", cmap="RdBu_r", norm=norm, rasterized=True)
    cb = fig.colorbar(pc, ax=ax, extend="both", shrink=0.85, ticks=[-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3], label=r"$\chi^2-\chi^2_{\Lambda\mathrm{CDM}}$ (38 CC + 1579 SN, unbinned; $\alpha_{\rm high}$ fitted)")
    cb.ax.set_yscale("linear")   # proportional bar: -1..0 takes a quarter of it
    cs = ax.contour(TF, THF, Df, levels=[-1.0, -0.5, 0.0, 0.5, 1.0], colors="k", linewidths=0.6, alpha=0.6)
    ax.clabel(cs, fmt="%+.1f", fontsize=7)
    if not a.no_quaia:
        ax.contourf(TF, THF, DQf, levels=[-1, 1.0], colors=[QUAIA_BAND], alpha=0.35)
    ax.contourf(TF, THF, CWf, levels=[-1, 1.0], colors=[GREEN], alpha=0.30)
    ax.contour(TF, THF, CWf, levels=[1.0], colors=GREEN, linewidths=1.4)
    ax.fill_between([], [], color=GREEN, alpha=0.30, label=r"CatWISE excess within $1\sigma$")
    if not a.no_quaia:
        ok = np.isfinite(quaia_f) & (quaia_f <= THF[-1])
        ax.plot(TF[ok], quaia_f[ok], color=QUAIA, lw=2, ls="--")
        ax.plot([], [], color=QUAIA, lw=2, ls="--", label="Quaia slices: best fit")
        ax.fill_between([], [], color=QUAIA_BAND, alpha=0.5, label=r"Quaia slices within $1\sigma$")
    if a.hatch_unresolved and (unres & np.isfinite(Df)).any():
        # alpha_high at an end of its feasible range: the chi2 there is a constrained minimum
        plt.rcParams["hatch.color"] = "0.35"
        ax.contourf(TF, THF, np.where(np.isfinite(Df), unres.astype(float), np.nan), levels=[0.5, 1.5],
                    colors="none", hatches=["////"])
        ax.fill_between([], [], facecolor="none", edgecolor="0.35", hatch="////", lw=0,
                        label=r"$\alpha_{\rm high}$ at the end of its allowed range")
    ax.contour(TF, THF, PPf, levels=[2.30], colors="#08306b", linewidths=1.2, linestyles=":")
    ax.plot([], [], color="#08306b", lw=1.2, ls=":", label="CC + SN: 68% region")
    if inside.any():
        # outline: the largest of the three normalised criteria equals 1 on the boundary
        ax.contour(TF, THF, crit, levels=[1.0], colors="white", linewidths=4.0)
        ax.contour(TF, THF, crit, levels=[1.0], colors="k", linewidths=2.0)
        ax.plot([], [], color="k", lw=2.0, label=r"all compatible within $1\sigma$")
    # alpha_high fitted to CC + SN at each point (red), inside the range of A_GRID
    levels = [v for v in a.alpha_levels if a.highlight_alpha is None or abs(v - a.highlight_alpha) > 1e-9]
    ca = ax.contour(TF, THF, Af, levels=levels, colors="#c00000", linewidths=0.9, alpha=0.9, linestyles="--")
    ax.clabel(ca, fmt=lambda v: rf"$\alpha_{{\rm high}}={v:.2f}$", fontsize=7, inline_spacing=2)
    ax.plot([], [], color="#c00000", lw=0.9, ls="--", label=r"fitted $\alpha_{\rm high}$")
    if a.highlight_alpha is not None:
        ax.contour(TF, THF, Ah, levels=[a.highlight_alpha], colors="white", linewidths=3.6)
        ch = ax.contour(TF, THF, Ah, levels=[a.highlight_alpha], colors="#c00000", linewidths=2.2)
        ax.clabel(ch, fmt=lambda v: rf"$\alpha_{{\rm high}}={v:.2f}$", fontsize=8, inline_spacing=2)
        ax.plot([], [], color="#c00000", lw=2.2, label=rf"fitted $\alpha_{{\rm high}}={a.highlight_alpha:.2f}$")
    ax.contour(TF, THF, TZf, levels=[2.30, 6.18], colors=LIGHT, linewidths=[1.6, 1.0], linestyles=["-", "--"])
    # a minimum on the edge of the window is not a minimum of the model: it is then named, not drawn
    edge = lambda a, b: a in (0, len(TH_GRID) - 1) or b in (0, len(T_GRID) - 1)
    ax.plot([], [], color=LIGHT, lw=1.6, label="CC + SN + CatWISE: 68% and 95%")
    mk = json.loads((JSON / a.markers_json).read_text()) if a.markers_json else None
    if mk:
        b2 = mk["best_cc_sn_catwise"]
        ax.plot(b2["t0"], b2["theta_obs"], marker="D", color=LIGHT, mec="k", ms=7, ls="none", zorder=8,
                label="CC + SN + CatWISE minimum")
    elif not edge(ij, jj):
        ax.plot(T_GRID[jj], TH_GRID[ij], marker="D", color=LIGHT, mec="k", ms=7, ls="none", zorder=8,
                label="CC + SN + CatWISE minimum")
    if a.no_quaia:
        pass
    elif a.best_all_json:
        cb4 = json.loads((JSON / a.best_all_json).read_text())["continuous_best"]
        if T_GRID[0] <= cb4["t0"] <= T_GRID[-1] and cb4["theta_obs"] <= TH_GRID[-1]:
            ax.plot(cb4["t0"], cb4["theta_obs"], marker="p", color=QUAIA, mec="k", ms=10, ls="none", zorder=9,
                    label="CC + SN + CatWISE + Quaia minimum")
    elif not edge(iq, jq):
        ax.plot(T_GRID[jq], TH_GRID[iq], marker="p", color=QUAIA, mec="k", ms=10, ls="none", zorder=9,
                label="CC + SN + CatWISE + Quaia minimum")
    if mk:
        b1 = mk["best_cc_sn"]
        ax.plot(b1["t0"], b1["theta_obs"], marker="*", color="white", mec="k", ms=13, ls="none", zorder=9,
                label=rf"CC + SN minimum ($\Delta\chi^2={b1['dchi2']:+.2f}$)")
    elif not edge(i, j):
        ax.plot(T_GRID[j], TH_GRID[i], marker="*", color="white", mec="k", ms=13, ls="none", zorder=9,
                label=rf"CC + SN minimum ($\Delta\chi^2={P[i, j] - c_l:+.2f}$)")
    ax.set_xscale("log")
    ticks = (1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5, 4.0) if TF[-1] <= 5 else (1.4, 2, 3, 4, 5, 7, 10, 15, 20)
    ticks = [t for t in ticks if TF[0] - 1e-9 <= t <= TF[-1] + 1e-9]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_xlim(TF[0], TF[-1]); ax.set_ylim(0, TH_GRID[-1])
    ax.set_xlabel(r"Present time $t_0$"); ax.set_ylabel(r"Observer sector $\vartheta_{\rm obs}$ [deg]")
    if not a.no_title:
        ax.set_title("Light-cone ball, unbinned supernovae, axis opposite to the CatWISE excess", fontsize=10)
    # legend in three blocks, lines, areas and points, each ordered by the data combined
    order = ["CC + SN: 68%", "fitted", "CC + SN + CatWISE: 68%", "Quaia slices: best fit", "all compatible",
             "CatWISE excess", "Quaia slices within", r"$\alpha_{\rm high}$ at the end",
             "CC + SN minimum", "CC + SN + CatWISE minimum", "CC + SN + CatWISE + Quaia minimum"]
    handles, labels = ax.get_legend_handles_labels()
    rank = lambda lab: next((n for n, key in enumerate(order) if lab.startswith(key)), len(order))
    blocks = [[], [], []]   # one column per block, below the axes
    for h, lab in sorted(zip(handles, labels), key=lambda hl: rank(hl[1])):
        r = rank(lab)
        blocks[0 if r < 5 else 1 if r < 8 else 2].append((h, lab))
    rows = max(len(b) for b in blocks)
    blank = (plt.Line2D([], [], alpha=0), "")
    cols = [b + [blank] * (rows - len(b)) for b in blocks]
    ax.legend([h for c in cols for h, _ in c], [lab for c in cols for _, lab in c], loc="upper center",
              bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8, framealpha=0.9)
    if not a.no_figure:
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"hippopede_ball_zoom_unbinned{a.tag}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight",
                        facecolor="white")


if __name__ == "__main__":
    main()
