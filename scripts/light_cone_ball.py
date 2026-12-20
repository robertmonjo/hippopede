"""Average over the light cone of an observer in the sector theta_obs (reading (iv) of the paper, Sect. 2).

The observer sits in the sector theta_obs.  At redshift z the contributing points of the lobe are those within
angular distance rho <= rhat(z) of the observer, in every direction psi, weighted by their volume on the unit
3-sphere, sin^2(rho) d rho d(cos psi).  A point at (rho, psi) lies in the sector theta given by
    cos 2 theta = cos 2 theta_obs cos rho + sin 2 theta_obs sin rho cos psi
(sector_geometry.py).  Each point carries the projected history of its sector (hippopede_model.py), expressed in
the observer's units through H_c,theta(t0)/H_c,theta_obs(t0).  The average gives <E>(z), compared with the
chronometers, and <D_C>(z), compared with the binned supernovae (likelihood.py: H0 and the supernova amplitude are
minimised analytically).  The unbinned supernovae and the dipole data use the same tables through
fit_ball_unbinned.py.

model(ah, t0, theta_obs) returns the sectors that contribute, their weights and the averages on the grid ZW;
chi2(ah, t0, theta_obs) is the chi-square of the chronometers and binned supernovae.  chi2_at evaluates the same
chi-square, with equal weights, with the weights computed only at the redshifts of the data, which keeps large grids
of theta_obs in memory; it agrees with chi2 to the interpolation error of <E> and <D_C> on ZW.  The sector tables and weights are
cached by (alpha_high, t0) and (alpha_high, theta_obs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import hippopede_model as HM  # noqa: E402
import likelihood as L  # noqa: E402
import projected_hyperconical as PH  # noqa: E402
import sector_geometry as G  # noqa: E402

# redshift grid of the averages, from z = 0 (as required by D_C) to the highest data redshift, 1.97
Z_TOP = float(np.ceil(max(L.CC[0].max(), L.Z_SN.max()) * 100) / 100)
ZW = np.linspace(0.0, Z_TOP, 4001)
# sectors computed directly every 0.05 deg up to the cut of the analysis, G.THETA_MAX_DEG (70 deg, or 90 deg,
# the whole lobe, with HIPPOPEDE_THETA_MAX_DEG=90).  The ball reaches theta_obs + rhat(z)/2; a ball that needs
# sectors beyond the cut, or a sector that does not reach the redshift, is not evaluated (chi2 = inf).
THETA_STEP_DEG, THETA_TOP_DEG = 0.05, G.THETA_MAX_DEG
THETA = np.round(np.arange(THETA_STEP_DEG / 2, THETA_TOP_DEG, THETA_STEP_DEG), 4)
STEP = THETA[1] - THETA[0]
U, WU = np.polynomial.legendre.leggauss(24)      # radial nodes on [0, 1] after rescaling
C, WC = np.polynomial.legendre.leggauss(32)      # cos psi nodes

_W_CACHE, _T_CACHE, _M_CACHE = {}, {}, {}


def weights(ah, theta_obs):
    """w[theta, z] (cached by alpha_high and theta_obs)."""
    key = (round(float(ah), 10), round(float(theta_obs), 10))
    if key not in _W_CACHE:
        _W_CACHE[key] = _weights_at(ah, theta_obs, ZW)
    return _W_CACHE[key]


def sector_table(ah, t0):
    """E_theta (units of the axial present rate), q_theta and D_C,theta on ZW for every sector of THETA,
    cached by alpha_high and t0."""
    key = (round(float(ah), 10), round(float(t0), 10))
    if key not in _T_CACHE:
        h_ax = HM.h0_sector(0.0, t0)
        E = np.empty((len(THETA), len(ZW)))
        Q = np.empty_like(E)
        for i, a in enumerate(THETA):
            e, q = HM.projected_sector(a, t0, ah, PH.ALPHA_LOW)
            E[i] = np.interp(ZW, HM.Z_WORK, e, left=np.nan, right=np.nan) * HM.h0_sector(np.radians(a), t0) / h_ax
            Q[i] = np.interp(ZW, HM.Z_WORK, q, left=np.nan, right=np.nan)
        HM._HIST_CACHE.clear()  # one history per sector and t0: do not keep them all
        inv = 1.0 / E
        DC = np.concatenate([np.zeros((len(THETA), 1)), np.cumsum(0.5 * (inv[:, 1:] + inv[:, :-1]) * np.diff(ZW), axis=1)], axis=1)
        _T_CACHE.clear()
        _T_CACHE[key] = (E, Q, DC)
    return _T_CACHE[key]


def _weights_at(ah, theta_obs, z):
    """w[theta, z]: volume of the ball rho <= rhat(z) around the observer falling in each sector, at the redshifts z."""
    run = lambda x: PH.alpha_sqrt(x, PH.ALPHA_LOW, ah)
    rhat = PH.rhat_of_z(np.asarray(z), run)
    w = np.zeros((len(THETA), len(z)))
    for j, R in enumerate(rhat):
        rho = 0.5 * R * (U + 1.0)
        wr = 0.5 * R * WU * np.sin(rho) ** 2
        th = G.source_sector_deg(theta_obs, rho[:, None], C[None, :])
        ww = (wr[:, None] * WC[None, :]).ravel()
        if th.max() > THETA_TOP_DEG:  # the ball leaves the tabulated sectors
            w[:, j] = np.nan
            continue
        # linear (cloud-in-cell) assignment to the two neighbouring tabulated sectors, so that the
        # weights change smoothly with theta_obs
        f = np.clip((th.ravel() - THETA[0]) / STEP, 0.0, len(THETA) - 1.000001)
        k = f.astype(int)
        frac = f - k
        np.add.at(w[:, j], k, ww * (1.0 - frac))
        np.add.at(w[:, j], k + 1, ww * frac)
        if w[:, j].sum() <= 0:  # z = 0: the observer's own sector
            w[int(np.clip(round((theta_obs - THETA[0]) / STEP), 0, len(THETA) - 1)), j] = 1.0
    return w / w.sum(axis=0)


def model(ah, t0, theta_obs):
    """(E, q, w) of the sectors that contribute (rows, E in the observer's units) and the averages <E>, <D_C> on ZW,
    or None if the ball needs a sector beyond the cut or one that does not reach the redshift."""
    key = (round(float(ah), 10), round(float(t0), 10), round(float(theta_obs), 10))
    if key not in _M_CACHE:
        if len(_M_CACHE) > 4:
            _M_CACHE.clear()
        _M_CACHE[key] = _model(ah, t0, theta_obs)
    return _M_CACHE[key]


def _model(ah, t0, theta_obs):
    E, Q, DC = sector_table(ah, t0)                       # E in units of the axial present rate
    w = weights(ah, theta_obs)
    if not np.all(np.isfinite(w)):
        return None
    fac = HM.h0_sector(0.0, t0) / HM.h0_sector(np.radians(theta_obs), t0)  # to the observer's units
    if G.LIGHT_WEIGHT:
        # light weight of every sector (sector_geometry.light_weight); theta_max(z) is the largest sector that
        # reaches z, and the sectors that do not reach z drop out of the average at that z
        reach = np.isfinite(E) & (E > 0)
        tmax = np.array([THETA[reach[:, j]].max() if reach[:, j].any() else np.nan for j in range(len(ZW))])
        w = w * G.light_weight(THETA[:, None], theta_obs, tmax[None, :]) * reach
        s = w.sum(axis=0)
        if np.any(s <= 0):
            return None
        w = w / s
        used = w.sum(axis=1) > 0
        E, Q, DC, w = E[used], Q[used], DC[used], w[used]
        on = w > 0
        E, Q, DC = np.where(on, E, 1.0), np.where(on, Q, 0.0), np.where(on, DC, 0.0)   # unused entries
        return E * fac, Q, w, fac * (w * E).sum(0), (w * DC).sum(0) / fac
    used = w.sum(axis=1) > 0
    E, Q, DC, w = E[used], Q[used], DC[used], w[used]
    if not np.all(np.isfinite(E)) or np.any(E <= 0):
        return None
    return E * fac, Q, w, fac * (w * E).sum(0), (w * DC).sum(0) / fac


def _chi2_from(e_cc, dc_sn):
    """Chronometers and binned supernovae for <E> at the chronometer redshifts and <D_C> at the supernova bins."""
    _, hc, _ = L.CC
    h0 = (e_cc @ L.CINV_CC @ hc) / (e_cc @ L.CINV_CC @ e_cc)
    r = hc - h0 * e_cc
    amp = (dc_sn @ L.CINV_SN @ L.D_SN) / (dc_sn @ L.CINV_SN @ dc_sn)
    s = L.D_SN - amp * dc_sn
    return float(r @ L.CINV_CC @ r), float(s @ L.CINV_SN @ s), float(h0)


def chi2_parts(ah, t0, theta_obs):
    """(chi2_CC, chi2_SN, H0) of the average over the light cone, or None where the model is not defined."""
    m = model(ah, t0, theta_obs)
    if m is None:
        return None
    _, _, _, e_bar, dc_bar = m
    return _chi2_from(np.interp(L.CC[0], ZW, e_bar), np.interp(L.Z_SN, ZW, dc_bar))


def chi2_lcdm(omega_m):
    """Chronometers and binned supernovae for flat LCDM, the reference of the Delta chi2 of the light-cone fits."""
    return float(sum(L.total(L.e_lcdm(omega_m))[:2]))


def chi2(ah, t0, theta_obs):
    p = chi2_parts(ah, t0, theta_obs)
    return np.inf if p is None else p[0] + p[1]


# Evaluation only at the redshifts the likelihood uses (chronometers, supernova bins and the top of ZW, which fixes
# the sectors the ball reaches).
Z_EVAL, _INV = np.unique(np.concatenate([L.CC[0], L.Z_SN, [ZW[-1]]]), return_inverse=True)
_I_CC = _INV[:len(L.CC[0])]
_I_SN = _INV[len(L.CC[0]):len(L.CC[0]) + len(L.Z_SN)]
_WE_CACHE, _TE_CACHE = {}, {}


def _eval_weights(ah, theta_obs):
    key = (round(float(ah), 10), round(float(theta_obs), 10))
    if key not in _WE_CACHE:
        w = _weights_at(ah, theta_obs, Z_EVAL)
        if not np.all(np.isfinite(w)):
            _WE_CACHE[key] = None
        else:
            used = np.where(w.sum(axis=1) > 0)[0]
            _WE_CACHE[key] = (used, w[used])
    return _WE_CACHE[key]


def _eval_table(ah, t0):
    """E, q, D_C of every sector at Z_EVAL, plus whether each sector is defined on all of ZW."""
    key = (round(float(ah), 10), round(float(t0), 10))
    if key not in _TE_CACHE:
        E, Q, DC = sector_table(ah, t0)
        good = np.all(np.isfinite(E), axis=1) & np.all(E > 0, axis=1)
        tab = [np.array([np.interp(Z_EVAL, ZW, row) for row in X]) for X in (E, Q, DC)]
        _TE_CACHE.clear()
        _TE_CACHE[key] = (*tab, good)
    return _TE_CACHE[key]


def chi2_at(ah, t0, theta_obs):
    E, _, DC, good = _eval_table(ah, t0)
    ew = _eval_weights(ah, theta_obs)
    if ew is None:
        return np.inf
    used, w = ew
    if not np.all(good[used]):
        return np.inf
    fac = HM.h0_sector(0.0, t0) / HM.h0_sector(np.radians(theta_obs), t0)
    e_bar, dc_bar = fac * (w * E[used]).sum(0), (w * DC[used]).sum(0) / fac
    c_cc, c_sn, _ = _chi2_from(e_bar[_I_CC], dc_bar[_I_SN])
    return c_cc + c_sn
