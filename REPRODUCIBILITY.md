# Reproducibility

Every figure and every number of the paper is produced by the scripts in `scripts/` (and two in
`dipole_zslices/`). The whole analysis runs from scratch, data downloads included, with

```
pip install -r requirements.txt
python scripts/run_all.py
```

`run_all.py` executes the steps below in order, stops at the first failure, and ends with
`scripts/check_paper_numbers.py`, which compares the values quoted in the manuscript with the
outputs. The figures of the paper, and only those, are written to `figs/`; numerical outputs go to `json/` (and
`dipole_zslices/results.json`).

## Data

| File | Content | Obtained by |
|---|---|---|
| `data/cc_compilation/cc_compilation.csv` | 47 cosmic-chronometer measurements, 38 independent (`use_default = 1`), with references, DOIs and the reason for each exclusion | compiled from the publications listed in `data/cc_compilation/sources.md` |
| `data/cc_compilation/data_MM20.dat` | stellar-population systematics of Moresco et al. (2020) | `scripts/build_cc_covariance.py` (download) |
| `data/cc_compilation/cc_covariance.csv` | covariance of the 38 chronometers | `scripts/build_cc_covariance.py` |
| `data/pantheon_plus/` | Pantheon+ catalogue and STAT+SYS covariance (Scolnic et al. 2022; Brout et al. 2022) | `scripts/download_pantheon_plus.py` |
| `data/gapp/pantheon_plus_binned_50_gls.csv`, `..._gls_cov_d.csv` | 50 bins of Pantheon+ and their covariance | `scripts/bin_pantheon_plus.py` |
| `dipole_zslices/data/` | Quaia catalogue and selection function (Storey-Fisher et al. 2024), about 270 MB | `dipole_zslices/download_quaia.py` |
| `vendor_gapp/` | GaPP code (Seikel, Clarkson & Smith 2012) | bundled |

## Results and the scripts that produce them

| Result in the paper | Script | Output |
|---|---|---|
| Table 1, chronometer covariance (Sect. 2) | `build_cc_covariance.py` | `data/cc_compilation/cc_covariance.csv` |
| GaPP reconstruction (Sect. 2; Fig. 2) | `gapp_reconstruction.py` | `json/gapp_reconstruction_compilation_gls_cc.json` |
| alpha_high fitted to the axial sector (Sects. 4.1, 4.2) | `fit_alpha_high.py` | `json/fit_alpha_high.json` |
| Table 1 (the chronometers used by the likelihood) | `table_chronometers.py` | `tables/chronometers.tex` |
| Double-precision evaluation at high redshift (Appendix G) | `verify_high_z.py` | `json/verify_high_z.json` |
| Fig. 1 | `hippopede_growth_3d.py` | `figs/hippopede_growth_3d.png` |
| Reference point: minimum of the light-cone average fitted to the chronometers, the unbinned supernovae and the CatWISE amplitude (Sect. 4.5), used by every row below | `reference_point.py` | `json/reference_point.json` |
| Fits of flat LCDM, the hyperconical history with constant and running index, the unprojected sectors at the reference t0 and with t0 free, and the light-cone average at the reference t0 for several observer sectors with alpha_high fitted per sector (Sect. 4.2) | `HIPPOPEDE_THETA_MAX_DEG=90 fit_cc_pantheon.py` | `json/fit_cc_pantheon.json` |
| Table 2 | `table_fit_cc_pantheon.py` | `tables/fit_cc_pantheon.tex` |
| q0, z_t and spread of E at the reference point, sector of a source for the axis observer (Sect. 4.1) | `sector_kinematics.py` | `json/sector_kinematics.json` |
| z_t with the index fitted to the axial sector, at the reference t0 (Sect. 4.1) | `sector_kinematics.py --axial-alpha` | `json/sector_kinematics_axial_alpha.json` |
| Redshift reach of the sectors, z_h (Sects. 3.2, 4.3; Appendix G) | `sector_reach.py` | `json/sector_reach.json` |
| Fig. 2 | `plot_hippopede_qz_double_panel_with_gapp.py` | `figs/hippopede_qz_double_panel_with_gapp.(png, pdf)` |
| Direction dependence with unbinned Pantheon+, spread of mu (Sect. 4.3) | `pantheon_offaxis_direction.py` | `json/pantheon_offaxis_direction.json` |
| Count dipole and the CatWISE excess, theta_obs(t0) (Sect. 4.4) | `quasar_dipole_fit.py` | `json/quasar_dipole_fit.json` |
| Distance asymmetry, H0 and q0 anisotropy, CatWISE configuration (Sect. 4.4) | `directional_anomalies.py` | `json/directional_anomalies.json` |
| Quaia dipole, full sample and redshift slices (Sect. 4.4; Appendix I) | `dipole_zslices/measure_dipole.py` | `dipole_zslices/results.json` |
| Model shape against the Quaia slices (Sect. 4.4) | `quaia_zslice_model.py` | `json/quaia_zslice_model.json` |
| Effective q0 dipole and axis crossing (Sect. 4.4) | `local_environment.py` | `json/local_environment.json` |
| Every number quoted in the paper | `check_paper_numbers.py` | printed report |

## Light-cone average, dipoles and unbinned supernovae

These analyses use the average over the light-cone ball of the observer (reading (ii) of the
statistical analysis, Sects. 4.4 and 4.5) and are run with `python scripts/run_all.py --extended`,
which computes them before the steps at the reference point. They are computationally heavy: the grids
of the overview steps take of the order of an hour on 28 cores. Without `--extended`, the reference point
is read from `json/ball_zoom_unbinned_wide.json` as distributed.

| Result | Script | Output |
|---|---|---|
| Direction dependence of the chronometers about the CatWISE axis, and the model prediction (Sect. 4.4) | `cc_direction_dependence.py` | `json/cc_direction_dependence.json` |
| Count dipoles at alpha_high = 0.30, ..., 0.44 for 1 <= t0 <= 10 (input of the next steps) | `quasar_dipole_fit.py --alpha-high A --t0-range 1 10 --t0-n 30`, `quaia_zslice_model.py --alpha-high A --t0-range 1 10 --t0-n 30` | `json/quasar_dipole_fit_ah<A>.json`, `json/quaia_zslice_model_ah<A>.json` |
| Pantheon+ with the axis fixed by the CatWISE excess, random-axis calibration (Sect. 4.4) | `pantheon_catwise_axis.py` | `json/pantheon_catwise_axis.json` |
| Landscape of the light-cone average with binned supernovae, joint fit with the dipoles; the CatWISE curve theta_obs(t0) used by `pantheon_catwise_axis.py` | `plot_light_cone_landscape.py --t0-range 1 10 --nt 80 --theta-max 45 --theta-step=0.25 --alpha-range 0.27 0.47 --tag joint_wide --dipole-alphas 0.30 0.32 0.34 0.36 0.38 0.40 0.42 0.44 --no-figure` | `json/light_cone_landscape_joint_wide.json` |
| Joint fit with the unbinned supernovae, isotropic and directional, with CatWISE, free-axis check | `fit_ball_unbinned.py` | `json/fit_ball_unbinned.json` |
| Finer map near the minima, 1.4 <= t0 <= 4 and theta_obs <= 20 deg (CC + SN and CC + SN + CatWISE minima of Sect. 4.5; the latter is the reference point) | `plot_ball_zoom_unbinned.py --t0-range 1.4 4.0 --nt 60 --theta-max 20 --theta-step=0.05 --tag _wide --best-all-json refine_overview_minimum.json --no-figure` (after the overview steps below) | `json/ball_zoom_unbinned_wide.json` |
| Count dipoles at alpha_high = 0.30, ..., 0.70 for 1 <= t0 <= 20 and theta_obs <= 45 deg, whole lobe tabulated (input of the next step; the Quaia slices are computed at each theta_obs) | `HIPPOPEDE_THETA_MAX_DEG=90 quasar_dipole_fit.py --alpha-high A --t0-range 1 20 --t0-n 40 --theta-obs 0 0.5 1 2 3 5 7 10 12.5 15 ... 45 --out-suffix _wide`, the same with `quaia_zslice_model.py` | `json/quasar_dipole_fit_ah<A>_wide.json`, `json/quaia_zslice_model_ah<A>_wide.json` |
| Map of the light-cone average (Sect. 4.5, Fig. 3), 1.4 <= t0 <= 20 and theta_obs <= 45 deg, sectors up to 90 deg limited only by their reach; region where alpha_high is at an end of its allowed range hatched | `HIPPOPEDE_THETA_MAX_DEG=90 plot_ball_zoom_unbinned.py --t0-range 1.4 20 --nt 40 --theta-nodes 0 0.25 0.5 1 1.5 2 2.5 3 4 5 ... 45 --alpha-range 0.29 0.71 --display-theta-step=0.05 --nt-fine 1100 --alpha-levels 0.35 0.40 0.45 --hatch-unresolved --dipole-alphas 0.30 0.32 ... 0.70 --dipole-suffix _wide --tag _overview --no-figure`; after the two rows below, the figure of the paper is drawn with `--reuse --best-all-json refine_overview_minimum.json --markers-json ball_zoom_unbinned_wide.json --no-title --plot-t0-max 10 --no-quaia` (the joint region is that of CC + SN + CatWISE; Quaia is not in the joint fit) | `json/ball_zoom_unbinned_overview.json`, `figs/hippopede_ball_zoom_unbinned_overview.png` |
| Profile along t0 of the CC + SN + CatWISE + Quaia chi2 and its continuous minimum (Nelder-Mead, CC + SN recomputed at each point) | `HIPPOPEDE_THETA_MAX_DEG=90 refine_overview_minimum.py` | `json/refine_overview_minimum.json` |
| Joint chi2 of CC + SN + CatWISE + Quaia for LCDM, the hyperconical model, LCDM with a phenomenological dipole (one common amplitude, or one for CatWISE and one for Quaia) and the light-cone ball | `compare_dipole_models.py` | `json/compare_dipole_models.json` |
| Blind prediction of the quasar dipoles by the light-cone ball fitted to CC + SN only (predictive distribution of the CatWISE amplitude, predictive likelihood against LCDM and LCDM with an ad hoc amplitude) | `HIPPOPEDE_THETA_MAX_DEG=90 predict_dipole_from_ccsn.py` | `json/predict_dipole_from_ccsn.json` |
| CatWISE chi2 against theta_obs with CC + SN (Fig. 4) | `HIPPOPEDE_THETA_MAX_DEG=90 dipole_chi2_vs_theta.py --continuous --no-quaia` | `json/dipole_chi2_vs_theta_continuous_noquaia.json`, `figs/hippopede_dipole_chi2_vs_theta_noquaia.png` |
| Light-cone average with equal weights and with the light weights of the sectors, W = 1 - zeta and W = 1 - sqrt(zeta) (Table 3): minima on the axis, of CC + SN, of CC + SN + CatWISE for each sign of the model dipole, and with the amplitudes of the Quaia slices added; radio, D(z) and Quaia amplitude and vector chi2 | `HIPPOPEDE_THETA_MAX_DEG=90 light_weight_comparison.py --weight equal|linear|sqrt`, then `light_weight_comparison.py --table` (the weight is set inside the script through `HIPPOPEDE_LIGHT_WEIGHT`, read by `sector_geometry.py`) | `json/light_weight_comparison_<weight>.json`, `json/light_weight_comparison.json`, `tables/light_weight_comparison.tex` |
| Kinematic alternative within flat LCDM: extra observer velocity relative to the sources fixed by the CatWISE excess; predicted radio/CatWISE ratios (NVSS, RACS-low) and Quaia slices | `kinematic_observer_dipole.py` | `json/kinematic_observer_dipole.json` |

The map is computed on the grid given by the options; the figure interpolates the chi2 of the chronometers
and supernovae and the fitted alpha_high with monotone piecewise-cubic (PCHIP) interpolation (in ln t0 and in
theta_obs relative to the largest allowed theta_obs at each t0) onto a finer display grid. The CatWISE and Quaia
chi2 are formed at every point of that grid from the dipole amplitudes of the runs, interpolated in the same way
and in alpha_high, and the bands and the summary region are evaluated there. The minimum with the Quaia slices
comes from the continuous fit of `refine_overview_minimum.py` (`--best-all-json`). With irregular theta_obs nodes the largest
allowed theta_obs at each (alpha_high, t0) is located by bisection, so the edge does not depend on the node
spacing. The sector tables of the paper stop at THETA_MAX_DEG = 70 deg (sector_geometry.py); the environment
variable HIPPOPEDE_THETA_MAX_DEG replaces it, and `run_all.py` sets it to 90 for the overview steps.
`check_paper_numbers.py` covers the
numbers of Sects. 4.4 and 4.5.

## Modules

`sector_geometry.py` (sector of a source, volume weight of a sector, the limits
THETA_MAX_DEG = 70 deg and THETA_OBS_MAX_DEG = 35 deg), `hippopede_model.py` (centred sector
histories and their projection), `projected_hyperconical.py` (distorted projection with running
index, stable to z ~ 1e10), `data_loaders.py` and `likelihood.py` (data and chi-square with full
covariances), `light_cone_ball.py` (average over the light-cone ball of an observer, Sects. 4.2 to 4.5)
and `reference_point.py` (the reference point read by the scripts at fixed t0).
