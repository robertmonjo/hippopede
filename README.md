# Hippopede universe: reproduction scripts

Scripts and data to reproduce the figures and numerical results in:

> R. Monjo, M. Romero, A. E. Sasi,
> *Hippopede universe to model sector-dependent acceleration*,
> in preparation for The European Physical Journal C.

Archived at Zenodo: [10.5281/zenodo.25330327](https://doi.org/10.5281/zenodo.25330327) (all versions).

## Running

```
pip install -r requirements.txt
python scripts/run_all.py
```

downloads the public data, runs every fit, writes the figures of the paper to `figs/` and the JSON outputs to `json/`,
and checks the numbers quoted in the paper. The analyses of the average over the light cone of the
observer, the quasar dipoles and the unbinned supernovae follow with

```
python scripts/run_all.py --extended
```

which needs a many-core machine and several hours; their outputs are included in `figs/` and `json/`. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the data, the script behind each result and the order
of the steps.

## Data

| File | Source | Licence | Generator |
|---|---|---|---|
| `data/cc_compilation/cc_compilation.csv` | 47 cosmic-chronometer H(z) measurements transcribed from the publications listed, with the table or page of each value, in `data/cc_compilation/sources.md` | values from the cited articles | `data/cc_compilation/build_cc_compilation.py` |
| `data/cc_compilation/sources.md` | description of the compilation, its columns and the reason for each exclusion | MIT | written for this package |
| `data/cc_compilation/build_cc_compilation.py` | script that writes `cc_compilation.csv` | MIT | |
| `data/cc_compilation/cc_covariance.csv` | covariance of the 38 independent chronometers, with the stellar-population systematics of Moresco et al. (2020) (`data_MM20.dat`, downloaded by the generator) | derived | `scripts/build_cc_covariance.py` |
| `data/gapp/pantheon_plus_binned_50_gls.csv`, `data/gapp/pantheon_plus_binned_50_gls_cov_d.csv` | 50 redshift bins of the Pantheon+ supernovae (Scolnic et al. 2022; Brout et al. 2022) and their covariance; the catalogue is downloaded by `scripts/download_pantheon_plus.py` | derived from the public Pantheon+ release | `scripts/bin_pantheon_plus.py` |

The Quaia catalogue (Storey-Fisher et al. 2024) and the CatWISE quasar sample (Secrest et al. 2021) are downloaded by
`dipole_zslices/download_quaia.py` and `dipole_zslices/download_catwise.py` and are not redistributed.

## Parameters

`parameters.json` holds every literature value (CMB dipole, CatWISE and radio dipoles, Gaia zero points, observed q0 and transition redshift, and others) and every analysis choice (sample cuts, parameter grids, search intervals, random seeds, Monte Carlo sizes), each with its unit and source. The scripts read it through `scripts/parameters.py`; `dipole_zslices/measure_dipole.py` reads it directly.

## Third-party code

`vendor_gapp/` is a copy of GaPP (Seikel, Clarkson & Smith 2012, JCAP 06, 036), released under the GNU General
Public License v3 or later, as stated in the header of each file. Only the modules used by
`scripts/gapp_reconstruction.py` are included (the MCMC modules are omitted); the code is unchanged.

## Authors

Robert Monjo, Manel Romero, Ardra E. Sasi

## Licence

Code: MIT (see `LICENSE`), except `vendor_gapp/` (GPL-3.0-or-later). Data keep the licences of their sources.
