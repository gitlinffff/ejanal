# Initial-eccentricity transverse fitting

Run from this directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python fit_transverse_profile_eccen.py
```

The default experiment uses all runs at step 1: 370-500 for days 64.44 and
78.65, 360-500 for day 83.77, and 345-500 for day 131.29. Day 78.65 runs first.
Prior `w_r.csv` files come from the corresponding epoch's `Lam2_0.0005` fit
under `longterm_anal/old_dilate1_LinearChi2_differentSizeRange`.

Useful options:

```sh
python fit_transverse_profile_eccen.py --days 78.65 --bin-counts 5 7 9
python fit_transverse_profile_eccen.py --days 83.77 --lambdas 0.1 1 10 100 1000 --skip-final-images
python fit_transverse_profile_eccen.py --output-dir /absolute/path/to/new_experiment
```

Rerunning overwrites that experiment's fit results. Use a new output directory
to preserve competing experiments. Validated sparse maps are reused when the
initial snapshot, bin edges, epoch snapshots, projection source, image and
sampling settings match. Both fitting and reporting stay within `ejanal`;
reference implementations are in the same repository.

## Model and conventions

Initial eccentricity is calculated by `plot_t0vars_distri.get_T0_vars` from
`data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl`. Positions and
velocities are already in the DSB frame. The gravitational parameter is
`6.6743e-11 * 5.5e11 m^3/s^2`. With `h = cross(r,v)`, the eccentricity vector is
`cross(v,h)/mu - r/|r|`. This is a point-mass osculating orbital label.

For 5, 7, 9 bins, quantiles are calculated separately below and above `e0=1`,
using 2+3, 3+4, and 4+5 bins. Values exactly equal to 1 enter the lower group;
other internal boundaries enter the bin on their right, and the maximum is
included. IDs, boundaries, medians, counts, detailed statistics and histograms
are saved in `initial_eccentricity`. Unknown snapshot IDs raise an error.

The direct profile model is

```text
D_i = sum_s sum_k w_s q_sk B_ski
M_i = D_i + b0 + b1 x_i
L = 0.5 * [sum_i ((M_i - H_i)/sigma_i)^2
           + lambda_size * sum_sk (Delta_size^2 q_sk)^2
           + lambda_e    * sum_sk (Delta_bin^2 q_sk)^2]
```

`B_ski` is the one-dimensional mean of the tail-aligned basis map for one size
and eccentricity bin, using the same valid sampling support as HST. Pixel
histograms and calibration agree with `common.velocity_bin_maps`; a sparse
bilinear averaging operator avoids retaining dense maps per size/bin.
Projection and Fabio radiometry reuse `fit_transverse_spreading.project_snapshot`.
The tail region excludes the nucleus mask, extends to the metadata tail length,
and has a half-width ten times the metadata half-width. No additional PSF or
transverse shift is applied.

All weights are nonnegative. Anchored fits fix `q[:,0]=1`; free fits allow all
`q` to vary. `w_s` remains a fixed reference in both cases. The effective final
weight is `w_r_e = w_s*q_sk`. Both baseline coefficients are fitted without sign
constraints. Second differences use run and bin indices, not physical radius
or eccentricity spacing. There is no power law, monotonicity constraint, or
normalization of the sum of weights.

Baseline columns are projected out with QR before solving nonnegative least
squares. Their coefficients are then recovered. This is the same objective as
the joint bounded linear fit, with a BVLS fallback for problematic systems.

## Exploration and interpretation

Each of the 24 main cases tests linked regularization values
`lambda_size=lambda_e` of 1, 10, 100. Three-fold validation holds out interleaved
12-pixel transverse blocks with a three-pixel guard. The best value per case and
best case per epoch minimize mean held-block standardized squared residuals.
The same folds are used for tuning and ranking; these are correlated-data
diagnostics, not independent predictive confidence intervals. The linked grid
does not exhaust independent regularization pairs.

Profile errors use 300 along-tail block bootstraps and a detector-noise floor.
The block length equals the rounded nucleus-mask radius. Twenty bootstrap
refits assess the selected model's weight sensitivity at fixed regularization.
This does not include model-selection uncertainty.

`chi2` excludes penalties. `weighted_rmse = sqrt(chi2/n_data)`. `rmse` is in
brightness units. The nominal parameter count is `S*(K-1)+2` or `S*K+2`.
`reduced_chi2` is null when that count is at least `n_data`. AIC and BIC use this
nominal count and omit likelihood constants; they are saved for continuity,
not used to rank these regularized, correlated-data fits.

The `q=1` profile uses the already-fitted baseline without another fit. The
original dust-only profile remains in the comparison figure. Core/wing
population fractions describe brightness, not particle or mass fractions.

## Outputs and final images

All results default to `longterm_anal/transverse_profile_eccen` beneath the
workspace root. Each epoch has observation profiles, cached basis profiles,
model comparisons, and a selected-model bootstrap. Each
`eccen_bins_K/{anchored,free}` folder contains:

- `w_r_e.csv`: size, eccentricity boundaries, relative and effective weights,
  initial counts and snapshot counts.
- `fit_summary.json`: metrics and the regularization/validation trials.
- `transverse_profiles.npz`: observation, errors, fitted dust, fitted baseline,
  total model, q=1 references, and low/high-e population contributions.
- `final_image.h5`: `intensity`, `dust_intensity`, `e_le_1_intensity`, and
  `e_gt_1_intensity`, with background, noise and generation settings as attributes.
- Profile, population and image comparison figures. Shared-scale size/e
  heatmaps are in the parent `eccen_bins_K` directory.

The final image is `dust + original_scalar_background + Normal(0,noise_std)`.
It does not extrapolate the fitted one-dimensional residual baseline into 2D.
Seed 42 gives the same noise realization across a given epoch's cases. Negative
noisy values are retained. Every final dust image is reduced independently and
checked against its fitted one-dimensional profile.

Generate report figures and then the PDF (the second command needs ReportLab):

```sh
python report_transverse_profile_eccen.py --figures-only
python report_transverse_profile_eccen.py
```

The report script expects the full default four-epoch, 5/7/9-bin experiment.
Numerical fitting needs NumPy, SciPy, Matplotlib, pandas, astropy and h5py.

Validation:

```sh
python -m unittest test_fit_transverse_profile_eccen test_fit_transverse_profile test_build_noisy_fitted_image -v
python verify_transverse_profile_eccen.py
```

The second command audits all saved cases, including weight tables, q=1
partition invariance, data chi-square, population image sums, and exact replay
of the recorded Gaussian-noise realization. It writes `verification_summary.json`.
