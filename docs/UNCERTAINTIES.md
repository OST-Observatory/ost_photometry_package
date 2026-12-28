# Uncertainties

This page describes how each uncertainty in `ost_photometry` is computed, from
the pixel to the published magnitude, and what was done to check it on real
data. The aim is that every error column is a 1σ uncertainty with a stated
meaning:

- **random:** independent for every measurement;
- **systematic:** shared by all stars of an epoch or a night.

A missing value is NaN, never a silent 0 or 1.

See also [PIPELINE_CONFIG.md](PIPELINE_CONFIG.md) (options) and
[DIAGNOSTICS.md](DIAGNOSTICS.md) (plots and tables).

## Rules

- **Unknown is NaN.**
  - A missing error stays NaN; it is never replaced by 0 or a tiny floor.
  - A missing `AIRMASS` is computed from pointing, time and site (or is NaN);
    it is never 1.0.
- **Bad measurements are flagged, not used.**
  - Saturated, masked or non-positive measurements carry a flag.
  - They are never calibrators or ensemble members.
- **Random and systematic terms stay apart.**
  - Terms common to an epoch (zero point, colour term, extinction, aperture
    correction) are kept apart from the per-star random error, so that light
    curves and colour–magnitude diagrams can use the right part.

## Pixel level (reduction)

`UNCERT` is the per-pixel σ of every reduced frame:
`σ² = gain·S + RN²` in electrons on the bias-free signal, plus the master
frame errors in quadrature.

The read noise is that of the binned pixel: `√(xbin·ybin)` × the native read
noise for digitally binning CMOS.

**Gain and read noise without a known readout mode.** MaxIm DL writes its
own exposure setting (`Fast` / `Normal`) instead of the QHY driver mode.
Then gain and read noise are measured on bias and flat pairs
(`camera_noise_source="auto"`), else taken from the OST measurements
(`data/camera_measurements.json`). The manufacturer curves are not used.
On the QHY600M at GAIN 0 they would give 1.53 e⁻/ADU; measured are
1.31 e⁻/ADU in four data sets from 2022 to 2024. The curves made the photon
noise about 7 % too small relative to the signal. The read noise at bin 3
is not 3× the native value: 8.9 ADU measured, about 13 ADU for a plain sum. Frames in e⁻/s carry `RDNOISE` and
`SATLEVEL` in electrons for the image times `EXPTIME`.

### Master frames and stacks

`reduce.weighted_combine.combine_images` combines frames by mean, weighted
mean, median or sum. It propagates the frames' own `UNCERT` over the values
that survive masking and 5σ clipping:

```
mean:   σ² = Σ w_i² σ_i² / (Σ w_i)²
median: σ² = k(n) · n / (Σ 1/σ_i)²     k = Var(median)/Var(mean): 1.35 (n=3) … π/2
sum:    the mean × n
```

- **Raw bias frames:** they carry no `UNCERT`, so their master gets the
  scatter between frames, `std(ddof=1)/√n`.
- **Flats:** each frame is scaled to median 1, data and σ alike.
- **Science stacks:** every frame is first brought to a common flux level
  and then shifted to the common (weighted mean) sky level; with
  `stack_background="gradient"` (default) also its sky gradient relative
  to the mean frame is subtracted (a smooth polynomial; the σ is unchanged).
  - *Flux level:* `reduce.quality.frame_flux_scales` measures bright,
    unsaturated, isolated stars of the reference frame in every frame
    (aperture 3 × the largest FWHM, the pixels good in both frames, at
    least 97 % of the aperture). The transmission `t_i` is the clipped
    median of the flux ratios, the factor `t̄ / t_i` (`t̄` the weighted
    mean) is passed as `scale`. Header: `TRANSMIN`, `FLXSCMIN` /
    `FLXSCMAX`, `NSCLSTAR`, the factors in `HISTORY`.
  - *Sky level:* otherwise frames from nights with different sky brightness
    are clipped in some pixels and kept in others, and the sky difference
    turns into pixel-to-pixel noise.
  - *Clipping* (`STKCLIP = ccdclip`): a value is rejected when it lies more
    than 5 × `sqrt(σ_i² + (snoise·P)²)` from the median of its pixel, with
    the frame's own σ and `P` the peak of the local star (maximum of the
    mean frame within 2 × the largest FWHM). `snoise` (header `SNOISE`,
    at least 0.1) covers the seeing spread: twice the larger of
    `(FWHM_med/FWHM_min)² − 1` and `1 − (FWHM_med/FWHM_max)²`, divided by
    5. Pixels with fewer than 3 values are not clipped (with two values
    the median lies halfway).
  - *Why it changed:* the clipping against the MAD of the frames, relative
    to each pixel, cut the cores and wings of stars in frames with the best
    or worst seeing. Bright stars came out 0.3–0.5 % too bright (simulated
    5-frame stack with FWHM 3.0–3.9 px), faint stars were unaffected: a
    magnitude-dependent error. With two frames a pixel was either kept or
    lost in both.
- **Why it changed:** the earlier stacks and masters used the scatter
  between frames for every pixel. That gave σ = 0 where one frame covered a
  pixel and was biased low for few frames (0.56 for n = 2). On stars it was
  inflated by seeing changes between frames, and for medians the factor
  π/2 was missing.

Stack headers:
- `MJD_MID` / `DATE-MID` are the weighted mean of the frames' mid times.
- `AIRMASS` is the effective airmass of the averaged flux,
  `X_eff = −2.5/k · log10(Σ w_i 10^(−0.4 k X_i) / Σ w_i)` with the filter's
  typical extinction `k` (`AIRMSEXK`), and `AIRMSMIN` / `AIRMSMAX` give the
  range.
- `FLATCORR = none` (or `partial`) when frames were reduced without a flat.
- `RDNOISE` of a median stack includes `√k(n)`.

### Registration

- **Method:** the *variance* is resampled with a linear kernel, after masked
  pixels got their neighbours' variance, and scaled by the pixel area ratio
  `k` (new/old pixel area): `σ_out = √(k·interp(σ²))`. Aperture sums keep
  their variance, also onto a finer grid.
- **Header keywords:** they follow the same `k`: `SATLEVEL` × k,
  `RDNOISE` × √k, and `PIXAREAR` = k.
- **Flux:** values scale with `k` as well (flux per pixel), also for
  astroalign (`k = 1/s²` of the similarity transform). Within `|k − 1| <
  1e-3` (same binning, noise of the plate solutions) nothing is scaled.
- **Masked pixels** are filled before resampling (and in the aperture sums)
  with the local median, except inside stars: there a Moffat fit to the
  unmasked pixels around the defect fills it (the median misses a masked
  core pixel at FWHM 3 px by 8 % of the star's flux, the fit by < 0.3 %).
- **Why it changed:**
  - astroalign did not scale the values by `k`: a bin-2 frame aligned onto
    a bin-1 reference had 4 × the flux.
  - WCS reprojection used to scale σ by `k` itself, which made errors too
    small by a factor of 2 when projecting bin 2 onto bin 1.
  - astroalign warped σ bicubically, which can overshoot to negative values
    near hot pixels.

### Other reduction terms

- **Darks without bias frames:** the dark shot noise of the frame's own
  dark current is added, with the signal estimated as the master dark above
  its median. This covers warm pixels and amplifier glow.
- **Cosmic-ray pixels:** pixels interpolated by L.A.Cosmic get the σ of
  their neighbourhood, not the Poisson σ of the cosmic.
- **Undersampled frames** (FWHM < 2.5 px on a central cutout): L.A.Cosmic
  takes star cores for cosmic rays (simulated FWHM 1.8 px: the stars kept
  ~3 % of their flux). Star cores are excluded from the detection
  (`inmask`) and `objlim` is raised to 15.
- **Hot pixels:** dark rate more than 2 e⁻/s (or 5 robust σ) above the
  median of the master dark, not above 0: a dark with the bias pedestal
  had every pixel above any fixed rate.
- **Photon-transfer gain:** measured from differences of neighbouring
  pixels of a flat pair, so a twilight gradient that changes between the
  two flats does not lower the gain.

## Extraction

### Aperture photometry

- **Sky:** 3σ-clipped median of the annulus. Pixels within 2 FWHM of every
  detected star are masked, but always inside the annulus inner radius, so a
  star never masks its own sky.
  - *Why:* the earlier unclipped annulus mean put about half of a
    neighbour's annulus flux into the target. In a simulation with an 8×
    brighter neighbour at 3 FWHM that was a −40σ bias; it is now below
    0.2σ.
- **Flux error:**
  ```
  σ_F² = σ_source² + f²·(A·σ_sky² + (π/2)·A²·σ_sky²/n_sky)
  ```
  - `σ_source` is the source part of the map error.
  - `σ_sky` is the median map σ in the annulus.
  - `π/2` is the variance of a median relative to a mean.
  - `f` (`bkg_noise_factor`, applied as `max(1, f)`) is measured on every
    image with about 400 blank apertures at **star-like positions** (at
    least 2.5 FWHM from every detected star, on the image with the
    neighbour model removed), measured exactly like stars; `f` is half
    their 16–84 % range over the map prediction. Unresolved faint stars
    (confusion), flat-field structure, scattered light and noise correlated
    by resampling all raise it.
  - *Why star-like positions:* the former apertures in the voids between
    stars (≥ annulus outer radius + aperture radius from every star) missed
    the light of the unresolved faint stars that every real star has around
    it. On the NGC 7789 stack in 5.5″ seeing the scatter of injected stars
    was 0.9–1.5 × `flux_err` (robust) and 1.5–3 × (standard deviation); now
    0.8–1.3 × (σ from the 16–84 % range), with `f` = 2.4 (B) / 3.2 (V).
- **Radii:** in FWHM by default, see PIPELINE_CONFIG.
- **Neighbour subtraction** (`aperture_neighbour_subtraction`, default on):
  all detected stars are modelled as Moffat profiles (image FWHM, β of the
  growth curve, total flux from the first pass). The sky is measured on
  `data − model` (all stars removed), the aperture on `data − model + own
  model` (only the neighbours removed; the star's own pixels stay data).
  Two passes.
  - *Why:* in crowded fields with poor seeing neighbour light in aperture
    and annulus shifted faint stars by tens of mmag (NGC 7789, FWHM 5.5″:
    up to +50 mmag against Stetson's standards); simulated targets next to
    10× brighter stars: 36 mmag → < 10 mmag.
- **Masked pixels:** filled with the median of their neighbours, inside
  stars from a local Moffat fit. Their σ is the neighbours' σ plus the
  neighbours' spread (`1.4826·MAD`). `aperture_masked_fraction` is the
  masked fraction of the star's light in the aperture (Moffat-weighted, so
  a masked core pixel counts more than one at the edge).
- **Faint stars:** stars with zero or negative net flux are kept
  (`nonpositive_flux`, magnitude NaN). Dropping them biased faint flux
  light curves upward.

### PSF photometry

- **Local background** (on top of the 80 px `Background2D` map): clipped
  median in an annulus at 2.8–4 FWHM, outside the disks of all detected
  stars, measured twice: first on the data, then on the residual image
  with all fitted stars (wings included) subtracted, and the stars fitted
  again with that sky (`local_bkg`).
  - *Why:* photutils' `LocalBackground` took the neighbours' light and the
    star's own wings into the sky. Simulated targets with a 10× brighter
    neighbour at 2.2–4.5 FWHM came out 270 mmag too bright, now within
    2 mmag; isolated bright stars 3.6 → < 1 mmag.
- **Grouping:** stars closer than `max(multiplier_grouper_epsf · FWHM,
  fit half-width + psf_group_wing_fwhm · FWHM)` (default 2.5) are fitted
  together, so a neighbour whose wings reach into a star's fit box is
  modelled, not fitted as the star. In rich clusters with poor seeing the
  groups get large and slow; `psf_group_wing_fwhm=None` and
  `psf_residual_sky=False` give the old speed.
- **Fit weights** from the background noise only (`σ_tot² − source/t`,
  at least half the sky variance): σ that holds the star's own photon noise
  (estimated from the noisy data) pulls a least-squares flux low. Positions
  may move by at most 1 FWHM (`xy_bounds`); `centroid_shift` is the
  distance from the detected position.
- **ePSF stars:** saturated stars are left out before the sample is chosen.
- **Flux error:**
  ```
  σ_F² = (σ_fit² + K·F/t + (G·σ_sky)²) · max(1, χ²_ν / E[χ²_ν])
  ```
  - `σ_fit` is the fit error for the background σ, `K = ΣP³/(ΣP²)²` of the
    PSF on the fit box (4/3 for a Gaussian), `t` the exposure for a rate
    image.
  - `G = ΣP/ΣP²` turns the error of the local sky `σ_sky`
    (`√(π/2)·σ/√n`) into flux.
  - `χ²_ν` relative to the background σ is divided by its expectation for
    a perfect model (mean of `σ_tot²/σ_bkg²` over the fit box; stored as
    `reduced_chi2`). Where the ePSF does not describe the star (mismatch,
    blends), it scales the error up.
  - Simulated isolated stars: pulls with a robust width of 1.15–1.2 (also
    before these changes).

### Both methods

- **Saturation:** `saturated` is set when a pixel within the measurement
  radius reaches `saturation_fraction` (0.9) × `SATLEVEL`. The test uses the
  frame *before* the 2D background subtraction, so the sky counts towards
  saturation.
- **Aperture correction per image, to the total flux:** bright, isolated,
  unsaturated stars are measured in apertures of 1–6 FWHM with the sky in
  a ring at 7–10 FWHM. A Moffat curve `C·EE(r; α, β) − d·πr²` fitted to the
  median growth curve extrapolates beyond 6 FWHM (`d` takes up the stars'
  own wings in the sky ring). Columns: `aperture_correction` ±
  `aperture_correction_err`, `aperture_correction_total` (False when too
  few isolated stars: then only to the annulus inner radius, with a
  warning).
  - *Why:* the flux outside a fixed aperture (or outside the ePSF
    normalisation radius) changes with seeing: 2–4 % outside 2.8 FWHM for
    β = 2–3.
  - Per-image calibration absorbs this change; per-night and ensemble
    calibrations would see it as variability.
- **Aperture correction across the field** (`aperture_correction_surface`,
  default on): the PSF changes across the sensor (focus, coma, tilt; OST
  CDK20 + QHY600: 8–17 % in FWHM over half the frame), so a small aperture
  loses a fraction of the light that depends on the position. Per frame
  `q = 2.5 log10(F(r_in) / F_aperture)` of the same bright isolated stars
  is fitted as a surface in (x, y) (quadratic from 30 stars, linear from
  10, weighted with no star above 4 × the median weight, 3σ clipping in
  units of each star's error and the intrinsic scatter about the surface,
  starting from the median; applied only when significant against a
  constant, weighted F-test p < 0.01, and quadratic only when significant
  against the plane), median 0
  (the level stays with the global correction), not extrapolated beyond
  the box of the fitted stars. Per source: `aperture_correction_position`
  (mag, subtracted) and its prediction error
  `aperture_correction_position_err` (added to `flux_err`).
  - *Why:* the pattern is fixed to the sensor and the seeing changes its
    size from frame to frame: one zero point per frame cannot take it. On
    HAT-P-20 (1-FWHM aperture) the brightest constant stars scattered 1.4–
    1.7 × `err_cal_rand ⊕ σ_ZP,phot` with a gradient of 0.04 mag over half
    the field; the meridian flip turns the pattern with the field (steps
    of ~30 mmag that looked like a flat error).
  - *Why the clipping in units of the star's error:* a slightly saturated
    or non-linear bright star has a tiny error; the weighted fit followed
    it and its residual stayed within the scatter of the faint stars (T CrB:
    one such star made a 113 mmag surface instead of ~20 mmag).
  - *Why the significance test:* with few or noisy stars a fitted surface
    is a pattern of noise of tens of mmag. In a crowded stack (NGC 7789,
    1-FWHM aperture) the ring at 1–2.5 FWHM holds neighbour light that
    follows the star density; there the surface did not reduce the star
    scatter (V: 24.8 → 27.5 mmag) and made the catalog residuals worse.
    On HAT-P-20 every sampled frame passes (p < 10⁻⁴).
  - *Crowded fields:* not applied when the noise of blank apertures of
    radius r_in (`background_noise` on the frame, at least the isolation
    radius r_out + r from every source: where a star of the fit could sit)
    exceeds 2 × the uncertainty-map prediction
    (`SURFACE_MAX_BLANK_NOISE_FACTOR`; result keys `blank_noise_factor`,
    `crowded`). Unresolved faint stars then dominate `q`, and in a cluster
    their light follows the cluster, so the fit takes it for a PSF change.
    The significance test alone does not catch it: with PSF photometry
    NGC 7789 B was applied (p = 4·10⁻⁵) and made the catalog residuals
    worse (20.4 → 23.9 mmag); now it is rejected as crowded. Measured factor: HAT-P-20 1.2–1.45, T CrB 1.0–1.1
    (a dense Milky Way field, but resolved: the count of detected
    neighbours does not separate the cases), NGC 7789 stacks 2.4–4.1, its
    single frames 1.4–2.1, a Galactic-plane field (HD 229588) 2.1–2.5.
    The limit sits on the high side of the gap: switching off a real
    surface (HAT-P-20: up to 130 mmag) costs more than a wrong one in a
    cluster (a few mmag). The N2 scripts also switch the surface off
    explicitly (`aperture_correction_surface=False`). Measuring `q` with
    the neighbours subtracted did not help (see TODO).
- **Neighbour light:** `neighbour_flux_fraction` is the light of the
  detected neighbours inside the measurement radius (Moffat with the image
  FWHM and the β of the growth curve) as a fraction of the star's flux;
  `blended` is set above 1 %. For PSF photometry (neighbours fitted) it is
  an indicator only.
- **Confusion (APER):** `confusion_bias` (mag, per star) is how much the
  *typical* star of that flux appears too faint because of unresolved faint
  stars: `2.5·log10((F − o)/F)` with `o` the median of the blank-aperture
  sums above. That light is skewed: most apertures hold less of it than the
  mean the annulus measures, a few much more. The mean flux is unbiased, so
  magnitudes are **not** corrected; comparisons by median see the offset.
  The log reports it for a star at S/N 20. `poor_seeing_radius_aperture`
  reduces it (PIPELINE_CONFIG).
- **Scintillation:** added to every source after extraction (Osborn et al.
  2015, eq. 7, `C_Y = 1.5`); see `scintillation_noise`. The error without it
  is kept as `flux_err_phot`.
- **Missing `UNCERT`:** pixel errors are estimated as sky scatter plus
  source photons.

These quality values reach the epoch tables as `<name>_<filter>` (for
example `saturated_V`) and the light-curve rows as `flag_saturated`.

## Calibration

### Zero point and colour term (`analyze.calibration.statistics`)

For each calibrator, `Δ = m_std − m_inst = ZP + T·C + ε` with

```
Var(ε) = σ_inst² + σ_cat² + T²·σ_C² + σ_int²
```

- `σ_inst` is the instrumental error (photon, sky, scintillation).
- `σ_cat` and `σ_C` are the catalog errors of the magnitude and the colour
  (0.02 mag where the catalog has none).
- `σ_int` is the intrinsic scatter: catalog systematics, colour-term
  mismatch, crowding. It is solved so that χ²_ν = 1, so the weights are
  absolute.
- When the errors over-explain the scatter (χ²_ν < 1 at σ_int = 0) with at
  least 10 calibrators, the catalog errors are scaled by a factor s < 1
  until χ²_ν = 1 (`catalog_error_scale`). The instrumental errors are
  validated separately (see below); the catalog errors are not. On the OST
  test fields APASS overestimates the B errors (s = 0.29–0.87) and in the
  HAT-P-20 field also the V errors (s ≈ 0.54).
- With clipping at kσ the target is the variance of a normal truncated at
  ±k instead of 1 (0.91 at the default 2.5σ), since the kept residuals
  scatter less than their errors.
- `T` is fitted around the weighted mean colour of the calibrators
  (`color_ref`), where `ZP` and `T` are almost uncorrelated. Rolling
  smoothing works on the zero point at the epochs' median `color_ref` and
  computes `ZP` at colour 0 back from the smoothed `T`, so a star of
  typical colour does not move when only `T` is smoothed.
- **Colour errors (errors in variables):** the catalog colour is noisy and
  shares the catalog error of the filter's own magnitude (`+σ_f²` when the
  filter is the colour's first band, `−σ_f²` when it is the second). The
  slope is corrected by the method of moments,
  `T = (S_xΔ − Σw·cov(e_Δ, e_C)) / (S_xx − Σw·σ_C²)`, while the colour
  spread exceeds the colour errors 1.5-fold. Without it, typical APASS
  errors (σ_B = 0.04, σ_V = 0.03) biased T by about +0.02 (B) / −0.01 (V).
- `color_term_fit="auto"` is decided once per filter: the colour term is
  fitted in every epoch when the comparison stars of all epochs together
  span more than 0.1 mag (std), else in none.
- **Calibrators** must be isolated: no own detection within 10″ less than
  5 mag fainter (merged catalog pairs) and at most 1 %
  `neighbour_flux_fraction` (`calibrator_isolation_arcsec`,
  `calibrator_isolation_dmag`, `calibrator_max_neighbour_fraction`; the cut
  is skipped when too few calibrators remain). APASS stars measured in one
  night (`nobs` < 2) and band values without an error are not used.
- When σ_int had to be estimated, the errors get the Student-t 1σ factor.

Simulated 1σ coverage of ZP and T:

| Case | Coverage |
|---|---|
| 25 or 8 calibrators | 0.68–0.70 |
| 4 calibrators, ZP only | 0.70 |
| 4 calibrators, errors known exactly | 0.76 (conservative) |
| 40 / 15 calibrators, catalog errors twice too large | 0.68 / 0.68 (s ≈ 0.5) |

The covariance of (ZP, T) is split in two parts:
- **photometric:** photon, sky and scintillation of the calibrators;
  independent from epoch to epoch;
- **catalog:** catalog errors and σ_int of the same calibrators; common to
  all epochs that use them.

### Groupings

- **`per_night`:** generalised least squares of the per-epoch fits. The
  photometric parts average down, the catalog part does not. A Birge ratio
  covers epochs that scatter beyond their errors, and that extra scatter is
  `zero_point_sys` of every epoch.
- **`ensemble`:** one fit to the per-star means of the extinction-corrected
  epochs, so each catalog error counts once.
- **`fixed`:** known colour terms (campaign), zero point per epoch, σ_T
  kept.
- **Rolling smoothing:** keeps the covariance and adds the epochs' scatter
  about the smoothed zero point as `zero_point_sys`.
- **Shared zero points:** with extinction applied, σ_k·(X − X_ref) is added
  to the systematic error. The aggregated site k error includes the scatter
  from night to night.

### Error columns

- **`err_cal_rand_<f>`:** independent from star to star. It is the
  instrumental error and, with a catalog colour, T²σ_C².
- **`err_cal_sys_<f>`:** common to the epoch. It is ZP, T·C, cov,
  `zero_point_sys` and the extinction term. It is split further:
  - **`err_cal_epoch_<f>`:** changes from epoch to epoch: the photometric
    part of a zero point fitted to this epoch alone (`per_image`, `fixed`)
    and `zero_point_sys`;
  - **`err_cal_common_<f>`:** one offset for all epochs that share the
    calibrators: the catalog part (catalog errors, σ_int), a zero point
    shared by several epochs (`per_night`, `ensemble`, rolling smoothing;
    `shared_by_epochs` in `calibration_epochs.ecsv`) and the extinction term.
- **`err_cal_<f>`:** all in quadrature.
- **`err_cal_rand_<c1>-<c2>` etc.:** the same four columns for each colour
  index of the joint solution (e.g. `B-V`). The two magnitudes are
  correlated through the colour terms; the colour error uses
  `∂(m₁ − m₂)/∂x = A⁻¹₁ − A⁻¹₂` instead of adding the magnitude errors in
  quadrature.

All filters whose colours are calibrated are solved jointly:
`m = A⁻¹(i + Z)`, `A = I − diag(T)K`. The (1 + T) factors and the
correlation of a colour with its own magnitude are therefore included.
Checked against a Monte Carlo of the instrumental magnitudes and of ZP/T
(agreement within 5–6 %). `uncertainty_mode="monte_carlo"` repeats that
Monte Carlo on real tables as a cross-check (non-Gaussian low-S/N errors,
`cal_low_snr_<f>`).

## Light curves and post-processing

### Transformed product (`mag`)

- **`mag_err`:** what changes from point to point,
  `err_cal_rand ⊕ err_cal_epoch`. The scatter of a constant star about its
  mean should match it (HAT-P-20: 0.98–1.09, see the validation table).
- **`mag_err_sys`:** the offset common to all points that share the
  calibrators (`err_cal_common`). It moves the whole curve and does not
  belong in a fit of the shape.
- **Colour rows (`B-V`):** from the colour columns of the joint solution;
  where they are missing (catalog colour, instrumental tables) the
  components are added in quadrature.
- **Nightly zero point** (`apply_nightly_zero_point`): the night median
  skips flagged points. Its error `1.2533·σ_robust/√n` is common to the
  night and replaces `mag_err_sys` (`night_norm_err`): the common
  calibration offset cancels in the difference to the night median.

### Differential product (`dmag`)

- The ensemble common mode is the weighted mean with weights
  `1/(σ² + excess²)`. Its error is `1/√Σw`, so the members' excess scatter
  counts.
- The members are the quietest stars, so their excess is biased low. A
  Birge factor `√(mean χ²_ν)` of the members about the common mode, trimmed
  over epochs and at least 1, scales the common-mode error.
- `dmag_err = √(σ² + σ_cm²)`; ensemble members use the leave-one-out
  common mode.
- `excess_rms` is `√max(0, var − mean(σ²))` (ddof = 1). The median error
  underrated the expected variance for mixed errors.
- Each star's zero point is refined against the common mode
  (`median(m_j − offset)`, iterated to convergence): a star missing in some
  epochs otherwise has a zero shifted by those epochs' common mode, and the
  common mode steps where it drops in or out.

### Outlier flags

Residuals are normalised by `√(σ² + s²)`, where `s` is the series' own
scatter beyond the errors (from the MAD). A point with a large error is not
flagged for its error alone. A series with MAD 0 (constant or quantised)
flags nothing.

Faint outliers are flagged only in short runs within one night (at most
15 min at the series' cadence, at least 2 epochs): a coherent longer dip
may be an eclipse. The run is measured with its faint flanks (points beyond
2σ on the faint side, one scattered point and missing epochs bridged), so
a deep eclipse whose core alone is shorter still counts with its ingress
and egress. With a known ephemeris (OOI period and `transit_time`
as BJD_TDB) faint points within ±0.05 in phase of phase 0 and 0.5 are never
flagged, and the nightly normalisation uses the points outside these
windows. With the transit duration (`transit_duration`, T14 in hours) the
windows shrink to half of it plus max(15 min, 10 % of it) on each side;
for short periods ±0.05 in phase covers the whole night (HAT-P-20:
±3.5 h).

### Flux fallback (filters without catalog calibration)

`relative_flux_light_curves` uses the same common mode as the differential
product:
- the ensemble is all stars detected in at least `min_detection_fraction`
  of the epochs;
- points beyond 5σ do not enter;
- ensemble stars are measured leave-one-out.

Errors are analytic: the star's own flux error ⊕ the common-mode error. A
missing flux error stays NaN; the former Monte Carlo replaced it by
10⁻⁶·flux. Columns are labelled with the photometry ids; the former
labels 0…n−1 did not match the ids of the tables.

### Limiting magnitude

ImageDepth measures the 5σ flux in an aperture of radius r, but the table
magnitudes are total fluxes (aperture-corrected APER or PSF). The limit is
shifted by `2.5·log₁₀ ρ`, where ρ is the aperture/table flux ratio of
bright, isolated, unsaturated stars (median, error `1.2533·σ/√n`).

### Difference images

- **HOTPANTS:**
  - `-ig` is the number of electrons per image unit (`EXPTIME` for e⁻/s
    images, `EGAIN` for ADU; it was always 1);
  - the science σ is passed as `-ini`, and the difference σ (`-oni`) is
    stored as the `UNCERT` extension of the difference image.
- **Alard–Lupton:**
  - the kernel fit weights every pixel by `1/σ` of the fitted image (the
    `UNCERT` image, or the stamp's border σ);
  - the difference carries `UNCERT`: the science σ when the template is
    convolved, `√(K² ⊗ σ²)` when the science image is.
- The template noise is not included (HiPS cutouts carry no noise model and
  are much deeper).

## Colour–magnitude diagrams

### Input

- Several epochs are averaged per star (`combine_cmd_epochs`, default of
  `load_cmd_table`; was the first epoch), in **flux** with weights from the
  flux errors `σ_F = F·σ_m/1.0857` (free of the measured fluctuation; the
  magnitude mean weighted by `σ_m` favoured bright fluctuations, −10 mmag
  at σ = 0.1). Only epochs with all filters of the star are used, so a
  colour compares the same epochs. The error of the mean is
  `√(max(1/Σw, var/n) + mean(common²))`, so the catalog part does not
  average down and variable stars keep their scatter; colour errors are
  combined the same way.
- Reddening: broadband `A_λ/E(B−V)` (Fitzpatrick 1999 over the passband,
  7000 K source), scaled so that `A_V = R_V·E(B−V)` and `A_B − A_V =
  E(B−V)` hold exactly (R_V = 3.1: U 4.88, B 4.10, R 2.48, I 1.74).
- The colour error comes from the joint calibration solution
  (`err_cal_<f1>-<f2>`), and `cov(colour, mag)` follows from the three
  variances (`−σ₂²` for independent filters).
- Errors are always loaded; `do_error_bars` only controls drawing. The fit
  used no errors when error bars were off.

### Isochrone fit (`analyze.isochrone_fit`)

- **Fiducials per magnitude bin:**
  - colour: IVW mean with σ = max(IVW error, 1.2533·σ_robust/√N) of the
    colour scatter about a linear trend in the bin (the sequence slope is no
    error);
  - magnitude: the IVW error;
  - their covariance;
  - no fallback σ of 1.
- **χ²:** Mahalanobis distance of each fiducial to its nearest isochrone
  point (isochrone densified, gaps between branches not filled). Each
  fiducial slides along the isochrone, so `ν = n_fid − 1 − n_free`.
- **Distance and reddening** are nuisance offsets (δM: distance modulus and
  the R_V part of the extinction; δE: colour excess), profiled per isochrone
  with Gaussian priors from `m_m_err` / `distance_err`, `e_b_v_err`,
  `rv_err`. They are no longer added to every star's error bar. Two passes:
  1. offsets fixed → `s = max(1, χ²_ν)`;
  2. offsets free, data χ² divided by `s`, so fiducials that are too
     optimistic cannot drag the offsets away from their priors.
- **Age:** vertex of a parabola through the χ² minimum on the age grid and
  its neighbours; the 1σ interval where the profile rises by 1 (after
  scaling with s).
- **Output:** `tables/cmd_isochrone_fit_*.ecsv` is written for every fit and
  contains `best_age`, `age_err_lo` / `age_err_hi`, `chi_square_nu`, `dof`,
  `chi_square_scale`, `delta_m` / `delta_e`, `m_m_fit` / `e_b_v_fit`. The
  info box and the terminal show them too.
- **Fit range:** binning in magnitude assumes one colour per magnitude. Keep
  the giant branch and the red clump out of `magnitude_fit_range`; fit the
  main sequence and the turn-off.

### Cluster membership

Extreme deconvolution in (μ_α*, μ_δ, ϖ) with each star's Gaia covariance
(errors and the three correlations) is described in
[DIAGNOSTICS.md](DIAGNOSTICS.md#cluster-membership-gaia).

## Not included

- **Vega/AB offsets:** taken from Blanton & Roweis (2007) without an
  uncertainty. Their real uncertainty is how the OST passbands differ from
  the ideal ones (TODO: synphot with OST throughput curves).
- **Template noise in difference images** (see above).
- **Jordi et al. (2006) relations:** no intrinsic scatter is given in the
  paper, only coefficient errors; the coefficient errors are propagated.
  Lupton/Jester relations carry their published scatter.

## Accuracy

The errors above describe the scatter. Whether the magnitudes themselves
are right was checked against independent standards: Stetson's
ground-based photometry of the NGC 7789 field (769 stars, Pancino et al.
2022 collection, Vizier `J/A+A/664/A109/table5`) and Gaia DR3 synthetic
Johnson photometry (`I/360/syntphot`), with
`scripts/validation/gaia_synthetic_comparison.py <output> 15 stetson|gaia`.
The zero point follows the calibration catalog (APASS); the test is the
*trend* of `ours − standard` with magnitude for isolated stars, offset
removed.

| Night (N2 NGC 7789, B / V stacks) | Camera | Seeing, airmass | Trend B, bright → faint | Trend V | Robust σ B / V |
|---|---|---|---|---|---|
| 2025-06-19 | QHY600M, GAIN 26 / OFFSET 30 | 2.3″, 1.3 | −1 … +3 mmag (11.7–20 mag) | −6 … +8 | 26 / 39 mmag |
| 2024-07-09 | QHY600M, GAIN 0 / OFFSET 2 | 2.4″, 1.1 | −6 → +3 (faintest bin +14 ± 6) | −2 … +6 (11–18 mag) | 32 / 24 |
| 2020-11-20 | SBIG STF-8300 (CCD) | 2.7″, 1.0 | −5 → +10 | −2 … +2 (11–19 mag) | 20 / 17 |
| 2022-11-11 | QHY600M, GAIN 0 / OFFSET 2, MaxIm `Fast` | 2.5″, 1.0 | −11 → +11 | −4 … +4 (11–18.6 mag) | 26 / 28 |
| 2024-05-14 | QHY600M, GAIN 0 / OFFSET 2, MaxIm `Fast` | 4.1″, 2.4 | −13 → +21 | −7 → +13 | 48 / 51 |
| 2023-05-30 | QHY600M, GAIN 0 / OFFSET 2, MaxIm `Fast` | 5.5″, 2.1 | −14 → +50 | −13 → +32 | 28 / 33 |

APER, radii 1.0 / 2.5 / 4.0 FWHM, neighbour subtraction; PSF photometry
gives the same trends. Other checks:

- **Injection–recovery** (`scripts/validation/injection_recovery.py`,
  Moffat stars injected into the reduced image): isolated stars are
  recovered linearly to ≲ 10 mmag over 2.5 decades of flux.
- **Simulations** (tests): stack clipping changes no star flux
  (< 0.02 %); PSF targets next to a 10× brighter star within 2 mmag; APER
  with neighbour subtraction within 10 mmag; aperture correction to the
  total flux within 0.4 % for Moffat β = 2–4.

**Poor seeing in a rich cluster: confusion.** In seeing ≳ 4″ the faint
stars of NGC 7789 come out too faint relative to bright ones in the median
(30–60 mmag over five magnitudes against Stetson, +76 mmag in the faintest
sixth against the 2.3″ night 2025-06-19, B, 1087 stars). The cause is the
light of unresolved faint stars in the aperture (about 390 px at FWHM
11 px):

- A constant flux offset per star explains the whole trend (against
  Stetson: −9 … +42 mmag without it, −3 … +5 with it).
- 400 stars with the image's own radial profile (to 10 FWHM), injected at
  random positions ≥ 2.5 FWHM from detected stars, show the same offset
  (B −2.9, V −7.6 e/s). Each star's error correlates with r = 0.98 with
  the same measurement at the same position *without* the star: it is the
  field, not the star.
- That error is skewed: median −1.5 e/s (B), but mean ≈ 0, 90th
  percentile +7 e/s. In the faintest bin the median magnitude is
  +18 mmag (B) / +24 mmag (V) off, the mean flux +8 / −4 mmag.
- `confusion_bias` predicts it (faintest injected bin +24 / +15 mmag for
  +18 / +24 observed, ≤ 4 mmag apart in the other bins).
- Ruled out along the way: the 2D background, neighbour subtraction
  (also with the empirical profile instead of the Moffat), larger source
  masks, median vs mode sky, annulus radii (1.25–2.5 to 4–6 FWHM),
  centring, stacking, MaxIm's `Fast` mode, the raw data.

The mean flux being unbiased, the magnitudes are left as measured; the
offset of the typical star is in `confusion_bias` and the scatter in
`flux_err` (`bkg_noise_factor` at star-like positions).
`poor_seeing_radius_aperture=0.7` reduces the offset by about a third
(+76 → +50 mmag against 2025-06-19). Under ordinary conditions (≲ 3″) the
trend stays within ±10 mmag.

## Validation

| Check | Data | Result |
|---|---|---|
| APER pulls, simulated frames (Poisson + read noise, neighbour in annulus) | `tests/test_aperture_uncertainty.py` | pull σ 1.00 ± 0.1; neighbour bias < 0.2σ |
| Background noise factor, white noise / added structure | same | 1.0 ± 0.15 / > 1.3 |
| Confusion: median offset of blank apertures vs simulated targets in a field of faint stars | same | equal within 0.35 σ; factor > 1.3 |
| Injected stars (image profile, random positions), NGC 7789 2023-05-30 stack | `phot` of the injected stack | pull 0.8–1.3 (σ from 16–84 %), before 0.9–1.5 (robust) / 1.5–3 (std) |
| Computed vs header `AIRMASS` | HAT-P-20, 10 V frames | ≤ 0.0011 |
| Stack pulls, simulated frames (mean, weighted, median, 1 frame, no `UNCERT`) | `tests/test_weighted_combine.py` | σ 1.00 ± 0.06 (median ± 0.1) |
| Aperture variance after reprojection bin 2 → bin 1 | `tests/test_wcs_align.py` | 1.00 ± 0.15 (old scaling: 0.5) |
| Pixel pulls between two independent 10-frame stacks (sky pixels) | NGC 7789 B/V (N2) | 0.87–0.89 (interpolation smooths pixels); 4×4 sums 1.14–1.20 |
| Empty-sky noise factor on the stacks (former void positions) | NGC 7789 | 1.7–2.1: structured background at airmass 2.1, captured by `bkg_noise_factor` |
| Faint-star pulls between the two stacks (APER, with the factor) | NGC 7789 B / V | 0.87–1.17 / 1.09 (bright stars probe PSF differences, not noise) |
| ZP / T 1σ coverage, simulated calibrators (σ_int, catalog errors) | `tests/test_calibration_statistics.py` | 0.68–0.70 |
| `err_cal_rand` / `err_cal_sys` vs Monte Carlo (joint B/V solution) | `tests/test_calibration_color_source.py` | within 5–6 % |
| `monte_carlo` mode vs analytic at S/N 200 | `tests/test_uncertainty.py` | within 5 % |
| Robust scatter / error of all constant stars, X < 1.3, six magnitude bins (package 2: median sky, empty-sky factor, scintillation) | HAT-P-20 C7 night, 355 (V) / 320 (B) stars | 0.97–1.01; brightest V bin (11 stars) 0.91 |
| Calibrator 1σ coverage, random half splits (fit on one half, predict the other; σ_inst, s·σ_cat, σ_int, prediction error) | HAT-P-20 (172 epochs) / NGC 7789 N2, APASS, B and V | \|pull\| < 1: 0.684–0.693 (nominal 0.683); with target χ²_ν = 1 instead of the clipped value: 0.64–0.67 |
| Robust scatter / `dmag_err` and / `mag_err`, all constant stars, X < 1.3, six magnitude bins (package 5) | HAT-P-20 C7 night, B and V | 0.95–1.02 / 0.94–1.08 |
| Robust scatter / error of the flux fallback and `dmag` | ATO (Clear, 202 stars; frames reduced before package 3) | 0.88–0.92 |
| Alard–Lupton difference σ in the sky, noisy science frame | `tests/test_alard_lupton.py` | pull σ 0.99 |
| Aperture scatter / propagated σ on registered frames, bin 2 reprojected onto bin 1 (k = 0.25: `SATLEVEL` 91 000 → 22 760, `RDNOISE` 11.66 → 5.83 e⁻) | T CrB 2024-06-08 (bin 1, 18 frames) + 06-09 (bin 2, 50 frames), QHY600M | bin 1: 1.01–1.19, bin 2: 0.93–1.17 |
| Same for the mixed stacks (local sky) | T CrB, B V R I Clear | 0.96–1.11 after sky matching (Clear 2.86 before) |
| Gain / read noise without readout mode (MaxIm `Fast` / `Normal`), measured on bias / dark and flat pairs | T CrB bin 1 / bin 2, NGC 7789, ATO, HAT-P-20 bin 3 (QHY600M, GAIN 0) | 1.296–1.319 e⁻/ADU (catalog 1.53); read noise 4.29 ADU (bin 1), 8.6–8.9 ADU (bin 2), 8.92 ADU (bin 3) |
| HAT-P-20 rerun with the measured values: robust scatter / `dmag_err`, / `mag_err` (X < 1.3, six bins) | HAT-P-20 C7 night | 0.93–1.02 / 0.94–1.08 (before 0.95–1.02 / 0.94–1.08); empty-sky factor 1.27–1.30 (before 1.06–1.11, when a 16 % too high gain and a 3× bin-3 read noise hid the extra sky noise) |
| Isochrone age 1σ coverage, simulated clusters (distance / reddening profiled, true age on and between grid ages) | `tests/test_isochrone_fit.py` | 0.69–0.72; χ²_ν 0.94 |
| NGC 7789 isochrone fit (PARSEC Z = 0.0152, priors E(B−V) = 0.22 ± 0.03, d = 1.795 ± 0.1 kpc, no membership) | N2, B/V | 2.08 (+0.18/−0.15) Gyr for V 1.0–4.5, 2.44 ± 0.2 Gyr for V 0.5–4.5; χ²_ν 11–14 (field stars, giants in the bright bins); offsets within ~1σ of the priors |
| Gaia membership, simulated cluster with faint members (errors 12× the intrinsic width) | `tests/test_membership_xd.py` | XD: recall 0.91–0.94, contamination 3 %, Σ P_mem within 2 % of the truth; plain GMM: 53 % contamination or recall 0.01–0.03 |
| Gaia membership NGC 7789 (G < 20; 12′ / 36′ cone, the latter the full image width) | Gaia DR3 | XD: 2714 / 4955 members, cluster component μ = (−0.92, −1.95) mas/yr, ϖ = 0.48 mas, intrinsic σ_μ 0.12 mas/yr (Simbad −0.92, −1.93, 0.45); plain 2-component GMM: 4618 / 28 487 (field mistaken for the cluster) |
| Fitted catalog-error scale s | same | B 0.29 / 0.87, V 0.54 / 1.0 (σ_int 0.022 in N2 V) |
| Epoch scatter of `mag_cal` for stars with ≥ 20 epochs / (`err_cal_rand` ⊕ photometric ZP error), four error bins | HAT-P-20, B and V | 0.98–1.09; brightest bin (err ≈ 0.012) 1.18: a ~0.007 mag term beyond the model for bright stars (not in the differential light curves, see above) |

Real-data checks are in `scripts/validation/`.
- **`substack_consistency.py`, `substack_pixel_pulls.py`:** pulls between
  two stacks of disjoint frame sets, per star and per pixel.
- **`calibration_checks.py`:** fit statistics per filter, random
  cross-validation of the calibrators, epoch scatter of constant stars
  against `err_cal_rand` ⊕ the photometric zero-point error. Its
  "hold-out catalog stars" are mostly stars the clipping or the quality cuts
  rejected; their pulls (1.5–3) are biased high and are no test of the
  errors.
- **`scatter_over_error.py`:** robust point-to-point scatter of `dmag`,
  `mag` or the fallback `flux` divided by its error, per magnitude bin. Use all constant stars, not the
  differential ensemble: the ensemble is chosen for low scatter and would
  give a ratio below 1 (about 0.85 on HAT-P-20).
