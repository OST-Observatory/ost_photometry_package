# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

Releases are annotated Git tags `v<version>` on `main`. The process is in
[docs/RELEASING.md](docs/RELEASING.md). GitHub Release notes are the matching
section of this file.

## [Unreleased]

### Added

- **Aperture correction across the field** (`aperture_correction_surface`,
  default on): per frame the ratio of the flux at the annulus inner radius
  to the measured flux of the bright isolated stars is fitted as a surface
  in (x, y) and applied per source (`aperture_correction_position`, its
  error in `flux_err`). The PSF changes across the sensor (8–17 % in FWHM
  on the OST QHY600); with a 1-FWHM aperture the brightest constant stars
  of HAT-P-20 scattered 1.4–1.7 × their errors with a gradient of 0.04 mag
  over half the field, and most of the step at the meridian flip came
  from it, not from the flat. Diagnostic plot
  `diagnostics/extraction/aperture/aperture_correction_surface_<filter>_<image>`
  (surface over the frame with the measured stars, measured vs fitted).
  The fit clips in units of each star's own error (with the intrinsic
  scatter), starts from the median and caps a star's weight at 4 × the
  median weight: a slightly saturated or non-linear bright star otherwise
  carried the weighted fit (T CrB: 113 instead of ~20 mmag). The surface
  is applied only when it fits significantly better than a constant
  (weighted F-test, p < 0.01; quadratic terms only when significant
  against the plane); otherwise the plot says "NOT applied" (`p_value`,
  `applied` in the result). Nor in crowded fields: when blank apertures of
  radius r_in, placed where an isolated star of the fit could sit, scatter
  more than 2 × the uncertainty-map prediction (unresolved stars in the
  reference flux; `blank_noise_factor`, `crowded`). Measured: HAT-P-20 and
  T CrB (also dense, but resolved) 1.0–1.45, NGC 7789 stacks 2.4–4.1, a
  Galactic-plane field 2.1–2.5; there the surface followed the cluster
  light and made the catalog residuals worse.

- **Forced photometry of the objects of interest** (`forced_photometry_ooi`,
  default on): an object the finder misses on a frame is measured at its
  known position (APER; PSF with the position fixed on the residual
  image) and flagged `forced` (column in `light_curves.ecsv`, open markers
  in the light-curve plots), instead of the correlation dropping the
  frame. HW Vir binary MGAB-V1289: 22 frames of the primary eclipse were
  lost before.
- **Period search: ambiguity and red noise** (Lomb–Scargle): the red-noise
  factor β of the residuals and the χ² difference to the best other peak
  (an alias), scaled by χ²_ν β²; below 10 the period is `ambiguous` and not
  used (`period_search.ecsv`: `red_noise_beta`, `alias_period`,
  `alias_dchi2`, `ambiguous`). Two nights of Clear at high airmass gave
  "usable" periods of hours for field stars with periods of months.
- **Period search: daily aliases and phase coverage**: the daily aliases
  f ± 1, 2 d⁻¹ are compared explicitly (with two consecutive nights they
  lay inside the window around the peak and were never a rival; HD 229588
  field stars EW / VAR had "usable" daily-alias periods); a period whose
  fold leaves more than half of the cycle without points is not used
  (`phase_gap` in `period_search.ecsv`, "cycle not covered").
- **Short darks as bias** (`PlanSettings.short_darks_as_bias_s`, default
  1 s): a camera setup without bias frames uses its darks of at most 1 s
  (e.g. dark flats) as bias when longer darks exist, so those can be
  scaled to the light exposure times.
- **Archive: the observer's target**: the plan report names the `OBJECT`
  header of a target's lights when it differs from the archive object.
- **Archive light curve: Clear only**: without another broadband filter
  the unfiltered frames (Clear / L) are used, as relative flux.

- **Pier-flip flat correction** (`pier_flip_flat_correction`, default
  off; `PierFlipFlatStep`, `analyze.pier_flip_flat`): after a meridian flip
  each star lies on another spot of the sensor, so the flat-field error
  becomes a step in its light curve. Per night and filter with frames on
  both sides of the pier, the odd part of the flat error (linear or up to
  cubic about the rotation centre) is fitted from all stars together with a
  constant per star and an offset per frame, and the instrumental
  photometry of the night is corrected before calibration
  (`flat_flip_correction`). `tables/pier_flip_flat.ecsv`,
  `diagnostics/calibration/pier_flip_flat_<filter>_<night>`. HAT-P-20:
  star-wise flip steps 24.5 → 7.1 mmag (V); the step in the
  catalog-transformed light curve +11.7 → +1.2 mmag.
- **Shape benchmark** (`plot_light_curve_shape_models`, default on;
  `analyze.post_processing.shape_models`): constant, and with a given or
  measured period a sinusoid and a trapezoid minimum, fitted to the
  differential light curve of each object of interest with χ²/ν, p and
  BIC. `diagnostics/lightcurves/shape_models_<name>_<filter>`,
  `tables/shape_fits.ecsv`, one terminal line.
- **Colour vs phase** (`plot_light_curve_color_phase`,
  `analyze.post_processing.color_phase`): with `light_curve_color` and a
  given or measured period, `lightcurve_color_phase_<name>_<colour>` shows
  both bands and the colour against phase and the colour against
  brightness with a weighted slope d(colour)/dm and an airmass term
  (colour extinction): pulsation, eclipse or transit. The colour is the
  differential one (`dmag` of both bands); the brightness axis is the
  error-weighted mean of both bands, so the noise of one band cannot fake
  a slope.
- **Period search** (`light_curve_period_search`: `lombscargle`, `bls`,
  `both`; default `none`; `analyze.post_processing.period_search`):
  Lomb–Scargle with false-alarm probability or box least squares with SDE
  on the differential light curve of each object of interest, without
  flagged points and bad epochs. Writes `tables/period_search.ecsv` and
  `diagnostics/lightcurves/periodogram_<name>_<filter>` (periodogram,
  folds on P and 2P). Objects without an ephemeris are folded on a
  significant measured period with at least two cycles in the baseline
  (`light_curve_period_fold`); the folded titles say "measured". Notes for
  daily aliases, fewer than two cycles and the P/2 trap of eclipsing
  binaries.
- **Archive password from the system keyring** (`ArchiveClient.login`,
  `archive.client.password_from_keyring`): without `OST_ARCHIVE_PASSWORD`
  the password of `OST_ARCHIVE_USER` comes from KWallet / GNOME Keyring
  (optional package `keyring`, service `ost_archive`; store it once with
  `keyring set ost_archive <user name>`), else the prompt asks as before.
  No plaintext password in `.bashrc` needed.
- **Light curves of archive objects** (`archive.light_curve`,
  scripts `auxiliary_scripts/archive_light_curve/`): all frames of an object
  from every archive run are fetched, calibrated per night, registered onto
  one grid (`3_reduce_and_align.py`: no quality selection, cosmic rays
  removed per frame) and measured (`4_light_curve.py`).
  `prepare_light_curve_series` links the registered frames of a target per
  filter (one series over all nights and cameras; narrow band and filters
  below `min_frames` left out; `cameras` / `exclude_cameras`,
  `include_rejected`) and writes `series_summary.ecsv`. Tested on the
  HAT-P-20 C7 frames in the archive layout: transit and residuals as in the
  C7 run.
- **Position on the sensor for light-curve residuals**: reduce writes the
  mapping of every aligned frame onto the aligned grid into its header
  (`ALGNM11` … `ALGNM23`, `core.alignment_header`; pier flip and
  `crop_to_common_coverage` included, `shift_method="wcs"`: affine fit of
  the WCS mapping; stacks drop it). The extraction inverts it to
  `x_sensor` / `y_sensor` (photometry tables, `light_curves.ecsv`), which
  replace the position on the aligned grid, where a star hardly moves, on
  the residual sheet. Frames aligned before give NaN.
- **Joint residual fit** (`residual_observables.joint_fit`): the residual
  of the OOI and of its check star against airmass, FWHM, sky, sensor
  position and the time in the night at once (weighted least squares,
  mmag per 1σ of each observable, variance inflation factor per term:
  > 10 means the data cannot separate it). New last column of
  `residuals_vs_observables_*`, `residuals_joint_fit_<name>_<filter>.ecsv`
  and a summary line per source. HAT-P-20 (one night with a meridian
  flip): airmass, time and sensor position are not separable; the single
  slopes of airmass and FWHM are not significant in the joint fit.
- **Pier side in the joint residual fit**: `pier_flip` per row of
  `light_curves.ecsv` (frame rotated by more than 90° against the
  reference, from the alignment mapping). With frames from both sides the
  sensor position enters as a step in mmag (flat-field difference between
  the two sensor regions). HAT-P-20: check star step −16.6 ± 2.6 mmag in V.
- **Option `crop_to_common_coverage`** (`reduce_main`, `ReduceConfig`,
  `align_images`, `align_image_main`; default `False`): crops the aligned
  frames of each alignment group (per filter, the stacks across filters,
  or all frames with `shift_all`) to the largest box every frame covers,
  shifts the WCS and records the box in header `CROPCOV`. NGC 7789 (N2,
  `aa_true`): 4788×3194 -> 4783×3188 px after both stages, no NaN.
- **Light curve residuals vs observables**: `light_curves.ecsv` gets
  `fwhm`, `sky`, `x` and `y` per row (frame of the row's filter); new
  diagnostic sheet `residuals_vs_observables_<name>_<filter>` with the
  residual of the differential curve of the object and of a check star vs
  airmass, FWHM, sky, x, y and time (Theil–Sen slopes, Spearman ρ; option
  `plot_light_curve_residuals`, default on). Objects of interest take an
  optional `transit_duration` (hours, T14) for the eclipse window; the
  ±0.05-phase default covered the whole HAT-P-20 night.

- **Readout modes the headers do not name** (MaxIm DL's `Fast` / `Normal` /
  `Slow` in `READOUTM` of QHY frames, or no `READOUTM` for a camera with
  selectable modes): new override `readout_modes` in
  `calibration_plan.yaml` (`[{camera, mode, from, until}]`,
  `camera_specs.parse_readout_mode_rules`); otherwise such a setup joins the
  one setup of the same camera, binning, gain and offset with a named mode
  whose bias level agrees (bias, else the shortest darks; within 5 times the
  noise). Columns `assumed_settings` / `assumed_readout_mode`, report notes
  for setups left alone. The dark finder (`fetch_dataset`,
  `fetch_missing_calibrations`, `dark_needs`, `bias_needs`:
  `readout_mode_rules`) uses the rules and otherwise accepts darks of any
  mode for these lights. So darks taken later in the right mode (e.g. by
  OST_OCS) calibrate old MaxIm data.
- **Calibration requests for OST_OCS**
  (`reduce.grouping.requests.write_calibration_requests`, written by
  `archive_pipeline/2_classify_and_group.py` as
  `calibration_requests.json`): the bias / dark series of
  `missing_calibrations` as a JSON request file (`ost-calibration-requests`,
  `schemaVersion` 1; format in `ost_observatory_control_system`,
  `docs/schnittstellen/kalibrierauftraege_v1.md`). OST_OCS takes them
  unattended at the observatory. Unknown values are `null`, never NaN.
- **Column `uncertain` in `missing_calibrations.ecsv`**
  (`plan.uncertain_settings`) and a report line per setup: settings the
  headers do not give reliably, i.e. missing gain / offset / set point,
  MaxIm DL's `Fast` / `Normal` / `Slow` instead of the QHY readout mode
  (its `GAIN` / `OFFSET` are the driver settings and stay trusted), no
  `READOUTM` for a camera with selectable modes, an unknown camera. OST_OCS takes such
  requests only after a person has corrected them.
- **Sky gradients matched before stacking** (`stack_background`, default
  `"gradient"`; `ReduceConfig`, `run_reduction`, archive `StackSettings`,
  `combine_images(match_background="gradient")`): besides the sky level,
  the large-scale sky shape of every frame relative to the weighted mean
  frame (moon, light pollution, twilight, thin clouds) is fitted on frames
  binned to about 512 px (2-D polynomial, degree 0–4 by cross-validation,
  stars and objects of the mean masked) and subtracted, as Siril's
  background extraction on a sequence, but stars and objects drop out of
  the difference and stay untouched, and the gradient all frames share
  stays in the stack. Synthetic frames with own gradients: the step at a
  band masked in a third of them falls from 0.19 to 0.03 σ, a median stack's
  sky error from 1.1 to 0.36 σ. PN ARO 121 Hα (45 frames, gradients up to
  2 σ of a frame): 4 % less pixel noise in the stack; HAT-P-20 V (173
  frames): unchanged, +27 % stacking time. Header `BGMATCH`, `BGGRADN`,
  `BGGRADMX`. `"level"` restores the previous behaviour.

- **Automatic gradient removal for colour images**, like Siril's
  background extraction (`imaging.background.fit_gradient`,
  `remove_gradient`): new method `rbf` (thin-plate spline through the sky
  tiles, as Siril's RBF interpolation), now the default; the spline
  smoothing and the polynomial degree (`gradient_smoothing`,
  `gradient_degree` = `"auto"`) are chosen by cross-validation over the sky
  tiles (simplest model within one standard error of the best; a constant,
  i.e. no correction, when there is no gradient). The mask is found again
  after a stiff first fit (polynomial up to degree 2) and then includes
  objects at the border, which the old second pass took for sky with a
  flexible model (a nebula at the border: 91 % kept instead of 0 %).
  PN ARO 121, Hα: the flat ring (6 sky σ) is removed, a polynomial of
  degree 4 leaves it. The log lists method, choice, sky tiles and model
  amplitude per filter (`gradient`). `ColorSettings.remove_gradient` is now
  `"auto"` by default (removed unless objects cover more than 70 % of the
  sky tiles, then a hint); `True` / `False` as before.

- **Banding removal for colour images** (`ColorSettings.remove_banding` =
  `"horizontal"`, `"vertical"` or `"both"`; `imaging.remove_banding`), like
  Siril's "Canon Banding Reduction" but without `amount` / `sigma` to tune:
  per filter, before the gradient removal, the sky level of every row /
  column (stars and objects masked, outliers clipped, the profile of the
  other direction subtracted first) minus a robust polynomial of
  `gradient_degree` is subtracted. Bands of any width go (Uranus 2021,
  QHY600: column bands hundreds of pixels wide, a colour in every filter),
  the smooth gradient stays for `remove_gradient`. Without the option the
  log reports the banding strength per direction (`banding_strength`:
  `fine` and `broad` stripe amplitude in units of the sky noise and the
  `coherence` of the broad bands along the lines) and the hint names the
  setting for fine stripes above 0.04 and broad bands above 0.06 that are
  the same along the whole lines (the projection of a flat ring is not, and
  a 1-D correction of it would leave stripes). 1.5–3 s per bin-2 stack.

- **Crop of poorly covered edges** (`crop_to_common_field`): with an
  `UNCERT` extension, pixels with more than twice the median uncertainty
  (fewer than about a quarter of the frames, edges of a drifting series)
  count as outside, like masked ones. Uranus 2021: the noisy strips of 83
  rows and 62 columns along two edges are gone.

- **Stacks on moving objects** (planets, Moon, minor planets, comets;
  `reduce.registration.moving_object`): besides the stack on the stars a
  second stack on the object, `stacks/<target>/on_object/` in the archive
  pipeline (`StackSettings.moving_objects`; planets and the Moon by the
  target name), `<output>/on_object/` with `reduce_main(moving_object=...)`.
  The frames aligned on the stars are shifted by the object's motion to one
  reference time for all filters (no colour fringe). Astrometric positions
  from JPL Horizons (the table is read by hand, astroquery shifted the
  columns of periodic comets); planets and the Moon fall back to astropy
  offline (corrected for the 20" of annual aberration in its GCRS
  positions, a few arcsec off). Without an ephemeris a warning, never a
  crash; the star stack is always written. The object stacks carry the
  object's track (`MOVPX`/`MOVPY` at the reference time, `MOVX1`…`MOVY2`
  at the first / last frame).

- **Composite of a moving object** (`moving_object.composite_stack`): the
  object and its moons from the object stack, stars and sky from the star
  stack, in `stacks/<target>/composite/` (`StackSettings.moving_object_composite`)
  or `<output>/composite/` (`reduce_main(moving_object_composite=...)`),
  both on by default. Co-moving sources are those sharper in the object
  stack than anywhere along the track in the star stack (plus the target,
  searched around the ephemeris position), away from the edges; they are
  taken with their trail in the star stack and a margin of one FWHM, the
  seam feathered and the sky matched. Uranus 2021-11-09: planet and moons
  sharp, stars sharp (also the faint ones, which are displaced in the
  object stack of a filter whose frames are not centred on the reference
  time).

- **`unknown_temperature_policy`** (`PlanSettings`, archive pipeline
  `2_classify_and_group.py`) for frames without a sensor temperature (no
  `CCD-TEMP` / `SET-TEMP`, e.g. SBIG STF-8300). `"match_any"` (default):
  bias / darks of the same camera setup at any temperature when none of the
  same temperature cover the exposure times; same-temperature sets still
  win, every such choice is a warning in the unit notes and the report.
  `"exclude_lights"`: such lights are not reduced. Before, they only got
  calibration frames that also lacked a temperature.

- **Fallback for frames ASTAP cannot solve** (`shift_method="wcs"`): such a
  frame gets the WCS of a solved frame of the same camera setup (camera,
  frame size, binning; closest in time first), mapped through the
  star-pattern similarity transform between the two (astroalign;
  `wcs_align.transfer_wcs`, header `WCSSRC` names the donor). It is then
  reprojected like the others. NGC 7789, SBIG ST-8 (0.13 degree field, about
  half of the frames unsolved): against the frame's own ASTAP solution 1 px
  or less with a donor of the same night. Frames still without a WCS are
  skipped as before but no longer solved a second time in the workers (up
  to three ASTAP runs each).

### Changed

- **Registration memory**: one alignment worker needed 160–225 B per
  pixel of the reference grid (10–14 GB on a 61 Mpx QHY600 bin-1 grid;
  bin-2 frames onto a bin-1 reference ran a 62 GB laptop out of memory).
  Now ~100 B (~55 B for bin 2 onto bin 1): `wcs` reprojects in row
  strips (`wcs_align.reproject_in_strips`, same pixels) and reads only the
  reference header; `aa_true` warps the bad-pixel mask with
  `scipy.ndimage.affine_transform` (`shifts.warp_nearest`; skimage has no
  fast path for nearest neighbour and built full coordinate arrays). The
  worker count follows the free memory and the reference grid
  (`align.alignment_workers`), with a note when it is lowered.

- **Registration: one backend contract for every method**
  (`reduce.registration.backends`): each `shift_method` is an
  `AlignmentBackend` (`prepare`: shifts or plate solutions, frames that
  fail are skipped up front; `apply`: frame on the reference grid plus a
  `FrameTransform`), and one worker (`align_frame`) writes the frame and a
  YAML per frame with the same keys for every method (`method`, `source`,
  `reference`, `dx_pix`, `dy_pix`, 3×3 `matrix`, `flip`, extras); header
  `ALIGNMTH`. The old `apply_*` functions are thin wrappers.
- **Every method puts the frames on the reference pixel grid**: the
  translation methods (`own`, `skimage`, `aa`) no longer trim to the
  overlap but write the reference shape and WCS with NaN, masked pixels
  where a frame has no data (`skimage` / `own` move by whole pixels without
  resampling, `aa` sub-pixel, bilinear). `reduce_main` no longer pads the
  stacks with `make_big_images` before aligning them across filters (the
  helper stays). Use `crop_to_common_coverage=True` for the trimmed
  frames of before.
- **`skimage` shift workers are limited by the available memory**
  (`core.parallel.workers_for_memory`): the masked phase correlation needs
  about 7.6 GB per worker on a full QHY600 frame; four workers ran a 62 GB
  machine out of memory and the run ended without an error message.

- **Calibration plan report** (archive pipeline step 2, `grouping_report.txt`):
  starts with how many lights are reduced; units grouped as ready, partly
  complete and waiting for calibration frames, each with what is missing
  and for how many lights; per target the number of reduced lights;
  sessions as aligned columns. `report_lines(plan, compact=True)` for the
  terminal shortens the flat notes and does not repeat the blocking
  reasons. `missing_calibration_lines` groups the series to take per camera
  setup and shows settings missing in the headers as `?` instead of `nan`.

- **One spelling per filter** in the grouping, the masters, the reduced
  frames and the stacks (`setup_keys.canonical_filter_spelling`):
  `H alpha` / `H_alpha` / `Ha` -> `Halpha`, `O III` -> `OIII`, `S II` ->
  `SII`, also `Hbeta`, `NII`, `Clear`; broadband letters keep their case.
  Before, each spelling was a filter of its own (own flats, own stacks).
  The staged frames get the canonical `FILTER` (raw cache untouched). A
  plan with old spellings stops `3_reduce_and_stack.py` with the request to
  run step 2 again (its flats would otherwise not match).

- **Frames without gain / offset in the header** join the setup of the
  other frames of their camera (same binning and readout mode) when there
  is exactly one such setup; the report and `calibration_groups.ecsv`
  (column `assumed_settings`) name the assumed values. Before, a missing
  `OFFSET` split one session into two units with separate calibration.

- **Camera ids independent of the spelling**: vendor, "CCD", "Camera",
  "Pro" and parenthesised parts are ignored (`ZWO CCD ASI2600MC Pro(2600)`
  = `asi2600`; `SBIG ST-8 3 CCD Camera` = `ST-8` = `st-8`, before
  `sbig-st-8`). The archive's canonical camera and filter names
  (`instrument_normalized`, `filter_normalized`) are kept in the manifest;
  the camera name is the fallback when the header has none or a generic
  one. Before, one ASI2600 gave two cameras, sessions and units.

- **The archive's frame type is trusted** (`classify_frame_checked`): the
  manual classification, else the effective type (manual, name rule, or
  header and ML classifier agreeing; new manifest column
  `exposure_type_effective`, filled by `1_fetch.py`). The image statistics
  decide only without one (archive `UK`, local data). When they disagree
  the archive type is kept, the plan report warns and
  `calibration_groups.ecsv` names the statistics' type (column
  `type_conflict`). A spectrograph frame stays spectroscopy unless the
  archive calls it bias / dark (a spectrum is a "light" in the archive), an
  over-exposed light / flat stays `saturated`.

### Fixed

- **Memory of the background plots**: every diagnostic plot ran in its own
  child process, without a limit; the per-epoch calibration plots of a
  multi-epoch run started dozens at once (NGC 6819, 22 frames: 13 GB, the
  memory guard stopped NGC 7789 with 40 frames). At most
  `MAX_PLOT_PROCESSES` (4) run now, and below 2 GB available memory a new
  plot waits for a running one (same run: 4 GB, same run time).
- **Reduction memory without flat field**: a unit reduced without a flat
  (e.g. flats without matching darks) got a full-size unity flat, and every
  light its own copy of the pixel mask, per frame; all tasks are queued at
  once, so 204 QHY600 2x2 frames held 21 GB before the first one was
  reduced (the job was killed by the OOM killer without a message). Now
  one unity flat per filter and one mask per frame size (peak 10 GB).
- **Light-curve outliers: deep eclipses** were flagged when only their
  core is beyond the clip (11 points of the MGAB-V1289 primary eclipse at
  35 s cadence, split by a missing epoch). A faint run is now measured with
  its flanks beyond 2σ (`OUTLIER_FLANK_SIGMA`) before it is compared with
  the 15-min limit.
- **Frame quality JD from `DATE-OBS`**: `frame_quality.ecsv` read only the
  `JD` keyword (MaxIm); N.I.N.A. frames had `jd = nan`, and the archive
  light curve reported "0 night(s)".
- **Object without a position**: when the name cannot be resolved (CDS
  down) `Observation` stops with a message naming `ra_object` /
  `dec_object` instead of "Cannot create a SkyCoord without data".
- **Aligned frames got the reference's observation time** (since the
  backend contract above, unreleased): the reference WCS put on every
  aligned frame carried the reference's `DATE-OBS` / `MJD-OBS`, which
  `CCDData.write` copied over each frame's header — all epochs of a light
  curve at one time. The WCS now goes on without its time keywords
  (`fits_headers.wcs_without_observation_time`).
- **Aligning the filter stacks deleted the results** (`align_images`,
  N2 two-pass with `aa_true` / `wcs` and without `debug`): the input
  directory was removed after alignment, but the stacks are aligned inside
  the output directory. The input is no longer removed when it is the
  output directory or one of its parents.
- **`shift_method="own"` misaligned every frame by 2 px** in both axes (an
  index correction of ±2); stacks made with `own` were blurred.
- **Failed shifts flagged good frames as outliers**: NaN shifts entered the
  running median of `detect_outlier`, and a window longer than the series
  flagged the ends of a drifting short series. Failed frames are now
  skipped and reported.
- **`aa_true` stopped the whole alignment** on a frame without an
  uncertainty array.

- **Sensor temperature of ZWO ASIImg frames** (`manifest.asiimg_temperature`):
  ASIImg writes `CCD-TEMP = 0`; the temperature now comes from the file
  name (`Light_ASIImg_120sec_Bin1_21.6C_...`), unknown without one. Before,
  an uncooled frame at 22 °C counted as 0 °C (NGC 7635, 2020-09-15).

- **Darks with cosmic rays taken for lights** (`classify_frame`): a frame
  whose header says dark / bias stays one when its "stars" are sharp (no
  light at 2 px from the peak: cosmic rays, hot-pixel clusters). SBIG ST-8
  darks of 100 s (BACHES night 2022-01-17) had 11-13 such sources and
  became lights of a target of their own. Star fields keep 87-100 % of
  their sources; statistics column `stat_n_extended`.

- **Frame flux factors of stacks with mixed exposure times**
  (`quality.frame_flux_scales`): the stars came from the frame with the
  largest weight, with FWHM weighting often a short exposure. Its "stars"
  were mostly cosmic-ray hits and hot pixels that the other frames lack, so
  the long frames got factors of 10-20 (Uranus 2021, R: 1.7 s and 30 s
  frames, noisy stacks, wrong sky level). The reference is now the best
  weighted of the longest exposures, and the stars must stay unsaturated in
  the longest exposure. Frames shifted onto a moving object (`MOVDX` /
  `MOVDY`) are measured where their stars are (factors up to 122 before).

- **Archive dark / bias finder for lights without a sensor temperature**:
  the request sent `NaN`, which is no JSON, and `1_fetch.py` stopped. Now it
  searches frames of any temperature (also those the archive keeps as
  unknown, -999), matching `unknown_temperature_policy="match_any"`, with a
  warning in the fetch report; the run closest in time is taken as before.
  The log says "at unknown temperature" instead of "at nan C".
- **Hang after a parallel step** (0 % CPU, `Pool.join` waiting forever, seen
  in `3_reduce_and_stack.py`): the worker pools of the `Executor` meant to
  use "spawn" but got "fork" whenever a plot process had started first (that
  fixes the global start method). A worker forked from a process with
  threads (tqdm's monitor, the pool's handler threads) can wait forever on a
  lock held at the fork; a replacement worker (`maxtasksperchild`) hung
  flushing stdout. The pools now always use a "spawn" context.
- **List of calibration frames still to take** (`missing_calibrations.ecsv`):
  one dark series per exposure time was listed, e.g. 18 series for flat
  exposures of 0.225-0.259 s (NGC 7380: 32 series). Now one series per
  setup, the longest exposure without darks; with a bias the reduction
  scales it to every shorter one. The bias series is required when that
  scaling is needed (not covered by the exposure tolerance).
- **Bias outside the calibration window**: like darks, the nearest bias of
  the setup is used when none lies within `calibration_window_days` (with a
  note); a bias taken later for old data (as the list above asks) was
  ignored before.
- **Frames processed by other software** (Uranus: Fitswork master darks
  uploaded to the archive as darks; two short ones were even classified as
  lights) stopped the master build with "Multiple bit values detected".
  Floating-point frames in a camera setup whose other frames are integer
  camera raw data are now excluded by the grouping, with a line in the
  report; the master build and the light reduction leave them out as well
  (plans made before; the lights count as skipped). A setup with float
  frames only is left alone.
- **Disk use of the archive pipeline stacking** (NGC 7789: disk full). The
  reduced frames are linked into the stack directory; header updates
  (quality, weights, rejection, pointing hint, WCS) went through the links,
  and when a header grew astropy rewrote the file, leaving a full copy in
  place of the link (58 GB of copies). They now update the link target
  (`fits_headers.update_path`). ASTAP's side files of every solve (`.bak`, a
  full copy kept by `-update`, plus `.ini`, `.wcs`) are removed (15 GB had
  piled up); for a frame solved in place only those written by the run.
- **Frames with `FOCALLEN = 0`** (old SBIG ST-8 frames) stopped the
  alignment with `ZeroDivisionError` (`Image.calculate_field_of_view_etc`).
  A focal length counts only if positive; without one the field of view
  comes from the header WCS, else from the focal length of the telescope
  (`TELESCOP` in the telescope catalog), else 3454 mm as before, now with a
  warning.
- **Blind plate solves while stacking** (frames without OBJCTRA/OBJCTDEC,
  e.g. SBIG STF-8300: ASTAP searched the whole sky, up to 300 s per frame).
  The ASTAP search centre now also comes from `RA`/`DEC` or an existing WCS
  (`wcs.pointing_from_header`), and the archive pipeline gives frames without
  any pointing the target position of the plan before the alignment
  (`add_pointing_hints`, OBJCTRA/OBJCTDEC with a comment): ASTAP then
  searches 3 degrees around it.
- **Stacking frames with and without a JD header** (e.g. QHY600M and SBIG
  STF-8300 frames of one target) stopped with `TypeError: '<' not supported`
  when the alignment sorted by the mixed `jd` column. It now sorts by JD,
  else `DATE-OBS`, else `MJD-OBS` (frames without any time last), and the
  reduction writes `JD` (start of exposure) into frames that had none.
- **Reduction of frames without a sensor temperature** stopped with
  `KeyError: 'ccd-temp'` (`get_instrument_info`). The temperature is now
  read from `CCD-TEMP`, else `CCDTEMP` / `TEMPERAT`; without any it is
  unknown (warning) and the dark current comes from the camera defaults.

## [0.9.0] - 2026-11-19

Calibration keeps working when CDS in Strasbourg is down: VizieR and Simbad
queries go to the US mirrors, Gaia XP and Gaia DR3 come from the Gaia
archives (ESA, else ARI Heidelberg), object names resolve via Simbad or
NED, and error answers no longer pass for empty fields. AAVSO VSP works
again (new address) and can take the comparison stars of any field.
Quieter terminal output for parallel extraction.

### Added

- **Calibration without CDS** (`ost_photometry.core.services`): when CDS
  in Strasbourg does not answer (VizieR, Simbad, Sesame, xMatch), VizieR
  and Simbad queries go to the US mirrors (`vizier.cfa.harvard.edu`,
  `simbad.harvard.edu`); one probe per run with a one-row query (a CDS
  that answers every request with 404 counts as down), a warning names the
  mirror. Catalogs the VizieR mirror does not serve (APASS, Gaia, SDSS) and
  error answers of VizieR (HTTP errors, `QUERY_STATUS` ERROR, which
  astroquery returns as an empty result) raise `CatalogUnavailable`
  instead of an empty field, so `auto` moves on. GaiaXP and the Gaia DR3
  cone of the cluster selection come from the Gaia archives then (ESA, else
  ARI Heidelberg; same tables; synchronous queries with a timeout, since
  the asynchronous jobs of the ESA archive stop after 60 s). Known
  variables: VSX cone on the mirror instead of xMatch. `OST_PHOTOMETRY_VIZIER_SERVER` /
  `OST_PHOTOMETRY_SIMBAD_SERVER` fix a server without the probe.
- **`vsp_standard_fields_only`** (default `True`, as before): `False` makes
  `calibration_source="vsp"` take the AAVSO comparison stars of any field;
  with `True` (VSP `special=std_field`) VSP returns stars only in AAVSO
  standard fields.
- **Object names** resolve via Sesame, else Simbad (mirror), else NED
  (`services.resolve_name`); a name none of them knows gives a warning
  (it was silent).

### Fixed

- **AAVSO VSP**: the chart API moved to `apps.aavso.org`; the old address
  answers 403.

### Changed

- **Terminal output of parallel extraction:** the per-image messages of the
  worker processes are collected (`TerminalLog(quiet=True, label=...)`;
  warnings and errors are still shown, with the image label); instead there
  is a progress bar and one summary line per filter (images, stars per
  image). The calibrators per epoch are summarised (median and range) when
  there are more than three epochs (`report_calibrator_counts`).

## [0.8.0] - 2026-10-27

Magnitudes checked against Stetson's standards and Gaia synthetic
photometry, with the fixes that check required: mid-exposure times,
flux-conserving stacks and registration, PSF sky and grouping, APER radii in
FWHM with an aperture correction to the total flux, neighbour subtraction,
an errors-in-variables colour term, and the confusion of unresolved faint
stars measured and reported. Calibration catalogs: Stetson standards and
Gaia XP synthetic photometry, `calibration_source="auto"` by default.
Archive pipeline: flats per night and an illumination (sky flat)
correction. Colour images: green noise removal and weighted luminance.
Structured terminal output.

### Added

- **Structured terminal output:** `terminal_output.print_header`,
  `print_section`, `print_auto` (colour by content: problems yellow,
  results green, headings blue), `print_report` (indentation of report
  lines kept as levels), `print_done`, `progress_bar` / `progress_callback`.
  Progress bars (also of the `Executor`) start one level below the last
  message instead of at the line start; messages are written through
  `tqdm.write`, so they no longer land inside a running bar. New style
  `DETAIL` and context `terminal_output.quiet()`: per-frame messages
  (plate solving and WCS shift of every aligned frame) are shown only with
  `OST_PHOTOMETRY_VERBOSE=1`. The archive pipeline scripts use all of it.
- **Luminance mix and weight** for colour images: `luminance` is a filter or
  a weighted mix (`{"Clear": 0.7, "Ha": 0.3}`; `"RGB"` = the colour
  channels), for any palette; every component is scaled to the same sky
  noise before mixing. `luminance_weight` (0 ... 1) sets how strongly it
  replaces the lightness (1 = classic LRGB). In both colour scripts.
- **Green noise removal (SCNR)** for colour images, as Siril "Remove Green
  Noise" (`imaging.remove_green_noise`; `ColorSettings.green_noise_removal`
  = `average_neutral`, `maximum_neutral`, `maximum_mask`, `additive_mask`,
  with `green_noise_amount` and `green_noise_preserve_lightness`; off by
  default). With background neutralisation the sky is brought back to grey
  afterwards (SCNR clips the positive green noise of the sky). In the colour
  scripts of astro_imaging and the archive pipeline.
- **Illumination (sky flat) correction** (`reduce.illumination`, option
  `illumination_correction` in the archive pipeline `ReductionSettings` and
  in `reduce_main`; off by default): a smooth map per flat master / filter /
  camera / binning from the reduced lights (stars and objects masked)
  divides them before registration. Removes rings and blotches of unevenly
  lit flats (OST daylight flats differ by ±1.5–2 % from day to day). Acts
  like a flat, so it also corrects star fluxes when the pattern is a flat
  error. Maps and PNG previews are written; frames get `ILLUMCOR`.
- **Colour images, gradient removal:** a detection that touches the frame
  border and covers more than 1 % of the frame is sky structure (gradient,
  flat residual), not an object, and the source mask is found again on the
  flattened image. Before, a bright flat residual along the border was masked
  as an object and stayed in the image (PN ARO 121, Halpha: 47 % of the frame
  masked; background structure ±3 % → ±0.5 % with `background2d`, box 1/12).
- **Stetson standards as calibration source; `calibration_source="auto"` is
  the new default.** `"Stetson"`: Stetson's and Landolt's standards of the
  Pancino et al. (2022) collection (UBVI, a few mmag, to V ≈ 18, resolved in
  clusters; variables and binaries removed). `"auto"`: the first of
  `calibration_auto_sources` (Stetson → APASS → GaiaXP → SDSS DR12) with at
  least `calibration_auto_min_stars` stars in every filter; SDSS filters u, z
  go to Gaia XP, g r i to APASS. The magnitude system follows the catalog used.
  Free Vizier catalogs (`vizier_dict`) stay available. Before: `"APASS"`.
- **`calibration_source="GaiaXP"`**: Gaia DR3 synthetic photometry
  (`I/360/syntphot`), all sky UBVRI and ugriz to G ≈ 17.65; bands only inside
  their validated range, BP/RP-excess blends dropped. Third in the `auto`
  order, before SDSS DR12.
- **Calibrator protection in the correlation** uses the same
  `calibration_auto_sources` / `calibration_auto_min_stars` as the
  calibration (before: the default order).
- **Objects of interest never calibrate, also when unidentified:** besides
  their photometry id, detections within `ooi_calibrator_exclusion_arcsec`
  (5″) of an object of interest are kept out of the zero-point fit, the
  light-curve calibrator set and the differential ensemble. Before, an OOI the
  correlation did not identify could enter as a calibrator.
- **`calibrator_max_confusion_bias`** (0.005 mag): calibrators with a larger
  `confusion_bias` are left out of the zero-point fit.
- **Confusion of unresolved faint stars (APER):** new column
  `confusion_bias` (mag): how much the typical star of that flux appears too
  faint in crowded fields with poor seeing. The light of unresolved faint
  stars in the aperture is skewed (most apertures hold less than the mean
  the annulus measures); the mean flux is unbiased, so magnitudes are not
  corrected. The log reports the offset for a star at S/N 20.
- **`poor_seeing_radius_aperture` / `poor_seeing_fwhm_arcsec`:** a smaller
  APER radius for images with FWHM above the threshold (default 4″; off by
  default). 0.7 FWHM reduces the confusion offset by about a third
  (NGC 7789, 5.5″). In the course scripts `c7/2_obtain_flux.py` and
  `n2/2_extract_data_supervisors.py`.

### Changed

- **Accuracy documented** (UNCERTAINTIES, "Accuracy"): magnitudes against
  Stetson's standards on five N2 nights with two cameras; flat within
  ±10 mmag in seeing ≲ 3″. The 30–60 mmag magnitude trend in a rich cluster
  at ≳ 4″ is confusion (median star too faint, mean unbiased): shown with
  400 stars injected with the image's own profile at random positions.
- **APER background noise factor at star-like positions:**
  `bkg_noise_factor` is measured with blank apertures ≥ 2.5 FWHM from every
  detected star (on the image with the neighbour model removed) and half
  their 16–84 % range, instead of apertures in the voids between stars and
  a MAD. The voids missed the confusion: on the NGC 7789 stack in 5.5″
  seeing injected stars scattered 1.5–3 × `flux_err` (std), now 0.8–1.3 ×.
  `background_noise_factor` is replaced by `background_noise` (dict with
  `factor`, `sigma`, `offset`, `p90`, `n`).

- **Observation times are mid-exposure** (`Image.jd`): `MJD_MID` / `DATE-MID`
  (stacks) or `JD` / `DATE-OBS` + EXPTIME/2; the start stays as
  `Image.jd_start`. Light curves, BJD_TDB, epoch pairing and the airmass all
  use the mid-time (the airmass already did, it now reads it from `jd`).
  Before, light-curve times were the exposure start, a shift of half the
  exposure time (and of up to hours for stacks).
- **APER radii in FWHM by default:** `radii_unit` is `fwhm` (default,
  1.0 / 2.5 / 4.0 × the image FWHM), `arcsec` (default 5 / 7 / 10) or
  `pixel`; radii left at `None` take the unit's defaults. Every frame and
  stack measures the same fraction of its stars. The limiting magnitude uses
  the measurement aperture unless `aperture_radius` is set.
- **PSF photometry, crowded stars:** the local sky is the clipped median of
  the annulus outside all detected stars, measured again on the residual
  image after a first fit (wings of the star and of neighbours removed);
  stars are grouped when a neighbour's wings reach the fit box (≥ fit
  half-width + 2.5 FWHM); fit weights from the background noise only, the
  star's photon noise and the sky error added to `flux_err`; positions
  bounded to 1 FWHM (`centroid_shift` column); saturated stars left out of
  the ePSF. Simulated stars with a 10× brighter neighbour at 2.2–4.5 FWHM
  were 270 mmag too bright, now within 2 mmag. `psf_group_wing_fwhm`
  (default 2.5, `None`: the old grouping) and `psf_residual_sky` (default
  True) trade accuracy for speed: the NGC 7789 stacks (FWHM 5.5″, rich
  cluster) take ~30 min per image with the defaults instead of ~2 min.
- **Aperture correction to the total flux** (growth curve to 6 FWHM, Moffat
  extrapolation, `aperture_correction_total`); before only to the annulus
  inner radius, which left 2–4 % seeing-dependent light out.
- **Neighbour light:** `neighbour_flux_fraction_<f>` and `blended_<f>`
  (> 1 %) in the epoch tables.
- **`aperture_masked_fraction`** is the masked fraction of the star's light
  (Moffat-weighted), not of the aperture area.
- **Intra-filter matching** uses pixel coordinates only when every frame
  lies on the reference grid (before: the median frame), else sky
  coordinates.
- **APER neighbour subtraction** (`aperture_neighbour_subtraction`, default
  on): the detected stars are modelled as Moffat profiles (image FWHM, β of
  the growth curve); sky and aperture are measured again with the
  neighbours removed (DAOPHOT style). In the crowded NGC 7789 stacks
  (FWHM 5.5″) faint stars were up to 50 mmag too faint against Stetson's
  standards.
- **CMD epoch mean in flux**, weighted by flux errors (free of the measured
  fluctuation), over the epochs with all filters; colour errors combined
  over the epochs (random part averages, common part does not). The
  weighted magnitude mean was −10 mmag biased at σ = 0.1 mag.
- **Common mode iterated:** the ensemble stars' zero points are refined
  until the offsets converge, so stars missing in some epochs leave no
  steps.
- **Light-curve outliers:** faint runs per night, up to 15 min (at least 2
  epochs) instead of a fixed 2 epochs; with a known ephemeris faint points
  in the transit / eclipse windows (phase 0 and 0.5 ± 0.05) are never
  flagged and the nightly normalisation uses the points outside them.
- **Cluster membership:** photometry is matched to the full Gaia cone, the
  quality cuts apply afterwards (a star whose own source failed them got a
  neighbour's membership).
- **Objects of interest** resolved by name move by their Simbad proper
  motion to the median observation time.
- **CMD reddening:** broadband `A_λ/E(B−V)` (Fitzpatrick 1999 integrated
  over the passband, 7000 K source) with `A_V = R_V·E(B−V)` and
  `A_B − A_V = E(B−V)` exactly, instead of the curve at the effective
  wavelength.
- **SDSS u, z** on SDSS catalogs get the AB offsets (u_AB = u − 0.04,
  z_AB = z + 0.02) when converted.
- **Colour term with errors in both axes** (method of moments: colour
  errors and the catalog error shared by Δ and the colour). Typical APASS
  errors biased T by +0.02 (B) / −0.01 (V).
- **`color_term_fit="auto"`** is decided once per filter over all epochs
  (no more mix of epochs with and without a colour term).
- **Isolated calibrators:** no detection within 10″ less than 5 mag fainter
  and ≤ 1 % neighbour light (`calibrator_isolation_arcsec`,
  `calibrator_isolation_dmag`, `calibrator_max_neighbour_fraction`).
- **APASS:** stars from a single night (`nobs` < 2) are dropped and band
  values without an error are NaN; Johnson R/I from r′, i′ convert the
  primed (USNO) system to SDSS r, i first (Lupton holds for SDSS).
- **VSX exclusion radius** 3″ (was 1″); Sloan filters use neighbouring-band
  colours (g−r, r−i, …) by default instead of B−V.
- **Shared zero point without extinction** (`per_night` / `ensemble` with
  `extinction_mode='none'`): warning, and the drift `k·(X − X_ref)` with the
  filter's typical k is part of the systematic error.
- **Second-order extinction:** default k″ follow the AAVSO sign convention
  (k″_B = −0.03, others 0; before +0.02 / +0.01); the colour is taken before
  the magnitudes are overwritten, mapped onto the standard scale
  (`C_std = a + b·C_inst` from the epoch's catalog stars), the catalog
  colour where the instrumental one is missing (`ext_second_order_<f>`
  marks stars with first order only); a k′ fitted from the calibrators is
  reduced by k″·C̄ so the k″ term is not counted twice.
- **Pairing warning** when the frames of one epoch are more than 2 % of a
  known OOI period apart.
- **Pixel scale from the WCS:** `Image.pixel_scale` comes from the header
  WCS and is updated when the WCS is solved, not from `XPIXSZ` /
  `FOCALLEN` (a frame resampled onto another binning kept the old pixel
  size, which put arcsec radii off by the binning factor).
- **Times per filter:** `calibrated_magnitudes_*.ecsv` gains
  `observation_jd_<f>` per filter; a light curve of filter `f` uses the time
  of its own frame, not the epoch's reference-filter frame. Older tables
  without these columns take the time from `epoch_meta.json` when it has
  `jd_by_filter`.
- **Folding:** `transit_time` is read as **BJD_TDB** (full JD such as
  `2459110.54167`, or an ISO date in TDB) instead of a UTC calendar date.
  Folding uses `bjd_tdb` only; rows without it are left out instead of being
  mixed with geocentric JD (up to 8.3 min apart). Reduced dates
  (`BJD − 2450000`) raise an error.

- **Stacks: flux scaling and clipping against the frames' own errors.**
  Frames are scaled to a common transmission measured from their stars
  (`reduce.quality.frame_flux_scales`), then matched in sky level, then
  clipped at 5 × `sqrt(σ_i² + (snoise·P)²)` (own σ, `P` the local star peak,
  `snoise` from the FWHM spread) instead of 5 MAD-σ of the frames, and only
  where at least 3 values remain. Header: `STKCLIP`, `SNOISE`, `TRANSMIN`,
  `FLXSCMIN` / `FLXSCMAX`, `NSCLSTAR`. The old clipping made bright stars
  0.3–0.5 % too bright in stacks of frames with different seeing.
- **Effective stack airmass:** `AIRMASS` of a stack is the airmass of the
  averaged flux (filter's typical extinction, `AIRMSEXK`), not the mean
  airmass.
- **Masked pixels inside stars** are filled from a local Moffat fit instead
  of the 5×5 median (before resampling and in the aperture sums): a masked
  core pixel cost up to 8 % of a star's flux at FWHM 3 px, now < 0.3 %.
- **Hot-pixel mask** relative to the median dark rate (2 e⁻/s or 5σ above
  it), so darks with a bias pedestal work.
- **Frames without flat** carry `FLATCORR = none` (stacks: `none` /
  `partial`); the photometry gets `no_flat_<f>` and a warning.

### Removed

- `aperture_scale_with_fwhm`, `aperture_fwhm_factor`,
  `inner_annulus_fwhm_factor`, `outer_annulus_fwhm_factor` (error with a
  hint): use `radii_unit='fwhm'` with the radii as FWHM multiples.

### Fixed

- **Header keywords of reduced frames and stacks without JD:** `MJD_STA`,
  `MJD_MID` and `DATE-MID` now come from `MJD-OBS` / `DATE-OBS` when `JD` is
  missing (archive frames), and `FILTER-S` knows the usual spellings (Bessell
  upper case, SDSS lower case / primed, "H alpha", "O III", "S II", Clear).
  Before, every stack of such data warned "MJD could not be added" and
  "Filter system could not be determined". New `calibration_parameters.filter_system`.
- **Archive pipeline: flats per night.** A mount session spans several
  nights when the camera stays mounted. All its nights got one flat master,
  the first of the equally certain flat sets, and the darks of the first
  night. Reduction units are now session × night × electronic setup; every
  night gets its darks and the flat set nearest in time among the candidates
  of the best category (notes give the distance when it exceeds a day).
  PN ARO 121: lights of 2026-03-03 had been calibrated with flats of
  2026-02-25 although flats of 2026-03-01 existed; rings and dust shadows in
  the stacks. Unit ids carry the night (`U01_<session>_N<night>`).

- **ASTAP on deep stacks:** the 16-bit copy maps the image with an asinh
  stretch in units of the sky noise (the linear map put the noise at
  1–2 ADU and ASTAP found no stars); a failed solve is retried with the
  100 / 50 brightest stars, and solutions whose axes differ in scale
  (> 0.2 %) or rotation (> 0.1°) are rejected (a skewed match put the stars
  of two filters 10 px apart).
- **Stacks keep the WCS** of the registration grid (`CCDData.read` moves it
  out of the header, so stacks had none and had to be plate-solved again).
- **Gaia cluster selection** with Gaia sources without proper motion
  (2-parameter solutions): their propagated positions were NaN and the
  match failed (`Catalog coordinates cannot contain NaN entries`); they now
  keep their catalog position.
- **AAVSO VSP:** the URL had a stray quote, sexagesimal positions failed to
  parse, missing bands were magnitude 0 and missing errors `None`, and only
  V was cut to the magnitude range.
- **Rolling smoothing** of the calibration moved stars of typical colour by
  ΔT·C_ref when only the colour term was smoothed.
- **`median_zp` with `extinction_mode='from_comparison_stars'`** used the
  tabulated k without fitting it.
- **astroalign registration with a scale** (other binning) did not conserve
  flux: values are now scaled by the pixel-area ratio like σ and the noise
  keywords. Area ratios within 1e-3 of 1 (plate-solution noise) are no
  longer applied in the WCS reprojection either.
- **L.A.Cosmic on undersampled frames** (FWHM < 2.5 px) removed star cores:
  stars are excluded from the detection and `objlim` is raised to 15.
- Flux-fallback light curves (Clear, no catalog zero point) had no RA/Dec
  and hence no `bjd_tdb`; positions now come from the frames' WCS.

## [0.7.0] - 2026-10-16

### Added

- **Differential light curves** (`analyze.post_processing.differential_light_curve`,
  `light_curve_differential=True`): per filter a quiet comparison ensemble
  (the quietest field stars of similar brightness to the OOI, all field
  stars rather than only catalog calibrators; robust preselection, then RMS
  without bad epochs) gives the common mode per epoch. `light_curves.ecsv`
  gains `mag_inst` / `mag_inst_err`, `ens_offset`, `ens_offset_err`, `ens_n`,
  `ens_scatter`, `dmag`, `dmag_err`, `dflux`, `dflux_err` and `is_ensemble`;
  differential errors carry no catalog term, and ensemble stars are measured
  leave-one-out. Candidates and members are listed in
  `tables/light_curve_ensemble.ecsv`. New plots `lightcurve_diff_jd_*` /
  `lightcurve_diff_folded_*` and `diagnostics/lightcurves/ensemble_qc_*`.
  On the HAT-P-20 test night the point-to-point scatter is 0.004 mag
  instead of 0.010 mag for `mag_cal_V`.
- **Global bad-epoch flags** `flag_epoch` / `flag_epoch_reason`
  (`ensemble_incomplete`, `transparency`, `ensemble_scatter`) from the
  ensemble common mode, drawn distinct from per-source outliers in all
  light-curve plots. Options `light_curve_ensemble_*` and
  `light_curve_epoch_*`.

- **Scintillation in the photometric errors** (`analyze.scintillation`,
  `scintillation_noise=True`): after the extraction every source gets the
  scintillation term of Osborn et al. (2015, eq. 7, `C_Y = 1.5`) in
  quadrature on `flux_err` / `mags_unc`; the photon / sky error is kept as
  `flux_err_phot`. Aperture from the new telescope catalog
  (`ost_photometry.telescope_specs`, `data/telescopes.json`: CDK20 and the
  mobile OST telescopes from the OST wiki; matched by `TELESCOP`, else
  `FOCALLEN`) or `telescope_aperture_m`; site altitude from
  `observatory_location`. On the HAT-P-20 test night the differential
  scatter was 1.3–2.5× the error bars without it.

### Changed

- **QHY readout mode not in the header (MaxIm DL):** `READOUTM` = `Fast` /
  `Normal` / `Slow` is MaxIm's exposure-tab setting, not the QHY driver
  mode. These labels (and a missing keyword) now mean an unknown readout
  mode; it was silently assumed to be "Extend Fullwell 2CMS" (reduction)
  or replaced by fixed 7.904 e⁻ / 1.292 e⁻/ADU (`camera_info`). New default
  `camera_noise_source="auto"` measures gain and read noise on bias and
  flat pairs for such data, else uses the OST measurements in the new
  `data/camera_measurements.json` (QHY600M, GAIN 0: 1.31 e⁻/ADU, read noise
  per binning). The saturation level comes from the catalog modes that
  agree with the measured values (2CMS modes: 62 386 ADU per native pixel,
  the ADC limit for 2x2 sums). The archive pipeline no longer splits
  electronic setups by these labels unless their bias levels differ. On
  the OST QHY600M data the catalog gain was 16 % too high (1.53 vs
  1.31 e⁻/ADU, photon noise 7 % too small relative to the signal) and the
  bin-3 read noise 50 % too high. On HAT-P-20 the final errors stay right
  (scatter / error 0.93–1.08); the empty-sky factor now carries the extra
  sky noise of the light frames (1.27–1.30, was 1.06–1.11 because the two
  errors hid it).
- **Isochrone fit with an age error** (`analyze.isochrone_fit`): fiducials
  with σ = max(IVW, 1.2533·σ_robust/√N) of the detrended colour scatter and
  a colour–magnitude covariance (was IVW or scatter, else 1.0); χ² as the
  Mahalanobis distance to the nearest isochrone point (was Euclidean
  nearest point); distance and reddening profiled as nuisance offsets with
  Gaussian priors and the data χ² scaled by χ²_ν (were added to every
  star's error bar); age from the parabola vertex and its 1σ interval from
  Δχ² = 1. `tables/cmd_isochrone_fit_*.ecsv` is always written with
  `age_err_lo` / `age_err_hi`, `chi_square_nu`, `delta_m` / `delta_e`,
  `m_m_fit` / `e_b_v_fit`; the info box shows them. Simulated 1σ coverage
  0.69–0.72.
- **CMD input:** epochs are averaged per star (was the first epoch;
  `load_cmd_table(epoch_id=...)` selects one), colour errors and the
  colour–magnitude covariance come from the joint calibration solution, and
  errors are loaded for the fit whether or not error bars are drawn
  (`do_error_bars` only draws).
- **Gaia cluster membership by extreme deconvolution:** with the Gaia
  errors and correlations (`pmRApmDEcor`, `PlxpmRAcor`, `PlxpmDEcor`, now
  queried) the mixture is fitted by XD (Bovy et al. 2011, own EM in log
  space; astroML's `XDGMM` produced NaN on wide fields when stars far from
  every component underflowed all responsibilities) and each star's P_mem
  uses its own covariance. 2–5 components are chosen by BIC (two were not
  enough for a wide field: the field took both and up to 28 000 of 34 000
  stars came out as members); the cluster is the component with the
  highest density at the Simbad (μ, ϖ). Option value `xd` requires the
  errors. In simulations the plain GMM either absorbed half of the field or
  lost the faint members; XD keeps 91–94 % of them at 3 % contamination.
- **Light-curve errors with a stated meaning:** `mag_err` is what changes
  from point to point (`err_cal_rand` ⊕ the new `err_cal_epoch`), the new
  `mag_err_sys` the offset common to all points sharing the calibrators
  (`err_cal_common`; `err_cal_sys` is split into the two, a zero point shared
  by a night or an ensemble is common, `shared_by_epochs` in
  `calibration_epochs.ecsv`). Colour rows use colour errors of the joint
  solution (`err_cal_*_B-V`) instead of adding correlated magnitude errors
  in quadrature. `apply_nightly_zero_point` skips flagged points and writes
  the error of the night median (`night_norm_err`, replaces `mag_err_sys`).
- **Differential ensemble error:** the common-mode error includes the
  members' excess scatter (`1/√Σw`) and a Birge factor from the members'
  scatter about it (the quietest stars underrate their excess); was the
  photometric error of the mean only. `excess_rms` uses `mean(σ²)` and
  `ddof=1` instead of the median error.
- **Outlier flags** use residuals normalised by `√(σ² + s²)` (a point with
  a large error is no longer clipped for it); a MAD of 0 flags nothing
  (flagged every point off the median).
- **Flux fallback (Clear):** analytic relative fluxes against the weighted
  leave-one-out common mode of the field (`relative_flux_light_curves`)
  replace the Monte Carlo `quasi_flux_calibration_*` /
  `flux_normalization_*` functions (removed; missing errors became
  10⁻⁶·flux). `ImageSeries.get_flux_array(return_ids=True)`.
- **Limiting magnitude** is shifted to the table magnitudes by the measured
  aperture/table flux ratio of bright isolated stars (was the aperture flux
  of a radius-r aperture against aperture-corrected / PSF magnitudes).
- **Difference images:** HOTPANTS `-ig` from the image unit (`EXPTIME` for
  e⁻/s, `EGAIN` for ADU; was 1), science σ as `-ini`; both backends write
  the difference σ as `UNCERT`. The Alard–Lupton kernel fit is weighted by
  1/σ.
- **Calibration fits with honest errors** (`analyze.calibration.statistics`,
  used by `linear_fit`, `median_zp`, derive-transform): calibrators weighted
  by instrumental + catalog (`err_std_*`, 0.02 where missing) + colour +
  intrinsic scatter σ_int solved for χ²_ν = 1 (fits were unweighted with
  `ddof=0`); with χ²_ν < 1 and ≥ 10 calibrators the catalog errors are
  scaled down instead (`catalog_error_scale`, APASS B errors are about
  twice the scatter); with clipping the target χ²_ν is the truncated-normal
  variance (0.91 at 2.5σ); colour term fitted around the mean colour; clipping on
  normalised residuals; Student-t factor when σ_int is estimated; n < 5
  flagged `few_calibrators`. Simulated 1σ coverage 0.68–0.70.
- **Error columns:** `err_cal_rand_*` (independent per star) and
  `err_cal_sys_*` (common to the epoch: ZP, T·C, cov, `zero_point_sys`,
  extinction σ_k·ΔX) besides the total `err_cal_*`; all calibrated filters
  are solved jointly (`m = A⁻¹(i+Z)`), so (1 + T) factors and the colour /
  magnitude correlation are included. New `tables/calibration_epochs.ecsv`
  (ZP, T, errors split into photometric / catalog parts, σ_int, χ²_ν,
  `catalog_error_scale`,
  calibrators, flags per epoch and filter).
- **Groupings:** `per_night` combines per-epoch fits by GLS with full
  covariance (the catalog part of the same calibrators no longer averages
  down; Birge ratio; epoch scatter as `zero_point_sys`; was independent IV
  means with cov = 0); `ensemble` fits per-star means of the
  extinction-corrected epochs (each star once; was all epochs stacked);
  `fixed` is implemented (known colour terms from
  `transformation_coefficients_dict`, also in the OST `Tcs` format; zero
  point per epoch; it always raised before). Rolling smoothing keeps the
  covariance and adds the epochs' scatter about the smoothed zero point.
- **Presets** `linear_fit_per_night`, `linear_fit_per_night_extinction`,
  `linear_fit_ensemble` use the linear path with their grouping
  (`derive_transform_from_data=False`; the derive path ignored grouping and
  extinction). `derive_transform_from_data` requires `per_image`.
- `uncertainty_mode`: `fit_errors` (default) and `monte_carlo` (ZP/T drawn
  per epoch, flux and catalog colour per star, joint solution;
  `cal_low_snr_<f>`). `both` (double-counted the instrumental error) and
  `flux_monte_carlo` (dropped ZP/T errors) are removed.
- Aggregated site extinction errors include the night-to-night scatter of
  k; the comparison-star extinction fit uses a fixed star set and a clipped
  median per epoch.
- **Stacks and master frames propagate the frames' uncertainties**
  (`reduce.weighted_combine.combine_images`, replaces `ccdproc.combine` for
  bias, dark, flat, stacks and the camera combination): mean
  `σ² = Σw²σ²/(Σw)²`, median `k(n)·n/(Σ1/σ)²` (k = 1.35 for n = 3 … π/2),
  sum. Before, σ was the scatter between the frames: 0 where one frame
  covered a pixel, biased low for few frames, inflated on stars by seeing
  changes, and without the median factor. Frames without uncertainties (raw
  bias) still use the scatter, now with `ddof=1`. Integer raw frames are read
  block-wise with their `BZERO`/`BSCALE`.
- **Registration resamples the variance** with a linear kernel (masked σ
  filled first) and scales it by the pixel-area ratio k:
  `σ = √(k·interp(σ²))`. WCS reprojection multiplied σ by k (errors 2× too
  small from bin 2 onto bin 1) and astroalign warped σ bicubically (negative
  σ possible). `SATLEVEL` × k, `RDNOISE` × √k and `PIXAREAR` are written.
- Stack headers: `MJD_MID` / `DATE-MID` and `AIRMASS` (with `AIRMSMIN` /
  `AIRMSMAX`) are weighted means over the frames; `RDNOISE` of median stacks
  includes the median factor.
- Frames reduced with darks that carry the bias get the dark shot noise of
  warm pixels and amplifier glow; cosmic-ray pixels interpolated by
  L.A.Cosmic get the σ of their neighbourhood.
- The photon-transfer gain uses neighbouring-pixel differences of the flat
  pair (a changing twilight gradient lowered the gain); clamped camera
  curves warn.
- **APER sky and errors** (`analyze.photometry_quality`): the sky is the
  3σ-clipped median of the annulus with all detected stars masked (was the
  unclipped annulus mean, about −40σ for an 8× brighter neighbour in the
  annulus in simulations; now < 0.2σ). The flux error replaces the
  background part of the map error by the empty-sky measurement
  `bkg_noise_factor` (about 400 sky apertures per image measured like
  stars) and includes the median's (π/2) variance. `background_estimate_simple`
  and the helpers `compute_aperture_photometry_uncertainties` /
  `sky_subtraction_error` are removed.
- **Saturation:** stars with a pixel within the measurement radius at
  `saturation_fraction` (0.9) × `SATLEVEL` of the frame before the 2D
  background subtraction are `saturated`; they are never calibrators or
  differential-ensemble members and are drawn as flagged points
  (`flag_saturated` in `light_curves.ecsv`).
- **Aperture correction per image** to the annulus inner radius from bright
  isolated unsaturated stars (`aperture_correction`,
  `aperture_correction_err`), for APER and PSF.
- **PSF photometry:** local background (annulus 2.8–4 FWHM) on by default;
  `flux_err` scaled by `√max(1, reduced_chi2)`; `reduced_chi2`, `local_bkg`
  kept. The `strict_cleaning_epsf_results` option is removed (invalid
  errors are always dropped).
- **Faint stars with non-positive net flux are kept** (`nonpositive_flux`,
  magnitude NaN) instead of being dropped (flux light curves of faint
  sources were biased upward).
- Masked aperture pixels get σ from their neighbours plus the neighbours'
  spread; calibrators with more than `calibrator_max_masked_fraction`
  (0.05) of the aperture masked are excluded.
- Per-filter quality columns `<name>_<filter>` (`saturated`,
  `nonpositive_flux`, `aperture_masked_fraction`, `flux_err_phot`,
  `reduced_chi2`, `local_bkg`, `sky_sigma_map`, `bkg_noise_factor`,
  `aperture_correction*`) in the epoch tables.
- New `docs/UNCERTAINTIES.md`: error model and validation.
- **Missing `AIRMASS` is computed, not 1.0:** `Image.air_mass` is `None`
  without a usable header value; the extraction step computes it at
  mid-exposure from the WCS centre (else `OBJCTRA`/`OBJCTDEC` or NINA's
  `RA`/`DEC` in degrees), JD and `observatory_location`
  (`extinction.airmass_for_image`, `fill_missing_airmass`). Epoch tables and
  the calibrator use NaN instead of 1.0 when nothing is known. The image
  centre now also reads NINA's `RA`/`DEC` (it fell back to 0/0).
- **Colour of the colour term:** a filter's colour comes from calibrated
  magnitudes only when both colour filters are calibrated in that epoch,
  else from the catalog colour (with `err_std_*`), else NaN; never from
  instrumental magnitudes, which carry the zero-point difference of the
  two filters. A colour term of 0 needs no colour (stars missing in the
  other filter are no longer NaN). New column `cal_color_source_<f>`.
- **No silent error floors:** `weighted_linear_fit` leaves out points with
  non-finite or non-positive weights and returns NaN errors for
  underdetermined fits (was weight 1 and errors 0); the per-night
  inverse-variance combination drops epochs without a finite σ (the
  `inverse_variance_min_error` floor is removed); magnitude-system
  conversions give NaN errors where an input error is missing (was 0);
  the differential ensemble ignores sources without errors.
- Lupton/Jester SDSS→Johnson errors include the published scatter of each
  relation; U is propagated from u, g, r (`johnson_u_from_sloan_ugr`
  replaces `johnson_u_from_sloan_ug_and_b`).
- Phase bins of folded light curves leave out flagged points and use the
  inverse-variance mean; the bin error is the propagated error or, for
  n ≥ 3, the scatter of the mean if larger (never 0).
- Colour light-curve rows inherit `flag_outlier` and `flag_epoch` of both
  filters; the differential product is now built before the colour rows.
- Stacks and reduced frames write `GAIN` as electrons per data unit
  (EXPTIME for e-/s) instead of the raw `EGAIN`; a camera gain setting in
  `GAIN` is kept as `GAINSET`.
- Images without an uncertainty extension get per-pixel errors from the
  frame's sky scatter and the source photons (APER crashed, PSF raised).
- `PipelineConfig` rejects values outside an option's allowed set and warns
  about unknown option names (both were silently accepted).
- Track flux arrays: an id that occurs twice in one image is NaN for that
  image with a warning (the last row won silently).

### Removed

Old behaviour that gave wrong values was removed rather than kept as an
option. Scripts that use these names need the replacement given here.

- `PipelineConfig.strict_cleaning_epsf_results`: rows with non-positive
  flux stay in the tables, flagged `nonpositive_flux_<f>`.
- `uncertainty_mode="both"` (counted the instrumental error twice) and
  `"flux_monte_carlo"` (dropped the zero-point and colour-term errors):
  use `fit_errors` (default) or `monte_carlo`; the old names raise a
  `ValueError` that says so. `propagate_fit_errors` and
  `propagate_flux_monte_carlo` are gone (`monte_carlo_errors`).
- `apply_derive_transform_epochs` / `apply_derive_transform_to_table`: the
  derive-transform fit now feeds the standard joint apply
  (`CalibrationEngine.apply`).
- `inverse_variance_min_error` of the per-night combination: replaced by
  the GLS combination of `analyze.calibration.statistics`;
  `set_fixed_coefficients` is `set_fixed_color_terms`.
- `calibration.quasi_flux_calibration_*`, `calibration.flux_normalization_*`
  and `prepare_time_series_data` (Monte Carlo flux fallback): use
  `post_processing.differential_light_curve.relative_flux_light_curves`;
  `build_light_curves_table_from_flux` takes `(flux, flux_err, …)` arrays
  instead of a distribution.
- `cmd_prepare.fiducial_fit_sigma` / `weighted_chi_square`: the isochrone
  fit lives in `analyze.isochrone_fit`.
- `johnson_u_from_sloan_ug_and_b` (counted g twice): Lupton U is propagated
  from (u, g, r).
- `compute_aperture_photometry_uncertainties` / `sky_subtraction_error` and
  the unclipped APER sky: the aperture photometry uses the clipped-median
  sky with the empty-sky noise factor.
- The silent readout-mode default "Extend Fullwell 2CMS" for QHY frames
  without the driver mode (see Changed).
- The `astroML` dependency (only briefly used for the Gaia membership).

### Fixed

- **Stacks of frames from different nights were noisy:** the per-pixel 5σ
  clipping kept the frames with the brighter sky in some pixels and rejected
  them in others, so the sky difference became pixel-to-pixel noise (T CrB,
  Clear, 3 + 10 frames from two nights: 2.9× the propagated σ, sky +12 %).
  Stacks now shift every frame to the common sky level before clipping
  (`combine_images(match_background=True)`); afterwards 0.96–1.11× the
  propagated σ in all five filters.
- **ASTAP found no stars on reduced frames with one extreme pixel:** the
  temporary 16-bit copy was scaled to the maximum, so a single masked dead
  flat pixel (10⁹ e⁻/s in a QHY600 I frame) pushed every star to the lowest
  ADU. Masked pixels are set to the background and the scale is capped at
  the brightest extended source (largest 3×3 median among the brightest
  pixels), so single hot pixels are ignored and bright star cores keep
  their order (a cap at a percentile of the image flattened ~760 star
  pixels and made a NGC 7789 B stack unsolvable).
- Archive pipeline: a local directory whose nights are symlinks was read as
  empty (`os.walk` did not follow links; now followed, each real directory
  once); `reduce_planned` crashed writing `reduction_report.ecsv` when the
  output directory did not exist yet.
- **Flux-fallback light curves were labelled with column numbers** 0…n−1
  instead of the photometry ids (wrong star whenever the ids had gaps).
- **HOTPANTS crashed under numpy 2** (`ndarray.newbyteorder` was removed).
- **Alard–Lupton on noisy images:** the stamp FWHM clipped the noise at 0, so
  the positive noise of a 41×41 stamp gave a ~3× too broad PSF, a far too
  large kernel and a 1.5× flux mismatch; it now uses the half-maximum area
  and moments within 2·FWHM.
- **Derive-transform biased stars without catalog magnitudes** by the colour
  term times the instrumental zero-point difference of the two filters (row-
  wise apply with instrumental colour); its errors had no colour-term part.
  It now fits weighted T/ZP and uses the standard joint apply; its fit sees
  the same extinction correction as the apply.
- **`median_zp` with extinction biased every magnitude by −k·X:** the zero
  point was fitted on raw magnitudes while apply subtracted k·X. The median
  backend now fits on the same extinction-corrected magnitudes.
- **Jordi Bessell→SDSS:** the piecewise branches (`V−R ≤ 0.93`,
  `V−I ≤ 1.8`) were chosen with a Python `if` on whole distribution arrays
  (crash or one branch for all stars); they are now chosen per star. The
  `V−R > 0.93` branch of r was missing `+ R`.
- `determine_background` subtracted in e-/s regardless of the image unit;
  dark-frame plots and the hot-pixel mask truncated `EGAIN` to an integer.
- **Night boundary at midnight UT:** `night_id_from_jd` used
  `floor(JD - 0.5)`, which changes at 0 h UT and split every European night
  in two (night bands, per-night zero point in `4_compare_nights.py`,
  per-night transparency model). It is now `floor(JD)` (noon UT to noon UT).
  Combining and comparing nights recompute `night_id` from `jd`, so tables
  written before the fix are grouped correctly. Night labels give the
  evening date instead of the date of the median time. The calibration
  timelines of the archive pipeline started at midnight UT although the axis
  reads "hours after noon UT"; they now start at noon UT.

## [0.6.0] - 2026-10-12

### Added

- **Frame quality** in the reduction (`reduce.quality`, `reduce.frame_selection`):
  per-frame FWHM (Gaussian fits of selected stars), roundness, star count, sky
  background / RMS and masked fraction, measured on the reduced lights before
  alignment. Results in `<output>/frame_quality.ecsv` and the frame headers
  (`FWHM`, `FWHMAS`, `PIXSCALE`, `ROUNDNES`, `NSTARS`, `BACKGRND`, `BKGRMS`,
  `MASKFRAC`, `QCSTAT`). `reduce_main(measure_frame_quality=True)` is the default.
- **Frame selection** (`frame_selection=`): `fwhm_max` in px or arcsec,
  `best_fraction` (Siril "best X %"), `fwhm_sigma_clip`, `roundness_max`,
  `n_stars_min`, `background_max`, `masked_fraction_max`, `min_frames` floor,
  `rank_by="fwhm_weighted"` (wFWHM analogue). Rejected frames are moved to
  `<output>/rejected_lights/` with `QCREJ` / `QCREASON`, never deleted.
- **Reference frame = sharpest frame** (`reference_image_selection="best_fwhm"`,
  default; per filter, or one global frame with `shift_all`). An explicit
  `reference_image_index` still wins.
- **Weighted stacking** (`stack_weighting="fwhm" | "n_stars" | "noise"`) for
  `stack_method="average"`; weights live in `FRMWGHT`, the stack records
  `WEIGHTNG`, `NFRAMES0`, `NREJECT`, `NALIGNFL`, `FWHMMED`, `FWHMMAX`.
  `keep_aligned_lights=True` keeps the registered frames for re-stacking.
- **Alignment accounting**: `align_images` returns an `AlignmentResult`
  ("n of N frames aligned; skipped: …"); skipped frames are recorded in the
  quality table (`aligned`, `align_note`).
- Frame-quality QC plots per filter under `diagnostics/frame_quality/`.
- **Archive access** (`ost_photometry.archive`): `ArchiveClient` for the OST
  data archive (session + CSRF login, runs, data files, object search,
  checksum-verified downloads, rate limiting), content-addressed cache,
  manifests from the archive or a local directory (`manifest_from_directory`),
  `fetch_dataset` for an object or an observation run including calibration
  candidates of neighbouring runs.
- **Calibration grouping** (`reduce.grouping`): frame types from image
  statistics (header types are often wrong; spectroscopy is recognised),
  electronic setups for bias / darks, targets by sky position, camera
  orientation from plate solving (archive WCS or local ASTAP, cached, with
  bisection of changes), mount sessions, flat sets with a probability per
  session (time prior, dust fingerprint, vignetting), reduction units and an
  editable `calibration_plan.yaml` with overrides; timeline plots under
  `diagnostics/calibration_groups/`. See `docs/ARCHIVE_PIPELINE.md`.
- **Group-wise reduction and per-target stacking**
  (`reduce.workflow.groups.reduce_planned`, `reduce.workflow.combine.stack_planned`):
  masters per calibration group, lights per unit with explicit masters, one
  grid per target, weighted stacks per camera and filter over all nights,
  optional noise-weighted camera combination.
- `wcs.solve_astap_copy` (plate solving without touching the file),
  `wcs.position_angle_from_wcs`, `camera_specs.normalize_instrument_name`
  (QHY268 6252×4176 and ZWO ASI2600 behind generic driver names),
  `reduce_main(interactive=False)`, `reduce_light_image(pixel_mask=)`,
  `masks.load_pixel_mask_files`, `workflow.main.resolve_camera_parameters`.
- **Measured detector noise** (`reduce.detector_noise`,
  `reduce_main(camera_noise_source="measured")`, also in the archive
  pipeline per electronic setup): read noise from bias (or dark) pairs, gain
  from the photon transfer of flat pairs; falls back to the catalog.
- `binning_mode` (`auto` / `digital` / `charge`) and the catalog field
  `binning_mode` in `data/cameras.json` (`camera_specs.binning_mode`).
- `rm_cosmic_rays="auto"` with `cosmic_ray_auto_min_frames` (default 7).
- `storage_dtype` (`reduce_main`, `ReductionSettings`; module `reduce.storage`):
  floating type of written masters, reduced / aligned frames and stacks.
- Archive pipeline: `StackSettings.keep_reduced_lights` (default `False`)
  deletes the reduced frame of every aligned frame that is kept, so each
  frame is stored once.
- Archive pipeline: darks for science exposures without matching darks
  come from the archive's **dark finder** (`ArchiveClient.find_darks`,
  `fetch.fetch_missing_darks`, `use_dark_finder=True`, needs a login).
  The grouping accepts covering darks outside the calibration window.
  Flat and dark notes name the sets and their source runs; low-probability
  flats used with `no_flat_policy="best_available"` say so and list the
  candidates that were not used, with their reasons.
- Archive pipeline: **only complete calibration is reduced**
  (`PlanSettings.require_complete`, `accepted_flat_categories`): lights
  without matching darks or without an accepted flat for their session are
  marked incomplete and skipped (`overrides.force_units`,
  `ReductionSettings.reduce_incomplete`); `missing_calibrations.ecsv` lists
  the dark / bias series to take.
- Archive pipeline: bias frames from the archive finder
  (`ArchiveClient.find_calibration_frames`, `fetch_missing_calibrations`);
  dark / light exposure tolerance `max(0.5 s, 5 %)` in fetch, grouping and
  reduction.
- Archive pipeline: `reduce.workflow.combine.restack_planned` /
  `restack_target` (script `4_restack.py`) re-stack registered frames with
  another selection / weighting; `StackSettings.align_rejected` registers
  rejected frames too so the selection can be loosened later.
  `3_reduce_and_stack.py` has the full frame-quality parameter block of the
  imaging script.
- `ArchiveClient(log=)` reports retries (timeouts, HTTP 429 / 5xx with the
  wait time) and `fetch_dataset(log=)` / `collect_records(log=)` each query
  step; `1_fetch.py` prints both, so slow archive answers no longer look
  like a hang. File listings are paged with 200 entries, a page that times
  out is requested again with half the size, run listings ask for FITS files
  only, and `1_fetch.py` has `archive_timeout` (120 s).
- **Colour images** (`ost_photometry.imaging`, scripts
  `astro_imaging/3_color_composite.py`, `archive_pipeline/5_color_composite.py`):
  palettes RGB, LRGB, SHO, HOO and custom mixes; sky neutralisation, crop to
  the common field, cold-pixel correction, optional polynomial /
  `Background2D` gradient removal and star-based white balance; auto
  (midtone), asinh or linear stretch, linked or per channel; 16-bit TIFF,
  PNG, JPEG. See `docs/COLOR_COMPOSITE.md`. `tifffile` and `pillow` are
  declared dependencies.
- Header keywords `RDNOISE` / `SATLEVEL` (electrons for the image times
  `EXPTIME`) on reduced frames, stacks and camera combinations; sigma-clipped
  stacks of at least three frames are marked `CRIDENT` / `CRCLIP`.

### Changed

- `reference_image_index` defaults to `None` (was `0`); with
  `measure_frame_quality=True` the sharpest frame is the reference. Pass
  `reference_image_index=0` or `reference_image_selection="first"` for the
  old behaviour.
- `apply_astro_align`, `apply_wcs_align`, `apply_optical_flow` and
  `apply_xy_image_shift` return `(basename, success, note)` instead of `None`.
- `stack_image` prints a per-filter summary and accepts `stack_weighting`,
  `quality_table`, `keep_input_frames`; `stack_filter_images` accepts
  `weights` and `stack_meta`.
- Stacks record the summed exposure time of the combined frames (`EXPTIME`)
  instead of `n x` the first frame's; `INSTRU` follows `INSTRUME`; missing
  `EGAIN` / `OBJECT` / `FILTER` no longer abort the header update.
- Frame selection, weights and reference choice accept `group_columns`
  (e.g. camera and filter); FWHM weighting uses arcsec when pixel scales are
  mixed.
- `find_wcs_astap` solves blind (radius 180°) when the header has no
  pointing instead of searching around RA = Dec = 0, runs with a timeout,
  and uses the correct image shape for the corner check.
- `requests` and `pyyaml` are declared dependencies.
- Images are written as **float32** by default (`storage_dtype="float32"`,
  was float64): half the disk space and I/O; the rounding (relative 6e-8)
  is far below the pixel noise. Calculations still run in float64;
  alignment and stacking keep the float type of their input. Pass
  `storage_dtype="float64"` for the old behaviour.
- `reduce_main(rm_cosmic_rays=)` defaults to `"auto"` (was `True`): with
  stacking, filters with at least 7 frames leave cosmic rays to the
  sigma-clipped stack. Pass `True` for the old behaviour.

### Fixed

- `check_exposure_times` checked only the first exposure time and named the
  wrong file in its error message.
- **Read noise of binned CMOS frames** was the catalog value per native
  pixel; a 3×3 binned QHY600 pixel has three times that. L.A.Cosmic took sky
  noise for cosmic rays (13 % of an Hα frame masked, sky 12 % too low). The
  catalog read noise is now scaled with `sqrt(xbin * ybin)` for digitally
  binning cameras.
- The mask warning after alignment counted the part of the reference field
  a frame does not cover (pointing offset, dither, meridian flip) as masked
  pixels (e.g. "21.5 % of interior pixels are masked"). It now warns only
  about masked pixels inside the frame's own field and reports large
  offsets as a note.
- **Weighted average stacks** (`stack_weighting != "none"` with
  `stack_method="average"`, and the camera combination) were too dark
  wherever some frames were masked or clipped: ccdproc divides by the
  weights of the rejected values too. Holes and dark columns in the
  background, star flux about 1 % low. Now computed by
  `reduce.weighted_combine.weighted_average_combine` (mask-aware, in row
  blocks of at most 2 GB); see `docs/TODO.md` for the ccdproc check.
- Telescope names: "OST CDK20" was not recognised as the CDK20 (only
  "Planewave CDK20"), so the grouping treated it as another telescope
  (separate sessions, flats rejected as "different camera or telescope").
  `setup_keys.telescope_id` also recognises the model inside longer names.
  Timeline plots use the normalised telescope and draw context frames
  (archive metadata without header) inside the timelines instead of extra
  "unknown" ones.
- QHY readout modes with the newer SDK names (`High Gain Mode 16BIT`,
  `Photographic DSO 16BIT`, `Extend Fullwell Mode`) were not found in the
  camera catalog, so gain and read noise fell back to 1.292 e-/ADU and
  7.904 e-. `normalize_readout_mode` now ignores the `16BIT` / `Mode`
  words.
- **L.A.Cosmic saturation in the reduction** was the raw ADU limit applied to
  calibrated electrons; it is now `(saturation - bias) x gain / brightest
  flat`, so saturated star cores are protected.
- **L.A.Cosmic in the analysis** used 8 e- and 65535 for every image,
  including stacks whose read noise and saturation scale with the number of
  frames. `read_noise` / `saturation_level` default to `None` and come from
  `RDNOISE` / `SATLEVEL`.
- **Uncertainty maps** of lights, flats and darks counted the bias pedestal
  as photon noise (`create_deviation` before the bias subtraction), which
  overestimated the pixel noise by 17–66 % on the OST test data. The
  uncertainty is now computed from the bias-free signal (after the dark when
  the darks carry the bias); master uncertainties add in quadrature.

### Deprecated

- `reduce_main(estimate_fwhm=True)` and `reduce.utilities.estimate_fwhm`
  (use `measure_frame_quality` / `reduce.quality`).

## [0.5.0] - 2026-09-15

First tagged release after `0.4.4`. This is the epoch-native pipeline: one
calibration engine, `PipelineConfig` presets, and the dual legacy / differential
paths removed.

### Added

- Unified **`CalibrationEngine`** / **`CalibrationStep`** with named presets
  (`linear_fit_per_image`, `linear_fit_per_image_extinction`,
  `median_zp_per_image`, `linear_fit_per_night`,
  `linear_fit_per_night_extinction`, `linear_fit_ensemble`,
  `tabulated_extinction`, `extract_protect_calibrators`). Catalog-color
  derive-transform, T/ZP covariance in `err_cal_*`, and
  `calibration_match_radius`.
- Site extinction table and observation campaigns
  (`docs/EXTINCTION_COEFFICIENTS.md`); `extinction_mode` /
  `extinction_order` / optional k″.
- Alard–Lupton image subtraction (spatial kernel, affine template warp,
  PanSTARRS HiPS default; HOTPANTS still available).
- `shift_method="wcs"`: reproject science frames onto the reference celestial
  WCS. Alignment backends share one shift-method dictionary.
- Sparse tracks (`require_complete_intersection=False`,
  `min_detection_fraction`), pixel matching when frames share a grid,
  sequential linking across gaps, auto pixel-vs-sky coordinates, and
  intra-filter **track QC** (`diagnostics/correlation/track_qc_<filter>`).
- Independent OOI match radius (`ooi_separation_limit`); photometry IDs bound
  after correlation so light curves use track ids, not row indices.
- Multi-night light curves; FWHM-scaled apertures
  (`aperture_scale_with_fwhm`); `cosmic_ray_removal` `auto` / `always` /
  `never`; `maximum_n_epsf_stars`; skip unusable frames in multi-image
  extraction instead of aborting the series.
- Camera catalog rebuilt from manufacturer CSVs (`scripts/build_camera_catalog.py`);
  chip sizes for QHY5III462C and QHY5III485C.
- Simbad annotation as a pipeline step (otype / magnitude / common-name cuts).
- Gaia cluster membership (`is_cluster_member`, `cluster_p_mem`), membership
  QC plots, and interactive cluster-id selection.
- CMD post-processing: series tables, isochrone metadata box, correction
  offsets, distance-modulus and reddening uncertainties on absolute CMDs.
- Calibration / correlation diagnostics: inter-filter residual geometry,
  exposure-pairing overview, catalog-color derive-transform across epochs,
  photometry mag-vs-error (and overview), pre-fit calibrator quality cuts,
  known-variable exclusion via CDS xMatch.
- Keep a Changelog, `docs/RELEASING.md`, and a GitHub Release workflow on
  `v*` tags. Python 3.13 in the CI test matrix.

### Changed

- `Observation.run_pipeline` is the analysis entry point (replaces
  `extract_flux` / `extract_flux_multi`). Results are epoch-native ECSV
  tables (`mag_cal_*`, `err_cal_*`). Magnitude-system conversions
  (Vega↔AB, Bessell↔SDSS) live in post-processing.
- Diagnostic plots go to `<output>/diagnostics/<step>/`; many run in a
  subprocess so they do not block the pipeline. Per-epoch calibration QC
  PDFs are capped.
- `Image` split from `AnalysisImage`; trim / registration / endianness
  helpers unified; worker pools default to half the CPUs.
- Bad-pixel masks: only significantly negative pixels after dark
  subtraction; fill defects before resampling; warp masks nearest-neighbour
  so they do not grow. Warn if more than 10 % of the frame interior stays
  masked after align.
- Extinction is applied in the colour-term fit even when
  `color_term_fit="never"`. OOI is kept out of the calibrator pool.
- Finder / FWHM cuts: IRAF roundness, FWHM-scale window, cosmic-ray header
  handshake with reduction.

### Removed

- Dual calibration APIs: `calibration_module`, `differential_*` config,
  `CalibrationDataStep` / `CalibrationApplyStep` /
  `DifferentialCalibrationStep`, `derive_calibration` / `CalibParameters`,
  legacy wide magnitude tables / `.dat` writers.
- Renamed presets (`c7_variable`, `n2_stack`, `mk_calib_*`, `ost_site`);
  use the canonical names above. See
  [docs/ARCHITECTURE_AND_MIGRATION.md](docs/ARCHITECTURE_AND_MIGRATION.md).

### Fixed

- Clear / catalog-free light curves: the epoch quasi-ZP uses relative fluxes
  of stars detected in most frames, so faint-star dropout no longer tilts
  the continuum away from 1. Crash on Clear-only campaigns (no catalog ZP).
- Reduce yes/no prompts (reuse masters / previous science frames) time out
  after 30 s and default to ``no`` (stdlib ``select``; ``pytimedinput`` is
  no longer required).
- APER flux errors combine aperture-sum and sky σ in quadrature (the
  aperture-sum term was previously treated as a variance and the sky term
  scaled twice). PSF photometry sanitizes non-finite pixel errors.
- Light-curve outlier flagging: short faint runs and bright spikes; coherent
  eclipse dips stay unflagged. Y-limits padded so dips remain visible.
- ASTAP WCS and detector-gain handling (merged from `main` / `patch_gain`).
- Background RMS mask; derive-transform sigma-clip; limiting-magnitude
  apertures on sources; starmap ellipses and filenames; ImageFileCollection
  init warning; photutils v2/v3 CI.

## [0.4.4] - 2026-07-07

Last version on `main` before this changelog. It was not tagged; detailed notes
start with later versions. Git history before that date remains the record.

[Unreleased]: https://github.com/OST-Observatory/ost_photometry_package/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/OST-Observatory/ost_photometry_package/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/OST-Observatory/ost_photometry_package/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/OST-Observatory/ost_photometry_package/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/OST-Observatory/ost_photometry_package/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/OST-Observatory/ost_photometry_package/compare/2648b88...v0.5.0
[0.4.4]: https://github.com/OST-Observatory/ost_photometry_package/commit/2648b88
