# Archive pipeline: fetch, group, reduce, stack

Reference for `ost_photometry.archive`, `ost_photometry.reduce.grouping`
and the group-wise reduction (`reduce.workflow.groups`, `reduce.workflow.combine`).
The scripts live in `auxiliary_scripts/archive_pipeline/`
(`1_fetch.py`, `2_classify_and_group.py`, `3_reduce_and_stack.py`).

## Why

At the OST the instruments (cameras, spectrographs, eyepieces) share one
focus and are exchanged often, sometimes several times per night.
Calibration frames from other days apply only if the camera stayed mounted
unchanged. The pipeline therefore decides per frame which bias, dark and
flat frames belong to it, and with which probability.

## Findings behind the design (archive test data, 15 nights)

| Night | QHY600 orientation mod 180° |
|-------|------------------------------|
| 2021-02-24 | 18.2° |
| 2022-03-08 | 28.4° |
| 2022-06-23 | 20.0° |
| 2022-12-14 | 3.4° |
| 2022-12-26 | 69.9° |

Orientation = position angle of the image +y axis, north through east
(`wcs.position_angle_from_wcs`), as reported in `calibration_plan.yaml`.

- Within a night the plate-solved orientation is stable to about 0.2°, also
  across meridian flips (180° apart). Between nights it changes by 8°–66°.
- Flats reveal a rotation only above roughly 90°: the sharp dust donuts sit
  on the sensor window and rotate with the camera; only the large-scale
  vignetting is telescope-fixed, and its differences between filters of
  one night are as large as a 90° rotation. A known 7° rotation was
  recovered as 8.25°.
- The dust donuts are a good fingerprint of "same camera, same dust state":
  the high-pass maps of flats of different filters of one night correlate
  at r ≈ 0.6 (the noise limit of two 5-frame masters), a changed pattern at
  r ≈ 0.
- Header image types are unreliable (night-time lights labelled `Flat
  Field`), and offset, readout mode and temperature change between nights.

## Modules

| Module | Role |
|--------|------|
| `archive.client` | `ArchiveClient`: session + CSRF login (`OST_ARCHIVE_USER` / `OST_ARCHIVE_PASSWORD`, else the password from the system keyring — KWallet / GNOME Keyring via `keyring`, service `ost_archive` — else prompt), runs, data files, object search, headers, checksum-verified downloads, rate limiting and `Retry-After` |
| `archive.fetch` | `fetch_dataset(object_name= / run_name=, targets=, calib_window_days=, use_dark_finder=)`: science frames, calibration candidates of the runs and neighbouring runs, context metadata; darks for uncovered science exposures from the archive dark finder (login) |
| `archive.cache` | content-addressed read-only cache, unique symlink names |
| `archive.manifest`, `archive.local` | manifest schema (archive + header fields), `manifest_from_directory` for local trees |
| `reduce.grouping.classify` | frame type from image statistics (stars with spatial extent, level above bias, saturation, spectral structure) confirmed by header / archive ML / user types |
| `reduce.grouping.setup_keys` | camera / telescope ids, electronic key, temperature clusters |
| `reduce.grouping.targets` | targets by sky position (single-linkage on field centres), naming, merge / rename |
| `reduce.grouping.orientation` | sampling, archive WCS or `wcs.solve_astap_copy`, cache, bisection of changes |
| `reduce.grouping.sessions` | mount sessions (camera change, other camera in between, orientation / parity / scale change, manual breaks) |
| `reduce.grouping.darks` | electronic ids, bias / dark sets, nearest covering night |
| `reduce.grouping.flats` | flat sets, dust / vignetting metrics, probability per session |
| `reduce.grouping.plan` | orchestration, masters, reduction units, YAML plan with overrides |
| `reduce.grouping.plots` | timeline per telescope and night (`diagnostics/calibration_groups/`) |
| `reduce.workflow.groups` | masters per group, lights per unit with explicit masters and pixel masks |
| `reduce.workflow.combine` | per target: quality selection, one grid, weighted stack per camera and filter, optional camera combination; `restack_planned` re-stacks the registered frames with another selection / weighting (`align_rejected` keeps rejected frames registered for that) |
| `archive.light_curve` | `prepare_light_curve_series`: the registered frames of a target (`stacks/<target>/aligned_lights`, `frame_quality.ecsv`) linked per filter for the photometry pipeline (one series per filter over all nights and cameras; narrow band and filters below `min_frames` left out); `series_summary.ecsv` |

## Grouping levels

| Level | Key | Used for |
|-------|-----|----------|
| Electronic setup | camera, binning, readout mode, gain, offset, temperature (±2 K) | bias / darks, reusable across nights |
| Mount session | camera, telescope, orientation mod 180°, parity, pixel scale | time block without remounting |
| Flat group | camera, binning, filter, mount session | flats |
| Target | cluster of field centres | reference, selection, stack |

Calibration runs per reduction unit (mount session × night × electronic
setup); all targets of a night share the masters. A session can span weeks
when the camera stays mounted; each night then gets its own darks and, among
the flat sets of the best category (certain / likely), the one nearest in
time to its lights. Stacking runs per target × camera ×
filter over all sessions and nights.

A session ends at a camera or pixel-scale change, at an orientation change
above `pa_tolerance` (0.5°), or when another camera was used at the same
telescope in between (archive context frames). Unsolved frames between two
different sessions are left out (`session_id = unknown`).

## Missing darks and bias: archive dark / bias finder

After the download, `fetch_missing_calibrations` checks every science
exposure time for darks of the same camera, image size, binning, gain,
offset, readout mode and temperature (±2 K; exposure within
`max(0.5 s, 5 %)`), and every setup for bias frames. For each gap it asks
the archive's finder (`api/runs/dark-finder/` with `frame_type` `dark` or
`bias`, login required, public runs only) and downloads the matching frames
of the run closest in time. The dark
finder does not know the readout mode, so runs whose darks were taken in
another mode are skipped (up to three runs are tried). The fetch report
lists every gap and its outcome. The grouping prefers covering darks
within `calibration_window_days` (30) and then takes covering darks from
farther away (with a note) before it gives up.

## Complete calibration only

`PlanSettings.require_complete` (default) blocks lights whose exposure time
has no darks (within `max(dark_exptime_tolerance, fraction × t)`, or
scaling with a bias) or whose filter has no flat of
`accepted_flat_categories` (certain, likely) for their session — the
category is the session's own, a shared flat master may be certain for one
session and rejected for another. Blocked filters / exposure times are
stored per unit (`status: incomplete`); `reduce_planned` skips those lights
and the masters only they need. `overrides.force_units` or
`ReductionSettings.reduce_incomplete` reduce them anyway.
`missing_calibrations()` / `missing_calibrations.ecsv` lists the dark and
bias series to take (header values of the setup), the basis of an
acquisition plan.

## Flat probability

```
P = odds / (1 + odds),  odds = p0 / (1 - p0) * LR_dust * LR_vignetting
p0 = exp(-dt / tau)  (tau = 2 days, dt = gap to the session)
LR_dust = 3 if r_norm >= 0.6,  0.2 if r_norm <= 0.2,  else 1
LR_vignetting = 0.1 if the large-scale log-ratio rms > 2 x 0.004
```

`r_norm` is the dust-map correlation with flats that certainly belong to
the session (any filter), divided by the half-set self-correlations so
that noisy, low-signal flats are not mistaken for a changed dust state.
Flats taken during the session are certain; flats with another session or
camera in between, or with a different binning, are rejected.
Categories: certain ≥ 0.95, likely ≥ 0.7, uncertain ≥ 0.4.

## Illumination correction (sky flat)

`illumination_correction = True` in `3_reduce_and_stack.py` (also
`1_reduce_and_stack.py` of astro_imaging, `reduce_main(...)`): after the
reduction, one smooth multiplicative map per group of lights calibrated with
the same flat master (and filter, camera, binning) divides those lights and
their uncertainty before registration (`reduce.illumination`).

- *Why:* the OST flats are taken in daylight (FlatWizard, telescope at the
  zenith). Their illumination differs from day to day by ±1.5–2 % in a
  pattern that is the same in all filters (ratio of the master flats of
  2026-03-01 and 2026-03-22). Every flat leaves its pattern in the lights:
  PN ARO 121 stacks kept ±4 % (Hα) rings and blotches with the nearest
  flats. With the correction (36 lights per flat master) the stack
  backgrounds went from ±4.35 / ±1.03 / ±2.32 % to about ±0.5 / ±0.3 /
  ±0.6 % (Hα / O III / S II), the O III dust shadow included.
- *How:* frames divided by their sky and median-binned (4 px); their median
  is the deep image on which stars (high-pass detection) and extended
  objects are masked: more than 0.5 % of the sky above their surroundings
  at a sixteenth of the frame, where a flat error barely shows but a nebula
  has edges; holes filled, grown by a fifth of their size; the masked per-frame
  median in 16 px cells, filled under the masks, smoothed (24 px), median 1.
  At least `illumination_min_frames` (10) lights per group, else no
  correction. Maps: `output/masters/illumination/ILLUM_<group>.fits` and a
  PNG preview; corrected frames carry `ILLUMCOR` / `ILLUMN`.
- *Photometry:* the map acts like a flat (sky and stars change by the same
  factor). When the pattern is a flat error, star fluxes improve by the same
  amount (simulation: the dependence of the measured flux on a ±3 % flat
  error drops at least threefold). Additive sky structure (moonlight,
  scattered light) must not enter the map: the median over many frames,
  best of several nights, suppresses it. Under masked objects the map is
  interpolated, so the flux of a faint object depends on that
  interpolation: PN ARO 121 kept 97 % (Hα) and 98 % (O III) of its flux,
  but the faint S II shell (about 1 % of the sky) was partly taken into the
  map (59 %). Faint extended emission at the same detector position in
  every frame (no dithering, no other fields) is flattened as well. Off by
  default; check the maps and, for photometry, the zero-point residuals
  over the field.

## Plan file

`calibration_plan.yaml` holds sessions, flat sets with all candidates and
probabilities, masters, units, targets and an `overrides` block
(`exclude_frames`, `frame_types`, `session_breaks`, `merge_sessions`,
`force_flats`, `merge_targets`, `rename_targets`, `no_stack_targets`).
Overrides are read back when the grouping is rebuilt. Plate solutions are
cached in `orientation_cache.ecsv`.

Header stamps of reduced lights: `FRAMEID`, `CALUNIT`, `SESSID`, `FLATGRP`,
`PFLAT`, `TARGETID`, `TARGET`. Stacks: `TARGETID`, `CAMERA`, plus the
frame-quality keywords (`WEIGHTNG`, `NREJECT`, `FWHMMED`, …); camera
combinations add `NCAMERAS` / `CAMERAS`.

## Detector noise and cosmic rays

`ReductionSettings(camera_noise_source="measured")` measures the read noise
per electronic setup (bias pairs, else dark pairs) and the gain per gain
setting (camera, binning, readout mode, gain; flat pairs of all offsets,
each against the zero level of its own setup), see
`reduce.workflow.groups.measure_plan_noise`. `catalog` scales the catalog
read noise to the binned pixel (`binning_mode`). The default `auto` measures
the setups whose readout mode is unknown and uses the catalog for the rest.

**Readout mode labels of MaxIm DL.** For QHY cameras driven through ASCOM,
MaxIm writes its exposure-tab setting (`Fast` / `Normal` / `Slow`) as
`READOUTM`; the driver's readout mode is not in the header. These labels
count as an unknown readout mode: they do not split electronic setups,
unless the bias frames of two labels of one setup differ in level by more
than five times their noise (then the label did change the readout). On the
OST QHY600M data (2022–2024, GAIN 0) `Fast` and `Normal` give the same gain
(1.31 e⁻/ADU) and read noise (5.6–5.8 e⁻ per native pixel). With
`rm_cosmic_rays="auto"` (default) L.A.Cosmic runs only on frames whose stack
(target × camera × filter) has fewer than `cosmic_ray_auto_min_frames`
frames, or whose target is not stacked.

## Disk space

Masters, reduced and aligned frames and stacks are float32
(`ReductionSettings.storage_dtype`). With `StackSettings.keep_aligned_lights`
(default) the reduced frame of every aligned frame is deleted after the
target is stacked (`keep_reduced_lights=False`), so each frame is stored once;
`reduction_report.ecsv` then lists paths that no longer exist. A new stacking
run needs a new reduction (`3_reduce_and_stack.py` always does both).

## Moving objects

A target that is a planet or the Moon (by its name), or one listed in
`StackSettings.moving_objects` (target name -> number / name / designation
for JPL Horizons), gets a second stack in `stacks/<target>/on_object/`
(`reduce.registration.moving_object`). Every frame aligned on the stars is
shifted by the object's motion between its mid-exposure and the mean
mid-exposure of all frames, one reference time for all filters: the object
lies on the same pixel in every filter stack, colour images have no colour
fringe. The object and its moons are sharp, the stars trail.

- Astrometric positions (as the star catalogues behind the WCS) seen from
  the site (`SITELAT` / `SITELONG`, else the OST), from JPL Horizons
  (planets by their centre, e.g. 799; periodic comets: the closest
  apparition). Offline, planets and the Moon come from astropy's built-in
  ephemeris (GCRS minus the 20" of annual aberration); that is a few
  arcsec off (Uranus 2021: 4.8", 11 px), which does not matter for the
  stack (only the motion counts; the rates agree to 0.03" over two hours)
  and the composite searches the object around it.
- No ephemeris (no network, Horizons down, unknown name): a warning, no
  object stack; the star stack is always written.
- The shift is a second, bicubic interpolation after the alignment on the
  stars (uncertainty linear, mask nearest); it works for every
  `shift_method`.
- Uranus, 2021-11-09: 6.2"/h, 13" (29 px at 0.45"/px) over the 2.1 h run;
  the filter mid-times differ by up to 13 min (2-3 px).
- The object stacks carry the track on the star grid (FITS pixels):
  `MOVPX`/`MOVPY` at `MOVREFJD`, `MOVX1`/`MOVY1` and `MOVX2`/`MOVY2` at the
  first and last frame.

### Composite

With `StackSettings.moving_object_composite` (default `True`)
`stacks/<target>/composite/` holds, per object stack, the object from the
object stack and everything else from the star stack
(`moving_object.composite_stack`; `reduce_main` writes `<output>/composite/`):

1. Sources of the object stack (smoothed by the FWHM, 3 sigma) that are
   brighter there than anywhere along the track in the star stack (peak
   ratio > 1.3, peak > 5 sigma) move with the object: its moons. A fixed
   star is sharp somewhere along its track in the star stack and fails the
   test, also when the frames of one filter are not centred on the
   reference time (the star is then displaced in that object stack, not
   only trailed). Sources within the track length plus 2 FWHM of the edge
   or of uncovered pixels are left out (fewer frames there). The target is
   always taken: the brightest source within max(4 FWHM, 15 px) of the
   ephemeris position.
2. Each such source is dilated along the track (its trail in the star
   stack) and by one FWHM; there the object stack is used.
3. The seam is feathered (Gaussian, one FWHM) and the sky of the object
   stack matched to the star stack in a ring around it (median, sources
   excluded).
4. Uncertainty: weighted like the data; mask: from the stack that weighs
   more.

Header: `COMPOSIT`, `COMPOBJ`, `COMPNSRC` (sources taken), `COMPAREA`
(pixels), `COMPOFF` (sky offset), plus the track. Stacks made before the
track keywords existed give a warning and no composite: stack again
(`4_restack.py`). Stars inside the region (near the object or on its
trail) come from the object stack and are trailed there. Use the
directory as `stacks_dir` of the colour composite.

## Limits

- Spectroscopy frames are excluded (archive classification, or spectral
  structure along one axis in the image statistics).
- Moving objects: `target_grouping="archive_object"` keeps one target
  despite the motion; see "Moving objects" for the stack on the object.
- Mount sessions are not written back to the archive (planned extension).

## Light curves of an archive object

`auxiliary_scripts/archive_light_curve/` runs steps 1–3 for one object
(`1_fetch.py` in object mode: all runs of the object;
`3_reduce_and_align.py`: every frame with stars registered onto one grid,
no quality selection, `rm_cosmic_rays = True`, a deep stack per camera and
filter) and then `4_light_curve.py`:
`archive.light_curve.prepare_light_curve_series` links the registered
frames per filter into `output/light_curve/<target>/frames/<F>/` and
`Observation.run_pipeline(..., extraction_mode="multi")` measures them
(calibration per image against a catalog, light-curve step with the
differential product and the residual diagnostics). One series per filter
over all nights and cameras: per-image calibration with colour term and the
differential product take out camera and night differences; `cameras` /
`exclude_cameras` restrict a series.
