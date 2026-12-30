# TODO

Open, prioritized work on the `ost_photometry` package.

Closed migration notes live in [ARCHITECTURE_AND_MIGRATION.md](ARCHITECTURE_AND_MIGRATION.md). Also see
[PIPELINE_CONFIG.md](PIPELINE_CONFIG.md), [DIAGNOSTICS.md](DIAGNOSTICS.md), and
[COMPATIBILITY_REPORT.md](COMPATIBILITY_REPORT.md).

**As of:** 25 December 2026 (completed items are in the CHANGELOG)

**Priorities:** P1 = next sprint · P2 = track, no urgency · P3 = optional / long-term · — = operational, not code debt

---

## Confusion in PSF photometry (P2)

The magnitude trend of the poor NGC 7789 nights (seeing ≳ 4″) is confusion:
unresolved faint stars, skewed light in the aperture, mean unbiased, median
star too faint (UNCERTAINTIES, "Accuracy"). APER measures it
(`bkg_noise_factor` at star-like positions, `confusion_bias`). PSF
photometry shows the same trend but has neither: its errors come from the
fit, and no blank-position check runs for it. Open: the same star-like
blank check for PSF (fit an ePSF at blank positions) and a PSF
`confusion_bias`.

## Calibration accuracy & photometry systems

### Star-wise fit for second-order extinction k″ (P3)

Today k″ is **not** fitted in the routine pipeline. Options:

| Path | What it does |
|------|----------------|
| `extinction_mode` + `extinction_order` | Apply k′ (and optionally tabulated / user k″) |
| `run_second_order_campaign` (mk_calib) | Field-level `C = T + k'·X`, then `k" = -k'` |

A **star-wise** alternative would fit per star × epoch:

`m_obs − m_std = ZP + k'·X + k''·X·(color)`

That is a **new** method (not the same as `run_second_order_campaign`, which reduces stars to a field `C` first). Needs wide airmass **and** color span, and careful separation from the linear color term `T`.

**Direction (optional):** optional `extinction_mode` / helper that fits star-level residuals; keep mk_calib campaign and tabulated/user k″ as the supported paths for applying SECOND order. Do **not** bolt this onto `fit_extinction_from_comparison_stars` (epoch-mean vs X destroys color information).

### Remaining bright-star excess; pier-flip flat correction as default? (P3)

With `aperture_correction_surface` the brightest constant stars of the
HAT-P-20 night still scatter 1.21 (V) / 1.25 (B) ×
`err_cal_rand ⊕ σ_ZP,phot` (1.66 / 1.42 without it; a 2-FWHM aperture
reaches 1.1). Candidates: terms of order > 2, or a PSF model per position
(PSF photometry has one ePSF per frame). Also open: whether
`pier_flip_flat_correction` should become the default — with the surface
it reduces the flip steps only from 14 → 9 mmag (V) and 20 → 12 mmag (B).
Decide after the examples below (nights with flips at different times).

### Aperture correction across the field — more examples (P2)

So far shown on one night (HAT-P-20, CDK20 + QHY600, 1-FWHM aperture).
Before the result goes into the course material, repeat the comparison
(surface off / on; `scripts/validation/calibration_checks.py`: epoch
scatter of the bright stars; spatial correlation of their residuals;
the plot `aperture_correction_surface_*`) on:

- another C7 night with a meridian flip (e.g. ATO J080.5805+10.6719; the
  local test copy is gone, fetch it from the archive) and one without;
- N2 NGC 7789 (crowded, poor-seeing nights; per-image CMD: does the
  surface change the CMD sequence width?) and NGC 6819;
- T CrB (bin 1 and bin 2 frames: does the pattern scale with the binning?);
- an archive field with another camera / telescope (QHY268, SBIG ST-8) and
  PSF photometry on one of them (one ePSF per frame has the same problem);
- nights with the meridian flip at different times, with and without
  `pier_flip_flat_correction` (see the item above).

Collect per dataset: range of the surface across the frame, its change
with the seeing, star scatter before / after, bright-star ratio before /
after, and whether the linear / quadratic choice and the clipping hold up
with few stars (< 30). If the pattern is stable per telescope, a fixed
per-instrument map (or the surface averaged over a night) would be less
noisy than one surface per frame.

First results (December 2026, CDK20 + QHY600; the surface fitted frame by
frame outside the pipeline with the package FWHM, saturated stars out;
F-test of the surface against a constant):

| dataset | stars per frame | range | p < 0.05 | pattern |
|---|---|---|---|---|
| HAT-P-20, bin 3, flip | 113–190 (40 at the end) | 40–118 mmag | 12 / 12 | linear y term flips sign with the pier side (+50…+70 → −50…−71 mmag), smaller later in the night |
| T CrB 2024-08-15, bin 2, one side | 11–23 (linear) | 50–107 mmag | 9 / 10 | the same y gradient on every frame (−36…−79 mmag) |
| T CrB 2024-06-08, bin 1 + bin 2 on one grid, flip | 57–134 | V 30–132, B 37–140 mmag | V 10 / 14, B 11 / 15 | xx curvature (−18…−64 mmag) the same for bin 1 and bin 2: optical, not a pixel effect |

So the surface is real on most frames, also with few stars; frames
without a significant surface had poor seeing or few stars. Not suited
as a fixed map: the linear terms change with the pier side and through
the night; the curvature is common. Findings on the way:

- One saturated star (frames without `SATLEVEL`, or `SATLEVEL` not used)
  pulled a surface to 113 mmag instead of ~20: a bright star has a small
  error, so the weighted fit follows it and the clipping keeps it. Fixed:
  clipping in units of each star's error, start from the median, weight
  cap. HAT-P-20 with it: bright-star ratio 1.21 → 1.14 (V), 1.25 → 1.20 (B).
- Significance test added (weighted F-test against a constant, p < 0.01;
  quadratic only if significant against the plane). It keeps the surface
  on 12 / 12 HAT-P-20 frames, 9 / 10 T CrB 2024-08-15, 22 / 29 T CrB
  2024-06-08 frames.
- N2 NGC 7789 stack (crowded, 1-FWHM aperture): with APER the surface did
  not lower the star scatter (V 24.8 → 27.5 mmag) and made the catalog
  residuals worse (26.7 → 30.3 mmag); the test now rejects it (p = 0.07 /
  0.03). With PSF photometry the star scatter of q is
  64–72 mmag (neighbour light in the ring at 1–2.5 FWHM follows the star
  density); V is rejected (p = 0.011), B is applied (p = 4·10⁻⁵) and worsens
  the catalog residuals (20.4 → 23.9 mmag). Tried (December 2026, not
  kept): q on the image with all fitted stars removed (APER: Moffat model of
  the neighbour subtraction; PSF: residual image + F·EE_ePSF). APER: star
  scatter of q 27 → 10 mmag, 1170 instead of 172 stars, p ≈ 10⁻¹⁸⁰, but the
  catalog residuals got worse (B 21.7 → 25.8, V 26.7 → 30.6 mmag): the sky
  from the ring at 2.5–4 FWHM holds the star's own wings, so a wider PSF
  lowers q (6.25 × the aperture area at r_in). With the sky from 7–10 FWHM
  the unresolved cluster light enters instead (range 150–170 mmag; B worse,
  V better). PSF: the scatter of q stays at 65–70 mmag, so it is not
  neighbour light. A threshold on the intrinsic scatter of q does not
  separate the cases (N2 APER 25–27 mmag, HAT-P-20 25–42 mmag) and drops
  the correction on poor frames with real gradients (T CrB). Done
  (December 2026): the N2 scripts switch the surface off, and the pipeline
  does not apply it in crowded fields — noise of blank r_in apertures at
  the isolation distance > 2 × the uncertainty map (pipeline: HAT-P-20
  1.22–1.45, T CrB mixed binning 0.98–1.12, N2 stacks B 2.9 / V 4.1;
  scratch script on the same frames: HAT-P-20 ≤ 1.42, N2 single frames
  1.4–2.1, HD 229588 2.1–2.5). A count of detected neighbours does not
  separate the cases (T CrB is denser than the N2 stack but resolved), nor
  does the correlation of q with the local density or sky. PSF on the N2
  stacks: B (p = 4·10⁻⁵, before applied) and V now rejected as crowded
  (2.9 / 3.6). N2 single frames (40, pipeline, crowding check off): factor
  1.56–3.70 (4 frames 1.5–2), 18 frames with < 10 surface stars, on the
  others no surface significant (p ≥ 0.07): there the significance test
  already decides. NGC 6819 (archive night 2025-07-01, QHY600 2x2, B 30 s
  / V 8 s, 51 frames each, reduced without flat: the flats were taken at
  0 °C without darks; q does not depend on the flat): single frames
  0.92–1.50, every surface significant (60–216 mmag; a single frame
  correlates with the mean of the others at 0.97–0.99). B stack 1.66
  (p = 4·10⁻¹¹², 89 mmag), V stack 1.25 (159 mmag): both follow the mean
  single-frame surface (correlation 0.98 / 1.00, rms difference after
  scaling 3 / 2 mmag, scale 1.14 / 1.20 from the larger stack FWHM). So at
  1.66 the surface is real and the limit 2.0 keeps it; a limit of 1.5 would
  have dropped it. Data: `~/prakt/data_reduction_tests/NGC6819_20250701/`.
- The pipeline excludes a star with a single masked pixel in its aperture
  (`aperture_masked_fraction > 0`). On the old T CrB 2024-08-15 frames
  (October 2025 reduction, large ccdmask mask) that left fewer than 10
  stars on 28 of 30 V frames.

Still to do: an archive field with another
camera, and the pipeline off / on comparison (bright-star ratio) on a
second night with a current reduction.

### OST filter throughput → Vega↔AB offsets via synphot (P3)

Published Bessell/SDSS per-filter constants (`m_AB = m_Vega + Δ`) are correct for same-bandpass ZP conversion. If OST/instrument **throughput curves** are added later, recompute `Δ` with `synphot`/`speclite` instead of literature defaults.

**Advantages:**

- Offsets match **actual OST bandpasses**, so Vega↔AB on `mag_cal_*` matches how the site observes.
- Can cover **filter variants / chip × filter** combinations when curves differ.
- Same stack can check whether literature Jordi/Lupton colour terms fit OST throughputs (synthetic colours).
- Transparent provenance: regenerate from curves + CALSPEC Vega + AB definition.
- Method unchanged (still per-filter constants); only the numerical `Δ` become instrument-specific.

Optional until curves exist in-repo and a lightweight synphot/speclite dependency is accepted.

---

## Pipeline architecture

### Optional hard prerequisites between steps (P3)

Steps already use soft `skip_*` flags and context markers (`extraction_done`, etc.). There is **no** dependency graph: a later step can run (or fail opaquely) if earlier work was skipped.

**Direction:** optional validation (e.g. correlation requires extraction; calibration requires correlation) that fails fast with a clear message — without forcing a full DAG rewrite.

### Checkpoint / resume after extraction + correlation (P3)

Steps are already modular via config. What is missing is **persist and continue later** (disk checkpoint of `AnalysisContext` / intermediate tables).

**Direction:** only if course/supervisor workflows need “extract+correlate → stop → calibrate later”. Otherwise leave as soft `skip_*` usage.

---

## Reduce

### Camera catalog — missing manufacturer curves (P2)

Runtime parameters live in `data/cameras.json` (built from
`data/camera_specs/*.csv` via `scripts/build_camera_catalog.py`).
`camera_info` interpolates **system gain**, **read noise**, and **dark
current** when those traces exist; chip size is a scalar in the catalog.
QE, full well, dynamic range, and linearity are stored only.

Chip sizes for QHY5III485C and QHY5III462C are **done** (pixel count ×
2.9 µm). What is still missing for reduction, or unusable until
re-digitized:

| Camera | Still needed |
|--------|----------------|
| **QHY268M/C** | **System gain vs GAIN for every readout mode** (today falls back to 1.292 e-/ADU). Photography full-well CSVs are unusable; no DR / linearity. |
| **QHY600M** | MaxIm `Fast` / `Normal` frames: handled (unknown mode, measured gain / read noise, OST measurements). Open: why the manufacturer gain curves are 15 % above the measured gain at GAIN 0, and how bin 3 combines pixels (read noise 8.9 ADU instead of ~13 ADU for a 3x3 sum). Add OST measurements for other GAIN / OFFSET settings when such data are reduced. |
| **QHY5III485C** | Dark current vs temperature. Full well / DR traces have unclear axes (not used). No linearity. |
| **QHY5III462C** | Dark current vs temperature. No QE. No linearity. |
| **ASI2600** | Dark current (digitized CSV was all zeros and removed). No full well / linearity. |
| **STF-8300** | No CMOS GAIN curve (expected; use FITS `EGAIN`). |

**Direction:** digitize the **QHY268 system-gain** plots first (all six
QHY modes), then dark-current vs T for 485C, 462, and ASI2600. Rebuild
with `python scripts/build_camera_catalog.py`. Do **not** invent scalars
to paper over missing curves. Optional later: confirm 485C full-well/DR
axes; QE for 462 if synphot/throughput work starts (see Vega↔AB P3).

See `src/ost_photometry/data/camera_specs/README.md`.

### ccdproc weighted average — check every ccdproc release (P1)

ccdproc (confirmed up to 2.5.1) divides a weighted average by the sum of
**all** weights, including those of masked or sigma-clipped values
(`Combiner._weighted_sum` / `average_combine`). Pixels masked in some
frames come out too dark: holes and dark columns in weighted stacks, star
cores too faint (NGC 7789 V: 2.5 % of the pixels > 5σ too low, star flux
−1.4 %). Unweighted averages and the median are fine.

Workaround: `reduce.weighted_combine.weighted_average_combine`, used by
`stack_filter_images` (weighted `average`) and `combine_camera_stacks`.

- **On every ccdproc update:** run
  `pytest tests/test_weighted_combine.py::test_ccdproc_weighted_average_bug`.
  It is a strict `xfail`; an XPASS means ccdproc is fixed. Then switch both
  call sites back to `ccdproc.combine`, delete the module and its tests, and
  update `CCDPROC_CHECKED_VERSION` / this entry.
- Report upstream (astropy/ccdproc) with the minimal example from that
  test: three 4×4 frames of value 10, one masked pixel, weights 1, 2, 3 →
  8.33 instead of 10. Link the issue here.

### `reduce/utilities.py` — optional further split (P3)

Facade plus reduction-specific helpers; already delegates to `exposure`, `instrument`, `masks`, `wcs_reduce`, …. Incremental only when touching the affected area.

### Registration — open items (P3)

- **Thin the method zoo.** Keep `aa_true` (default) and `wcs`. `skimage` /
  `aa` stay as translation-only options. Mark `own` (FFT phase
  correlation) and `flow` (bad for stacking) as not recommended /
  explicit-only. Canonical names live in
  `ost_photometry.reduce.registration.SHIFT_METHODS`.
- **Memory, only if still a problem:** float32 reprojection; the coarsest
  binning as the common grid (changes the results). Today ~100 B per
  reference pixel (~55 B for bin 2 onto bin 1).
- Keep `aa_true` for N2 cluster stacks unless `wcs` is clearly better on
  that dataset.

### Global single-grid alignment (optional P3)

Every method already puts its frames on the reference grid of its
alignment group. Optional next step: one reference (one filter or one
celestial WCS) for **all** lights *before* stacking. Stage 2 and the
`shift_all` vs N2 fork collapse. Do **not** start this until course
filenames and “which image is the global reference” are agreed.

**Advantages:**

- One alignment, one grid; colour products and multi-filter photometry
  share pixels without a second pass.
- `shift_all=True` and the N2 two-pass become the same path.
- Natural target for drizzle (drizzle wants a single output WCS).
- No second chance to drop frames at inter-filter time; accounting is
  simpler.

**Disadvantages:**

- Didactic N2 split (sharp per-filter stack, then coarse inter-filter
  shift) becomes one step and is harder to teach.
- Scripts that expect `combined_trimmed_filter_*.fit` **after** stage 2
  break unless names are kept as aliases.
- A per-filter reference can be better when distortions differ by
  filter; one global WCS can be a worse warp for some bands.
- Mixing dither (stage 1) and inter-filter offset (stage 2) in one
  transform is a different scientific choice, not just a refactor.
- Larger behaviour change; easy to regress stacking and WCS headers.

### Drizzle as a future alignment method (P3)

Add `shift_method="drizzle"` (e.g. `drizzlepac` / `astrodrizzle`) as
one more `AlignmentBackend` (`registration/backends.py`; its
prerequisites — skipped-frame reporting, WCS after `aa_true`, the
registration tests, every method on the reference grid — are done).
Drizzle puts the frame on the reference pixel grid like `wcs` /
`aa_true`. Global
single-grid alignment (optional P3) is the nicer drizzle target but is
not a prerequisite if the two-pass already emits a common grid per
filter.

### Series WCS as a view (optional P3)

`image_series.wcs` is still a stored copy of the reference-image WCS.
Matching uses `image.wcs`. A later cleanup can make the series handle a
property/view of `image_list[reference_image_index].wcs` so the two cannot
diverge. Not required for photometry.

---

### Memory of the calibration step with many frames (P2)

Multi-epoch runs were stopped by the memory guard (< 12 GB free, about
20 GB free at the start) right at "Calibration (linear_fit,
grouping=per_image)", after the extraction: NGC 7789 with 40 single frames
and NGC 6819 with only 11 + 11 frames (QHY600 2x2, 15 Mpx). Find what the
calibration step holds per epoch (images, uncertainty maps, plot data?)
and bound it. Same pattern as the reduction fix of December 2026 (one
unity flat per frame queued for all 204 tasks at once: 21 GB).

## Archive pipeline

See [ARCHIVE_PIPELINE.md](ARCHIVE_PIPELINE.md).

### Write mount sessions back to the archive (P3)

Mount sessions are derived locally (`reduce.grouping.sessions`) and live
only in `calibration_plan.yaml`. Writing them back to the OST data archive
was deliberately left out of 0.6.0. Later: an archive API endpoint for
sessions, then `ArchiveClient` support, so other users and the dark /
flat finders can reuse them. Plate solving stays local (ASTAP).

---

## Diagnostic plots

### Mag vs. uncertainty — optional polish (P3)

The current figure already uses a log \(\sigma_m\) axis, a binned median,
a photon+sky/read envelope, SNR guides, and JD/airmass panels. See
[DIAGNOSTICS.md](DIAGNOSTICS.md). Left as optional:

| Item | Why it might still help |
|------|-------------------------|
| Hard y-limit | Clip the axis at e.g. the 99.5th percentile or \(\sigma < 1\) mag so a handful of non-detections cannot stretch the log range. |
| Source-Poisson term | Add a \(\propto 10^{0.2 m}\) component to the envelope (currently only floor \(+\) additive \(\propto 10^{0.4 m}\)). |

Do **not** add a third linear y-axis on the same panel or overlay every epoch in one scatter colour (the overview density already pools images).

---

## Light curves

The pipeline already writes one long table `tables/light_curves.ecsv` and
plots **views** of it (JD / folded / check-star QC / calibrator excess-RMS).
See [DIAGNOSTICS.md](DIAGNOSTICS.md#light-curves). Check-star QC ranks the
**most variable** calibrators on purpose (teaching / debug). The items below
are about **determination** (ensemble, errors, epoch quality) and
**evaluation** (period, colour vs phase), not another PDF layout.

Do **not** add more per-star PDFs, interactive HTML/plotly, a prettier
`ImageSeries` flux backend, or a full eclipse MCMC. Those cement the old dual
path or assume the table physics below already exists.

### Night comparison with the differential product (P2)

`4_compare_nights.py` (`plot_nights_compare_from_table`) overlays only the
catalog-transformed product (`mag`, flux for Clear; optionally with a
nightly zero point). Shape and depth from night to night are better
compared on `dmag`, which is free of the catalog zero point.

**Direction:** an option for the product (transformed / differential) in
`plot_nights_compare_from_table` and the C7 script; the plots say which
product they show.

### Period search on a real multi-night series (P2)

Tested on synthetic series, the one-night HAT-P-20 curve and the two-night
HD 229588 field (daily aliases, `phase_gap`). Next: an archive series with
three or more nights. The C7 student script keeps
`light_curve_period_search = "none"` until that is decided (do **not**
switch it on by default yet).

### Bad-epoch flags in the folded binning (P3)

`flag_epoch` (`ensemble_incomplete`, `transparency`, `ensemble_scatter`)
is used by the period search, not yet by the binned folded curve.

### HD 229588 archive field — follow-ups (P3)

Archive run "HD 229588" (Sep 2024, QHY600 4x4, Clear 30 s, 2 nights, 404
frames; the target is MGAB-V1289, HW Vir type, P = 0.106832 d). Fixes are
in the CHANGELOG. Open:

- **Period error with night offsets.** Simulation: 3 nights of 4 h,
  P = 0.8 d (~2.5 cycles), 1 % zero-point offsets from night to night:
  in 4 of 25 cases P is 3–4 % off at a quoted `period_err` of 0.1 %
  (Horne & Baliunas ignores the offsets). Fit per-night offsets with the
  sinusoid (linear least squares on night-demeaned sin / cos bases) or
  inflate the error from the spread between that fit and the plain one.
- **Forced photometry of all tracked stars.** Only the objects of
  interest are forced; faint field variables (deep Mira minima) still
  lose frames in the intersection.

Decided, not to do: the OOI position from `OBJCTRA` / `OBJCTDEC` (the
pointing, not the object; here the archive name and the pointing differ,
so forced photometry would measure the wrong star). The run asks for
`ra_object` / `dec_object` instead. The August 2024 part (2x2, 172
frames) has neither darks nor bias in the archive and stays unreduced.

### APER vs PSF as two curves (P3)

C7 detection thresholds and blending in tight pairs change amplitude. Same
`id` from APER and PSF tables on one plot: if the amplitude agrees, blend is
unlikely.

**Direction:** only when both extractions exist; do not force dual extraction
in the default C7 script.

### Comparison stars by magnitude and colour (P3)

Calibrators are catalog matches. For the variable, stars of **similar mag and
colour** in the field matter more. Otherwise differential red/blue remains in
the residual.

**Direction:** optional extra cut when building the quiet ensemble (P1), not a
second calibration engine.

### Blend / neighbour in the aperture (P3)

Per OOI epoch: brightest neighbour inside the aperture radius and its flux
fraction. If the neighbour contributes ~20 %, the observed amplitude is a
lower bound.

**Direction:** needs extraction positions + aperture radius already on the
run; store a column on the long table. Skip if crowding products are not
worth the join.

---

## Difference images

HiPS archival subtraction is still **one science image**, optional,
skip-by-default. Fetch hardening is **done**: bandpass-matched survey, cache
under `work/subtract/`, retries with backoff, CDS fallback server, the same
WCS on science CCD and HiPS query, and the step **warns and continues** on
network/subtraction failure (`context.hips_subtract_result`). The subtractor
is **Alard–Lupton in Python** when HOTPANTS is not on `PATH`
(`hips_reference_subtraction_backend="auto"`); HOTPANTS stays optional.

What remains is architecture: HiPS is one **template source**, not the whole
difference-image product. Do **not** start with the legacy trim
`(0, 1599, 0, 2501)`, extra survey strings in config, or HOTPANTS flag
tuning while there is still no night template, no detection, and one
overwritten `diff.fits`.

### Split Template / Subtractor / Detection (P2)

Three layers, like the two light-curve products: do not grow
`HipsReferenceSubtractStep` into a second pipeline.

| Layer | Job |
|-------|-----|
| **Template** | Archive (HiPS / PanSTARRS) **or** a night median / other epoch of the same series |
| **Subtractor** | Alard–Lupton (Python, default) or HOTPANTS; shared WCS, kernel, masks |
| **Detection** | Sources on the difference; match known photometry `id`s vs new vs moving |

Photometry must not block on this. Difference search is its own step (or
night job) after WCS + extraction, with a clear skip when the template is
missing.

### Internal night template (P2)

Asteroids, comets, and transients do **not** need CDS. Template = median of
the other epochs (leave-one-out) or the nearest exposure, regridded to a
common WCS. That scales with RASA: same data, no hips2fits. HiPS stays the
question “was this already on the DSS plate?”.

**Direction:** a template provider next to the HiPS fetch, not a second
copy of subtractor wiring. Reuse `subtract_science_template` on whatever
FITS the provider returns.

### Detection on ±diff and linking (P2)

Starfinder on the positive and negative difference (new/brighter vs
disappeared). Match against photometry `id`s: a large residual on a known
star is a bad kernel, not a transient. Unmatched positive sources linked
across epochs: linear on the sky in minutes–hours → mover; fixed over the
night → transient, variable, cosmic, ghost. Optional SkyBoT/MPC for known
movers.

**Direction:** `tables/diff_candidates.ecsv` (RA/Dec, JD, flux on the diff,
FWHM, dipole flag, `matched_id` or empty, `motion_arcsec_per_h` if linked).
That table is the science product; FITS stay under `work/`. Diagnostics
under `diagnostics/subtract/` with `epoch_id` / `image_id` in the filename,
not one overwritten `diff.fits`. Result list on `context`.

### Subtractor backends (P3)

Alard–Lupton is the in-tree default (`subtract_science_template`,
`backend="auto"`). HOTPANTS remains an optional binary. ZOGY is **not**
next: extra stack, and it duplicates finder/PSF/WCS we already have.
`subtract(science, template) → diff FITS` stays analogous to “one table,
plots as views”; a noise map can wait until detection exists.

### RASA / wide field (P3)

- **Once per pointing, not per frame:** cache one archive template per
  field; all epochs of the night against the **internal** template. HiPS
  only if you care about “not in DSS”.
- **Tiles or downsample:** hips2fits and HOTPANTS on a full RASA frame are
  unreliable. Tile the template, or difference a binned preview plus
  cutouts around candidates.
- **Separate preset from C7 photometry:** RASA monitoring can skip
  calibration (extraction + diff + candidates). C7: HiPS optional on the
  reference image; the time series uses the internal template.

---

## CMD / isochrones

### Overhaul isochrone handling (P2)

The loader is still a 2018-era hand parser: magic column indices, a brittle
``Age``/``age`` scrape, per-library YAML (PARSEC **3.6**, YY V2, BaSTI-IAC),
and files under ``~/isochrone_database/``. Composition metadata is copied into
YAML by hand. That stack is due a **full redesign**, not another YAML tweak.

**Today’s pain**

- Grids are stale (Padova CMD is at **3.9** / PARSEC v2.0 as of late 2025).
- Column maps break when a new download shifts a filter by one index.
- One \(Z\) per YAML; no named columns, no cache, no fetch.
- Student/supervisor scripts only know local paths.

**Direction (do as one project)**

1. **Refresh the on-disk grids** used in the course (PARSEC first; then MIST /
   BaSTI if still wanted). Drop or archive YY if it is no longer maintained.
2. **Fetch + cache** instead of a frozen home-directory dump. PARSEC can be
   queried from the CMD web form ([CMD 3.9](https://stev.oapd.inaf.it/cgi-bin/cmd))
   via [ezpadova](https://github.com/mfouesneau/ezpadova)
   (``get_isochrones``, named columns, age and \([M/H]\) ranges). Evaluate
   whether to vendor a thin wrapper or shell out; cache results under a
   package/data or user cache so the course does **not** hit the network at
   plot time (site downtime, rate limits).
3. **One loader per library** that reads **headers and named columns**, not
   ``isochrone_column: V: 31``. YAML then declares library + photometric system +
   age/\(Z\) grid (or a cache key), not file-offset maps. That subsumes
   “parse isochrone headers” below.
4. Keep a **small cached course set** (e.g. solar ± a metal-poor grid, UBVRI)
   so students plot offline. Supervisors may fetch extra \([M/H]\)/age slices.
5. Do **not** mix this with MCMC or interactive plots; those assume a sane
   table API.

Survey MIST (web/API) and current BaSTI-IAC download paths in the same pass;
only keep libraries we can load without magic indices.

### Colour window for the isochrone fit (P3)

`magnitude_fit_range` already limits fiducials / χ² to a magnitude interval.
There is no matching colour cut, so binaries, red giants, or remaining field
stars redward of the sequence still enter the binned fiducials.

**Direction:** optional `color_fit_range: tuple[float | None, float | None] = (None, None)`,
same shape as `magnitude_fit_range`, applied **together** with the mag window and
only on the fit sample (cluster members when `is_cluster_member` exists). The
CMD still plots stars outside the window. Default off. Student script stays
unset; supervisor script can set a window when a sequence is obvious.

### Hess / density underlay for dense clusters (P3)

Crowded CMDs (rich clusters) overplot: scatter + error bars hide the sequence.

**Direction:** optional 2D histogram / hexbin (Hess diagram) **under** the member
scatter; field stars stay grey points. Default off so student plots stay a
simple CMD. Do **not** replace the scatter — individual stars and σ-colouring
should remain on top.

### MCMC in age–\(Z\) (P3)

The fit is 1-D: best age at the **fixed** \(Z\) of the YAML grid. Age,
metallicity, and reddening shift the sequence in similar ways, so a single
\(\chi^2\) minimum looks more precise than it is.

**What it would add:** a posterior (or even a discrete age\(\times Z\)
\(\chi^2\) map) so the age–\(Z\) degeneracy and uncertainties are visible,
instead of “best isochrone: 1.2 Gyr”. Needs a 2-D grid, interpolation, and
priors — i.e. the overhauled loader above, not the current one-file YAML.

**Not next:** residuals and membership already say whether \(\chi^2\) hits the
main sequence. A cheap precursor is a discrete age\(\times Z\) map before a
full MCMC (emcee/dynesty).

### Interactive CMD plots (P3)

Plots are Agg → PDF/PNG. Supervisors cannot pan/zoom, hover ``id``, click
outliers out of the fit, or slide \(E(B-V)\).

**What it would add:** a faster iterate-on-reddening / fit-window loop. It does
not change the published figure or the age number. Keep student and pollux
batch output static; any GUI (matplotlib widget / plotly) stays supervisor-only
and optional.

### Parse isochrone file headers (P3)

PARSEC/YY/BaSTI headers already carry \(Z\), \(Y\), \([\mathrm{Fe}/\mathrm{H}]\),
photometric system, and column names. We scrape age from comment lines and copy
the rest into YAML.

**What it would add:** info-box metadata from the **file**, and a mismatch
warning (YAML “solar” vs file \([\mathrm{Fe}/\mathrm{H}]=-1.5\)). Prefer to
do this **inside the loader overhaul** (named columns), not as a one-off regex
per library on the current parser. Does not change the fit.

---

## Diagnostic plots — consolidate and explain (P2)

The `diagnostics/` folders have grown with every feature and are now hard to
read, above all for light-curve runs. Students do not find the plot that
answers their question, and many plots do not say what they show or what a
good result looks like.

Inventory of one light-curve run (HAT-P-20, 172 epochs, B and V, archive
`4_light_curve.py`):

- `diagnostics/calibration`: **598 files** (18 MB). 344 of them are the
  `linear_fit` transformation panels `calibration_<epoch>_<filter>`, one per
  epoch and filter — **not** covered by `calibration_max_epoch_plots`. On
  top, ten per-epoch kinds × 25 epochs: zero-point residual vs colour,
  residual distribution, mag–error (B, V), instrumental vs catalog (B, V),
  cross-match separations, cross-match geometry, cross-match diagnostics,
  colour–colour of calibration stars.
- `diagnostics/correlation`: 64 files — star maps, `track_qc`, 25 inter-filter
  pair PDFs plus geometry figures.
- `diagnostics/extraction`: 8; `diagnostics/lightcurves`: 14 (shape models,
  residuals vs observables + ECSV, ensemble QC, check-star QC incl. B−V,
  calibrator variability, …); `results/lightcurves`: 11.

**Direction:**

1. **Inventory table** (in DIAGNOSTICS.md): every plot with producer,
   default on/off, target reader (student / supervisor / developer) and the
   one question it answers. Plots without a clear question go to the
   developer tier or are removed.
2. **Time series instead of 25 single epochs.** For runs with many epochs,
   the default is one overview per kind (e.g. zero point, colour term,
   number of calibrators, residual rms, match separation vs time/airmass)
   plus a few example epochs (first, median, worst) — or one multipage PDF
   per kind instead of one file per epoch. Apply the epoch cap to the
   transformation panels as well.
3. **Merge**: cross-match separations + geometry + diagnostics into one
   sheet; residual distribution + residual vs colour + instrumental vs
   catalog into one calibration sheet per epoch/filter; ensemble QC +
   calibrator variability + check-star QC into one "comparison stars" sheet;
   light-curve result sheets (JD, phase, diff, period, colour, shape) into a
   per-object summary with the details as optional extras.
4. **Duplicates**: star maps in extraction and correlation; mag–error after
   extraction and after calibration (keep the per-run overview, drop the
   per-epoch copies by default).
5. **Tiers**: e.g. `diagnostic_plots_level = "basic" | "full" | "debug"`
   instead of only per-plot flags. `basic` (course default) keeps the plots a
   student needs to judge the result; per-epoch and developer plots move to
   `full` / `debug`. Per-plot flags still override.
6. **Explain in the figure**: a short caption or text box on each sheet —
   what is shown, what a good result looks like, typical problems and what
   to do (e.g. "points should scatter around 0 without a slope; a slope
   means a colour term is missing"). Consistent axis labels with units, a
   legend for every marker type. Optionally an `index.md` / `index.html` per
   output folder listing the plots with one line each.
7. Keep closed axes (all four spines) and the existing file names where
   scripts or course material refer to them; document renames in the
   CHANGELOG.

Do this in one pass over all steps, not plot by plot, so the naming and
the tiers stay consistent.

## Remaining analyze bridge

### Drop reading of legacy wide magnitude tables / column `i` (P3)

Pipeline and post-process **write** only epoch-native ECSV (``id``).
``write_legacy_wide_magnitudes_dat``, ``calibrated_epochs_to_legacy_wide_table``,
``mk_magnitudes_table``, ``save_calibration``, and ``save_magnitudes_ascii``
are removed.

**Still kept (read old files):** ``legacy_wide_table_to_epoch_native`` /
``ensure_epoch_native_photometry_table`` accept wide tables with column ``i``.
N2 ``2b_post_process.py`` prefers ECSV and converts a leftover ``.dat`` on
input; it does not write wide tables. Keep this dual-read until old course
``.dat`` files no longer matter, then drop it.

---

## Code health / structure

Structural revision (not new science features). Prefer touching these when
already working in the area; do not block P1 light curves on a pure cleanup
sprint.

### `plots/cmds.py` monolith (P2)

``MakeCMDs`` / ``plot_absolute_cmd`` (~1700-line module) still mixes plotting,
isochrone I/O, χ² scoring, and diagnostics. Couples tightly to the brittle
isochrone YAML loader.

**Direction:** split plot helpers, isochrone scoring, and diagnostics writers
alongside the **isochrone handling overhaul** above — not a drive-by rename.
Keep the public ``plot_cmds_from_table`` / ``MakeCMDs`` entry points stable for
course scripts.

### `extraction.py` size (P2)

``analyze/extraction.py`` (~1700+ lines) is the photometry kernel (APER/PSF,
masks, ePSF, growth). Hard to test and change in isolation.

**Direction:** extract cohesive pieces (e.g. aperture vs PSF path, ePSF
selection, diagnostic hooks) when changing that area. Do not rewrite the
detection API for N2/C7 scripts.

### `subtraction_alard_lupton.py` vs difference-image layers (P2)

The Python Alard–Lupton subtractor is large and will grow with night templates
and detection. Keep subtractor code separate from HiPS fetch and from
``diff_candidates`` linking — see **Difference images** above.

### Drop ``differential_photometry`` shim (P3)

Live code is ``calibration/photometer.py`` (``DifferentialPhotometer``) and
``calibration/calibrator.py`` (``PhotometryCalibrator``).
``analyze/differential_photometry.py`` is only a ``DeprecationWarning`` re-export.

**Direction:** remove the shim once external scripts import from
``ost_photometry.analyze.calibration``.

### Remove deprecated `estimate_fwhm` (P3, overdue)

`reduce_main(estimate_fwhm=True)` and `reduce.utilities.estimate_fwhm` are
deprecated since 0.6.0 (replaced by `measure_frame_quality` /
`reduce.quality`). The course and auxiliary scripts no longer pass
`estimate_fwhm` (checked October 2026); planned for 0.7.0 but still in
0.9.0. Remove both with the next minor release.

### Small compatibility leftovers (P3)

- Re-export stubs such as ``analyze/utils/simbad_annotate.py`` → real module in
  ``post_processing``.
- ``populate_legacy_calibration_epoch_meta`` / legacy column helpers used only
  for old wide tables — remove with the legacy-wide **read** drop.

---

## Documentation

Small option tables for `reduce_main` live in
[PIPELINE_CONFIG.md](PIPELINE_CONFIG.md#reduction-reduce_main). The items
below are larger pages that should not block a code release.

### Reduce user guide (P2)

Cover every `reduce_main` keyword (not only `shift_method` / cores / cameras):
trims, cosmic flags, stacking (`shift_all`, `stack_method`), WCS skip rules
after `shift_method="wcs"`, `validate_inputs` / `fail_on_missing_flat`, and
how `camera_info` maps FITS `INSTRUME` / `GAIN` / `READOUTM` / `CCD-TEMP` to
`cameras.json`. Keep `SHIFT_METHODS` as the name source of truth.

---

## Operational (not code debt)

| Item | Notes |
|------|-------|
| **Site extinction seed** | `data/ost_potsdam_extinction.json` is a literature seed until a campaign updates it via `scripts/aggregate_site_extinction.py`. See [EXTINCTION_COEFFICIENTS.md](EXTINCTION_COEFFICIENTS.md). |
| **Camera manufacturer curves** | QHY268 system gain and remaining dark-current traces: digitize and rebuild `cameras.json`. See **Camera catalog** under Reduce. |

---

## Suggested order

1. **P2:** Aperture correction across the field — more examples (other C7 nights with and without a flip, N2, T CrB bin 1/2, other cameras, PSF); then decide on `pier_flip_flat_correction` as the default.
2. **P2:** Light curves — night comparison with the differential product; period search on a multi-night archive series (C7 default stays off).
3. **P2:** Confusion in PSF photometry — blank-position check and `confusion_bias` for PSF.
4. **P2:** Diagnostic plots — inventory, per-epoch plots as overview + examples, merge duplicates, tiers, explanations for students.
5. **P2:** Difference images — internal night template + detection/linking + `diff_candidates.ecsv` (do not start with legacy trim or extra survey strings).
6. **P2:** Overhaul isochrone handling (refresh grids, fetch+cache, named-column loaders) **and** split `plots/cmds.py` in the same pass.
7. **P2:** Camera catalog — QHY268 system gain vs GAIN (all readout modes), then dark current for 485C / 462 / ASI2600 (needs digitized curves).
8. **P2:** Reduce user guide (`reduce_main` option catalogue).
9. **P2:** Split `extraction.py` only when touching that area; keep script-facing APIs stable.
10. **P3:** Light curves — period error with night offsets, forced photometry of all tracked stars, `flag_epoch` in the folded binning.
11. **P3:** Light curves — APER vs PSF amplitude, mag/colour-matched ensemble, aperture blend fraction.
12. **P3:** Remaining bright-star excess (PSF per position).
13. **P3:** Difference images — ZOGY backend; RASA field-wise HiPS cache / tiles; separate monitoring preset.
14. **P3:** Registration — thin method zoo; then `shift_method="drizzle"`; optional global single-grid alignment (only if course filenames are agreed).
15. **P3:** Star-wise k″ fit (optional alternative to mk_calib campaign).
16. **P3:** OST filter throughput → synphot Vega↔AB offsets.
17. **P3:** Remove deprecated `estimate_fwhm` (overdue) and the `differential_photometry` shim; drop **read** support for legacy wide tables / column `i` with its meta helpers when old `.dat` files no longer matter.
18. **P3:** Mag vs. uncertainty optional ylim / source-Poisson term, only if the log-scale QC is still hard to read.
19. **P3:** CMD — colour window for the fit, Hess underlay, header parsing (inside the loader overhaul), age×\(Z\) map / MCMC, interactive supervisor CMD.
20. **P3:** Pipeline architecture — optional hard prerequisites, checkpoint / resume.
21. **P3:** Archive pipeline — write mount sessions back to the archive.
22. **On every ccdproc release:** run the weighted-average check (see Reduce).
23. **On utilities changes:** extract only the affected area of `reduce/utilities.py`.
