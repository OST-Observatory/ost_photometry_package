# TODO

Open, prioritized work on the `ost_photometry` package.

Closed migration notes live in [ARCHITECTURE_AND_MIGRATION.md](ARCHITECTURE_AND_MIGRATION.md). Also see
[PIPELINE_CONFIG.md](PIPELINE_CONFIG.md), [DIAGNOSTICS.md](DIAGNOSTICS.md), and
[COMPATIBILITY_REPORT.md](COMPATIBILITY_REPORT.md).

**As of:** December 2026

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

### Bright stars scatter beyond `err_cal`: PSF varies across the field — done

HAT-P-20 (172 epochs, per_image, GaiaXP, 5σ, 75 calibrators per epoch):
the brightest constant stars scattered 1.66 (V) / 1.42 (B) ×
`err_cal_rand ⊕ σ_ZP,phot`. The differential curves were consistent
because the excess is spatially coherent (residual series of neighbouring
stars correlate +0.7, distant ones −0.5): per frame a gradient across the
field that the constant zero point cannot take. Cause: the PSF width
varies by 8–17 % across the sensor (fixed to the sensor, so it flips with
the meridian flip); a 1-FWHM aperture loses a position-dependent part of
the light, the aperture correction was one number per frame.

Done: `aperture_correction_surface` (default on, see UNCERTAINTIES).
Same frames, C7 photometry (2026-12-24/25, runs under
`~/prakt/data_reduction_tests/default_c7_test_HAT-P-20/run_{flatcheck_*,surface*}`):

| run | bright stars V / B | gradient y (V, half field) | flip steps V / B before → after flip correction | HAT-P-20 residual V |
|---|---|---|---|---|
| 1 FWHM | 1.66 / 1.42 | 0.042 mag | 34 / 29 mmag | 3.6 mmag |
| 1 FWHM + flip correction | 1.37 / 1.30 | 0.029 mag | 34 → 12 / 29 → 12 | 3.5 |
| 2 FWHM + flip correction | 1.09 / 1.12 | 0.004 mag | 9 → 9 / 11 → 10 | 9.1 |
| **1 FWHM + surface** | 1.21 / 1.25 | 0.009 mag | — | 3.7 |
| 1 FWHM + surface + flip correction | 1.17 / 1.22 | 0.007 mag | 14 → 9 / 20 → 12 | 3.8 |

Open (P3): the remaining ~1.2 (2 FWHM reaches 1.1) — curvature terms of
order > 2 or a PSF model per position (PSF photometry has one ePSF per
frame); whether `pier_flip_flat_correction` should become the default
(with the surface it removes only 14 → 9 mmag of flip steps in V).

### Aperture correction across the field — more examples (P2)

So far shown on one night (HAT-P-20, CDK20 + QHY600, 1-FWHM aperture).
Before the result goes into the course material, repeat the comparison
(surface off / on; `scripts/validation/calibration_checks.py`: epoch
scatter of the bright stars; spatial correlation of their residuals;
the plot `aperture_correction_surface_*`) on:

- another C7 night with a meridian flip (`default_c7_test_ATO_J080.5805_10.6719`)
  and one without;
- N2 NGC 7789 (crowded, poor-seeing nights; per-image CMD: does the
  surface change the CMD sequence width?) and NGC 6819;
- T CrB (bin 1 and bin 2 frames: does the pattern scale with the binning?);
- an archive field with another camera / telescope (QHY268, SBIG ST-8) and
  PSF photometry on one of them (one ePSF per frame has the same problem).

Collect per dataset: range of the surface across the frame, its change
with the seeing, star scatter before / after, bright-star ratio before /
after, and whether the linear / quadratic choice and the clipping hold up
with few stars (< 30). If the pattern is stable per telescope, a fixed
per-instrument map (or the surface averaged over a night) would be less
noisy than one surface per frame.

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

### Memory of registration with mixed binning — done

Registering bin-2 frames onto a bin-1 QHY600 grid (61 Mpx) needed 8–11 GB
per worker and ran a 62 GB laptop out of memory with all cores. Measured
per pixel of the reference grid: 160 B (`aa_true`) and 225 B (`wcs`) at
the same binning; the coordinate arrays of `reproject_interp` (whole
output at once) and of skimage's nearest-neighbour warp of the mask (no
fast path for order 0) dominated. Now ~100 B (~55 B for bin 2 onto
bin 1): reprojection in row strips, mask warp with
`scipy.ndimage.affine_transform`, reference read from its header; the
worker count follows the free memory (`align.alignment_workers`). Not
done: float32 reprojection, choosing the coarsest binning as the common
grid (changes the results; only if the memory is still a problem).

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

### WCS-based registration (`shift_method="wcs"`)

Optional alignment backend: solve a celestial WCS per frame if missing
(``wcs_method``, default ASTAP) and **reproject onto the reference image
WCS**. Default remains ``aa_true`` (star-triangle / astroalign) for dense
fields and sub-pixel stacks. Use ``wcs`` for large dithers, sparse fields,
filter-to-filter stacks, or as a fallback when astroalign fails.

Do **not** run ASTAP twice: alignment writes WCS onto the reduced frames;
``find_wcs_of_all_images`` is skipped after ``shift_method="wcs"`` unless
``force_wcs_determination``. Like every method, ``wcs`` writes the
reference pixel grid. Keep ``aa_true`` for N2 cluster stacks unless WCS
align is clearly better on that dataset.

### Registration follow-ups (P2)

From the method comparison (`compare_registration`). Do these before
starting drizzle.

1. **Silent drop of failed frames — done.** `align_images` returns an
   `AlignmentResult` (`registration.accounting`); every `apply_*` worker
   reports `(basename, success, note)`, the per-group summary “n of N
   frames aligned; skipped: …” is printed, and skipped frames land in
   `frame_quality.ecsv` (`aligned`, `align_note`).

2. **Stale WCS after `aa_true` — done.** `astro_align` copies the
   **reference WCS** onto the warped `CCDData`; skipped frames are reported
   (item 1). Only the tests in item 5 remain before drizzle.

3. **Dispatcher duplication — done.** `registration/backends.py`: every
   method is an `AlignmentBackend` with `prepare` (shifts, plate solutions,
   frames skipped up front) and `apply` (frame on the reference grid plus a
   `FrameTransform`). `align_frame` is the one worker; it writes the frame
   (header `ALIGNMTH`) and one YAML per frame with the same keys for every
   method (`method`, `source`, `reference`, `dx_pix`, `dy_pix`, 3×3
   `matrix` or `null` for `flow`, `flip`, extras). The old `apply_*`
   functions are thin wrappers.

4. **Thin the method zoo (P3).** Keep `aa_true` (default) and `wcs`.
   `skimage` / `aa` stay as translation-only options. Mark `own` (FFT
   phase correlation; the nested loops are gone) and `flow` (bad for stacking) as not recommended /
   explicit-only. Canonical names live in
   `ost_photometry.reduce.registration.SHIFT_METHODS`.

5. **Tests — done** (`tests/test_registration_shifts.py`, synthetic star
   fields). Shifts are `(dy, dx)` in Python axes, back onto the reference,
   for `skimage`, `own` and `aa`; `aa` keeps sub-pixel shifts; trimmed
   frames and `aa_true` (reference grid, reference WCS, uncovered edge
   masked and NaN) put the stars on the same pixels; `align_image_main`
   end to end. Bugs found and fixed: `own` misaligned every frame by 2 px
   in both axes (a ±2 index correction); failed shifts (NaN) made the
   running median of `detect_outlier` flag good neighbouring frames; a
   window longer than the series flagged the ends of a drifting short
   series; `aa_true` aborted the whole alignment on a frame without an
   uncertainty array.

### Unify alignment backends (P2 pragmatic; P3 optional global grid)

Today there are **two backend families** and **two workflow stages**.

- **Stage 1** (`shift_all=False`, N2): align lights **per filter** onto that
  filter’s reference, then stack.
- **Stage 2:** align those stacks **across filters**. Arrays must share a
  shape, so `reduce_main` pads with `make_big_images` unless
  `shift_method` is `aa_true` or `wcs` (those already warp/reproject onto
  the reference grid).

Translation-only methods (`aa`, `skimage`, `own`) still trim to overlap
and need the pad; `aa_true` / `wcs` skip it. That fork is the debt.

#### Pragmatic path (P2) — done

Every method writes the reference shape and WCS; uncovered pixels are NaN
and masked (`skimage` / `own` move whole pixels without resampling, `aa`
shifts bilinearly). `reduce_main` no longer calls `make_big_images` (kept
as a helper). Optional `crop_to_common_coverage` crops each alignment
group to the box every frame covers (`CROPCOV`). Found on the way:
stage 2 aligned the stacks inside the output directory and, for
`aa_true` / `wcs` without debug, the clean-up removed that directory with
every result; the input is no longer removed when it is the output
directory or one of its parents. The masked
`skimage` phase correlation needs ~7.6 GB per worker on full QHY600
frames; four workers ran a 62 GB laptop out of memory (silent kill), so
its worker count is now capped by `core.parallel.workers_for_memory`.
Tests: `tests/test_registration_backends.py`.

Plan as written before:


Give every backend the same contract: `fit` → `apply` → diagnostic YAML,
and **apply puts the frame on the reference pixel grid** (same shape and
origin as the reference; mask uncovered pixels). Drop `make_big_images`
from `reduce_main` and the
`if shift_method not in ("aa_true", "wcs")` branch. **Keep** the
filter-then-inter-filter two-pass so N2 still writes
`combined_trimmed_filter_*.fit` after stage 2.

Do this together with the backend protocol (follow-up 3), after
skipped-frame reporting, WCS-after-`aa_true`, and the registration tests.
Translation-only methods resample or pad **inside** `apply`;
`make_big_images` may remain as a private helper. Drizzle later plugs into
the same contract.

**Advantages:**

- One code path: no pad-then-trim vs warp split, fewer silent size bugs.
- `wcs` / `aa_true` / later drizzle look the same; a new backend only
  implements the protocol.
- Masks/NaNs instead of 0-borders (cleaner median stacks and photometry).
- Course flow and output names stay: stack per filter, then align stacks.
- `make_big_images` is no longer a workflow special case that only some
  methods hit.

**Disadvantages:**

- Translation-only must resample or pad internally; pure integer
  shift+trim is no longer the apply path (it can stay as a helper).
- Small extra cost vs today’s integer trim for `skimage` / `aa`.
- The two-pass is still two `align_images` calls; inter-filter offsets
  are not folded into stage 1.
- Dispatcher rewrite is required before this pays off (do not pad-remove
  without the protocol).

#### Optional: global single-grid alignment (P3)

After the pragmatic path: one reference (one filter or one celestial WCS)
for **all** lights *before* stacking. Stage 2 and the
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

Add `shift_method="drizzle"` (e.g. `drizzlepac` / `astrodrizzle`) after
skipped-frame reporting, WCS-after-`aa_true`, the registration tests, and
the **pragmatic** backend unification above. Do **not** start drizzle
while those are open. Drizzle belongs on the same “put this frame on the
reference pixel grid” path as `wcs` / `aa_true` (no `make_big_images`
pad), and should reuse the backend protocol once that exists. Global
single-grid alignment (optional P3) is the nicer drizzle target but is
not a prerequisite if the two-pass already emits a common grid per
filter.

### Series WCS as a view (optional P3)

`image_series.wcs` is still a stored copy of the reference-image WCS.
Matching uses `image.wcs`. A later cleanup can make the series handle a
property/view of `image_list[reference_image_index].wcs` so the two cannot
diverge. Not required for photometry.

Sparse tracks (`require_complete_intersection=False`) are a C7 script
setting; the package default stays dense for mk_calib. Other multi-image
courses can opt in later.

---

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

### Two light-curve products, not one API — done

Both products live on `light_curves.ecsv` as **columns of the same rows**
(source × filter × epoch), so every `(id, filter)` consumer keeps working:

| Product | Columns | What it is for |
|---------|---------|----------------|
| **Catalog-transformed** | `mag` / `mag_err` (`mag_cal_*`), or `flux` for unfiltered bands | Absolute level, colour, comparison to catalogs / other nights / other sites. ZP, colour term, and catalog \(\sigma\) stay in the error budget. |
| **Differential** | `dflux` / `dflux_err`, display `dmag` / `dmag_err` (from `mag_inst` only) | Shape and **depth** without a catalog ZP. |

Plots say which product they show (`lightcurve_jd_*` vs `lightcurve_diff_*`).
Open: the C7 night comparison (`4_compare_nights.py`) still uses only the
transformed product.

### Quiet comparison ensemble — differential product — done

`analyze.post_processing.differential_light_curve`: quiet ensemble from all
similar-magnitude field stars (robust preselection, then RMS without bad
epochs; leave-one-out for members), `dmag` / `dflux` with errors free of
catalog σ, `tables/light_curve_ensemble.ecsv`, `ensemble_qc_*` and
`lightcurve_diff_*` plots. See [DIAGNOSTICS.md](DIAGNOSTICS.md#light-curves).
Selection ranks by the measured RMS, not the excess RMS, so wrong error
bars cannot decide it (the HAT-P-20 test table, written with the APER error
formula before 2026-09-08, has `err_V` 8× too large and every star had
excess 0).

### Global bad-epoch flags — done

`flag_epoch` / `flag_epoch_reason` (`ensemble_incomplete`, `transparency`
vs the night's extinction trend, `ensemble_scatter`), plotted distinct from
per-star outliers. Used by the period search; not yet by the folded binning.

### Inflate photometric uncertainties — done

Done in the uncertainty overhaul (package 5): `mag_err` / `mag_err_sys` for
the transformed product, ensemble excess and Birge factor in the
common-mode error of the differential product. HAT-P-20 rerun (X < 1.3, all
constant stars, six magnitude bins): scatter / `dmag_err` 0.95–1.02,
scatter / `mag_err` 0.94–1.08. ATO (Clear, flux fallback, frames reduced
before package 3): 0.88–0.92. History below.

Error bars on the **transformed** curve include photon/sky \(\sigma_m\) and,
honestly, catalog/ZP scatter. On the **differential** curve they must not
include catalog \(\sigma\): only photometry of OOI and ensemble, plus the
ensemble’s excess RMS as systematic floor. If the quiet ensemble has 0.02 mag
excess RMS, that floor applies to `dmag_err`.

A 0.03 mag “variation” on `mag_cal_*` can still be the night **or** the
catalog; on `dmag` it should not be the catalog.

**Error budget, HAT-P-20 C7 night (October 2026, 80 aligned V frames,
20 s, 0.5 m, X ≈ 1.15, stars V ≈ 11–12):**

| Term | mag |
|------|-----|
| `err_V` in the April 2026 table (APER formula before 2026-09-08) | 0.019 |
| Current APER formula (`hypot(σ_sum, σ_sky)`) on the same frames | 0.0023 |
| Same with the empirical sky σ instead of the `UNCERT` map | 0.0026 |
| Scintillation (Young 1967 × 1.5, Osborn et al. 2015) | 0.0021 |
| Predicted differential scatter (all of the above + ensemble) | 0.0035 |
| Measured point-to-point scatter, leave-one-out | 0.0024–0.0051 (median 0.0041) |

So the old errors were too **large** (fixed bug), and current errors are
too **small** for bright stars.

**Rerun with 0.6.0 + `5eb3a64` (October 2026, reduction and photometry from
the raw frames, `run_v0.6/`):** `err_V` of the OOI is 0.0023 mag (no
overestimate), the `UNCERT` maps now match the measured sky σ (ratio
1.0–1.1; up to 1.4 where alignment interpolation smooths the pixels). The
differential point-to-point scatter is 1.3–2.5× `dmag_err`, more for bright
stars. The missing term is brightness-independent and follows the
scintillation estimate:

| Airmass | Extra scatter (V) | Young × 1.5 | Ratio |
|---------|-------------------|-------------|-------|
| 1.13–1.14 | 0.0028 | 0.0021 | 1.3 |
| 1.14–1.19 | 0.0023 | 0.0022 | 1.0 |
| 1.19–1.30 | 0.0024 | 0.0025 | 1.0 |
| 1.30–1.54 | 0.0048 | 0.0032 | 1.5 (thin clouds at the end of the night) |

B agrees (ratios 0.9–1.3 below X = 1.3).

**Scintillation term — done** (`analyze.scintillation`,
`scintillation_noise=True`, telescope catalog `data/telescopes.json`). Rerun
of the photometry with it: scatter / `dmag_err` per airmass bin is
0.96–1.08 (V) and 0.97–1.07 (B) below X = 1.3, and 1.3 above (thin clouds
at the end of the night, not flagged). That remainder is what the ensemble
excess-RMS floor below has to cover.

**Direction:** `mag_err_inflated` for the transformed product (optional ZP
floor); `dmag_err = \sqrt{\sigma_{\mathrm{OOI}}^2 + \sigma_{\mathrm{ens}}^2 +
\sigma_{\mathrm{ens,exc}}^2}` for the differential product. Periodograms use
the product they are run on.

### Residuals vs observables — done

`light_curves.ecsv` carries `fwhm` (frame median, px), `sky` (frame median
per pixel before the background subtraction), `x` / `y` (per filter; the
extraction writes `fwhm_image` / `sky_background` as photometry columns,
the bridge keeps `x_fit` / `y_fit` / … per filter). Sheet
`diagnostics/lightcurves/residuals_vs_observables_<name>_<filter>`: OOI and
a check star (quietest non-ensemble star within ±1 mag), residual minus the
nightly median vs airmass, FWHM, sky, x, y, time; Theil–Sen slope and
Spearman ρ. OOI option `transit_duration` (hours) narrows the eclipse
window (the ±0.05-phase default covered the whole HAT-P-20 night).

HAT-P-20 C7, V, out of transit (T14 = 1.85 h, 65 points, December 2026,
full C7 run in `run_observables/`, GaiaXP because CDS was down): RMS
3.8 mmag; significant trends with FWHM (7 mmag over 3.4–6.1 px), y (7 mmag
over 0.2 px) and airmass (4 mmag over 1.13–1.55), none with the sky. Check
star: x, ρ = 0.6. Within
one night every observable follows time (airmass r = 0.93 with time, FWHM
0.65, sky 0.55), so a single night does not tell them apart; several
nights or a multi-regressor fit would.

### Residuals vs observables — sensor position and joint fit — done

reduce writes the mapping frame -> aligned grid into every aligned frame
(`ALGNM11` … `ALGNM23`, `core.alignment_header`; pier flip and crop
included, `wcs`: affine fit of the WCS mapping, stacks drop it); the
extraction inverts it to `x_sensor` / `y_sensor`, which replace `x` / `y`
on the residual sheet. Last column of the sheet and
`residuals_joint_fit_<name>_<filter>.ecsv`: weighted fit of the residual
on all observables and the time in the night at once, mmag per 1σ, VIF per
term (> 10: not separable), one summary line per source in the terminal.

HAT-P-20 C7 (December 2026, `run_sensor/`; WCS copied from `run_v0.7`
because ASTAP is not installed on the laptop any more): the night has a
**meridian flip**, so the sensor position has two clusters mirrored at the
chip centre (OOI x 1520 / 1670 px, check star 1100 / 2100 px). x / y on the
sensor are then a before/after-flip switch that follows time: VIF 10⁴–10⁶,
not separable. OOI V: no significant term (single slopes: airmass, FWHM
look significant); RMS 3.8 -> 3.4 mmag. Check star V: sky
−3.4 ± 1.2 mmag per σ, RMS 8.9 -> 5.8 mmag; B: OOI none, check star FWHM
−3.2 ± 0.9 mmag per σ.

### Residuals vs observables — pier side term — done

`pier_flip` per row (alignment mapping rotated by more than 90° against
the reference; extraction, bridge, `light_curves.ecsv`). With both sides
among the used points the joint fit takes the pier side as a step (mmag)
in place of the sensor position; a per-side drift was tried and dropped:
tracking drift is nearly linear in time, so drift per side plus time
reproduce the step exactly (VIF ∞). HAT-P-20 C7 (December 2026): check star
V (x on sensor 1100 / 2100 px) step −16.6 ± 2.6 mmag, VIF 4.9, p = 2·10⁻⁹
— a flat-field difference between the two sensor regions (cf. the
day-to-day flat variations of ±1.5–2 %); OOI: flip during the transit, out
of transit the step follows time (VIF 81). Next: several nights with flips
at different times; a per-star flat correction would need the step of
many stars across the field.

### Period search from the table — done

`light_curve_period_search` (`none` default, `lombscargle`, `bls`, `both`;
`post_processing/period_search.py`) on `dmag` of `light_curves.ecsv`
(relative flux for Clear), without `flag_outlier` / `flag_saturated` /
`flag_epoch` points. Lomb–Scargle: FAP (Baluev), semi-amplitude, \(t_0\) at
the faintest point, \(\sigma_P\) after Horne & Baliunas; BLS (likelihood):
SDE > 7, depth, duration, mid-transit \(t_0\), \(\sigma_P\) from the peak
half width; frequency step \(1/(10T)\) resp. \(d_\mathrm{min}/T^2\), at most
10⁶ trial periods (note to narrow the range beyond ~95 d baseline). Notes:
fewer than two cycles, one night, daily aliases \(1/|1/P \pm 1\,\mathrm{d}^{-1}|\),
and for Lomb–Scargle the P/2 trap of eclipsing binaries.
`tables/period_search.ecsv`, `diagnostics/lightcurves/periodogram_*`
(periodogram, folds on P and 2P; ephemeris period dashed). Objects
without `period` / `transit_time` are folded on the significant measured
period with at least two cycles in the baseline (BLS first, else smallest FAP; `light_curve_period_fold`), both
products (catalog-transformed and differential), title "measured"; a BLS
duration also sets the eclipse window of the residual sheet. Tested on
synthetic data only so far (sinusoid, transit, eclipsing binary with
unequal minima: both methods find P/2, the 2P fold shows the two minima)
and on the one-night HAT-P-20 C7 curve (Lomb–Scargle FAP 10⁻⁵⁰ for the
transit, P 0.12 d < half a baseline: "no period", BLS: no range). Next: a multi-night archive series; enable it in the C7 script.

### Colour vs phase — done

`results/lightcurves/lightcurve_color_phase_<name>_<colour>`
(`plot_light_curve_color_phase`, with `light_curve_color` and a given or
measured period; `post_processing/color_phase.py`): both bands and the
colour against phase (minimum at 0, zoomed to the covered phases), colour
against brightness with a weighted line and an airmass term. Colour:
differential `dmag_f1 − dmag_f2` (level from the catalog colour rows),
catalog colour only without the differential product — on HAT-P-20 the
catalog colour gave a false slope through the transit (−0.22 ± 0.05),
the differential one none. Brightness axis: error-weighted mean of both
bands, whose noise does not correlate with the colour noise; against Δm₂
alone the band-2 noise fakes a negative slope (−σ²/Var(Δm₂)) on flat
curves. Slope and airmass term are converted to fixed m₂
(÷ (1 − w₁ s̄)). HAT-P-20 C7: d(B−V)/dV = +0.09 ± 0.05 (limb darkening:
transit deeper in B), airmass term −28 ± 5 mmag per airmass (colour
extinction between object and ensemble). Terminal line per OOI also
without a period.

### Simple shape benchmark — done

`plot_light_curve_shape_models` (default on; `post_processing/shape_models.py`):
constant, and with a period (given or measured) a sinusoid and a trapezoid
minimum (grid in centre ±0.02, total duration — narrowed by
`transit_duration` / the BLS duration —, ingress fraction) on the
differential curve; χ²/ν, p, BIC = χ² + k ln N, ΔBIC against the best.
`diagnostics/lightcurves/shape_models_<name>_<filter>` (models over the
data, the science PDF stays the data), `tables/shape_fits.ecsv`, a
terminal line. HAT-P-20 C7 V: trapezoid χ²/ν 0.94, depth 22.8 mmag, 1.85 h;
constant ΔBIC +996, sinusoid +414. An ensemble star (id 12) also "prefers"
a trapezoid: its pier-flip step — the benchmark cannot tell systematics
from the star.

### Pier-flip flat correction — done

HAT-P-20 C7 (archive frames, December 2026), window ±32 min around the
meridian flip: all stars +16 mmag (V) / +28 mmag (B) fainter (common, FWHM
3.9 → 4.2 px; cancels in every relative calibration). Star-wise steps
against that common mode scatter by 29 / 23 mmag (errors ~2 mmag), mostly
linear in the displacement on the sensor: +21 ± 1 (V) / +16 ± 1 (B) mmag
per 1000 px in y — an antisymmetric flat error of ~2 % per 1000 px (cf.
day-to-day flat variations ±1.5–2 %); 15 / 11 mmag left after the
gradient. The flip rotates the field by 180° about ~(1592, 1063); the OOI
sits near it (1514, 1031 → 1671, 1096): own step ~1.4 mmag predicted,
+1.8 measured in `dmag`. The catalog zero point rests on 11–12 stars per
frame (of 57 GaiaXP candidates): it moves by ~7 mmag → the jump in the
catalog-transformed curve.

Done: `pier_flip_flat_correction` (`PierFlipFlatStep` after correlation,
`analyze/pier_flip_flat.py`): per night and filter
`m = a_star + c_frame + ε(x, y)`, ε odd polynomial about the rotation
centre (order 3, linear below 25 stars), OOI out, variables clipped;
`mags_fit` / `flux_fit` / `flux_err` of the night corrected
(`flat_flip_correction`). HAT-P-20: star-wise steps 24.5 → 7.1 mmag (V),
19.1 → 8.7 (B); catalog-transformed OOI step +11.7 → +1.2 mmag (V),
+15.3 → +6.8 (B); catalog steps of all stars 28 → 13 mmag rms (V).

Why only 11–12 of 57 GaiaXP calibrators per frame: detection, not the
catalog — at `multiplier_background_rms = 10` (20 s) only 50 stars are
found on all frames of both filters, and `magnitude_range = (12, 15)` cuts
the brightest well-measured ones (V 11–12). C7 had the same values.

Done: detection threshold 5σ everywhere (package default; C7
`2_obtain_flux.py` incl. ePSF, `archive_light_curve`, `mk_calib_photometry`).
HAT-P-20 with 5σ and `magnitude_range = (10.5, 15)`: 94 tracked stars,
33 calibrators per frame (26–34) instead of 11, catalog step rms 13.5 mmag.
Noise detections drop out because a star has to be found on (nearly) every
frame.

### Archive field test HD 229588 — findings (2026-12-22)

Archive run of the field "HD 229588" (Sep 2024, QHY600 4x4, Clear 30 s,
2 nights, 404 frames, 311 stars on all frames). The pointing target is
Gaia DR3 4504497623459700992 = **MGAB-V1289** (VSX: EA/HW, HW Vir type,
P = 0.106832 d, 16.6–19.2 mag g); the archive files the frames under
HD 229588. Fixed (see CHANGELOG): aligned frames got the reference's
`DATE-OBS`; forced photometry of the OOI (APER and PSF, default on);
deep-eclipse outlier flags (runs measured with their faint flanks);
period ambiguity and red noise; short darks as bias; Clear-only series;
clear message for an unresolved object name; the `OBJECT` header in the
plan report; `frame_quality.ecsv` JD from `DATE-OBS`.

Rerun with these fixes: all 404 frames kept (45 with the target forced,
before 45 frames rejected), the primary eclipse is complete (relative flux
down to ~0.09, ≈ 2.5 mag, consistent with VSX 16.6–19.2 g; reflection
effect visible when folded on the VSX period). LS P = 0.1337 d is now
"period ambiguous" (β = 2.9, Δχ² = 2.9 to the 0.1819 d alias), not
"usable"; field stars with spurious hour periods are ambiguous too,
including the EW and VAR stars on daily aliases (explicit daily-alias
comparison, 2026-12-23).

Open:

- **Period error with night offsets (P3).** Simulation: 3 nights of 4 h,
  P = 0.8 d (~2.5 cycles), 1 % zero-point offsets from night to night:
  in 4 of 25 cases P is 3–4 % off at a quoted `period_err` of 0.1 %
  (Horne & Baliunas ignores the offsets). Fit per-night offsets with the
  sinusoid (linear least squares on night-demeaned sin / cos bases) or
  inflate the error from the spread between that fit and the plain one. Daily aliases of two nights and the phase coverage are done
  (compared explicitly, `phase_gap`).
- **Forced photometry of all tracked stars (P3).** Only the objects of
  interest are forced; faint field variables (deep Mira minima) still
  lose frames in the intersection.
- **OOI position from the frames — not done (decision).** `OBJCTRA` /
  `OBJCTDEC` is the pointing, not the object: in this field the archive
  name (HD 229588) and the pointing (the Gaia star) differ, and forced
  photometry would measure the wrong star under the requested name. The
  run stops and asks for `ra_object` / `dec_object` instead.
- The August 2024 part (2x2, Clear/V/R, 172 frames) has neither darks nor
  bias in the archive and stays unreduced.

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

### Aperture correction from growth curve (P3)

APER radii are in FWHM by default (`radii_unit='fwhm'`): **one** radius
per frame, scaled to that image’s FWHM. What is still missing is a **common
flux scale**: measure in a relatively small aperture (better SNR, less
blend) and correct to total light from the growth curve of isolated bright
stars (DAOPHOT `PHOT` style). One correction **per image**, optionally a
mild magnitude-dependent curve — not a unique radius per star.

The existing `photometry_radial_growth_curve` diagnostic is a plot of the
brightest star, not a fitted encircled-energy curve applied to the table.

**Advantages:** small measuring aperture (less neighbour light, less sky)
while magnitudes stay comparable to catalog / other epochs; seeing changes
are absorbed in the correction rather than in a huge raw aperture.

**Disadvantages:** needs isolated bright stars and a stable PSF; crowded
N2 fields are still better as `PSF`; a noisy growth curve injects a
zero-point error into every star; light curves must freeze the correction
(per night / visit), not refit from a different star each epoch.

**Direction:** optional, default off. Do after image-adaptive APER is in
use on a real APER run. Do **not** treat this as per-object Kron/`MAG_AUTO`.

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

### Drop legacy wide magnitude tables / column `i` — write path done

Pipeline and post-process **write** only epoch-native ECSV (``id``).
``write_legacy_wide_magnitudes_dat``, ``calibrated_epochs_to_legacy_wide_table``,
``mk_magnitudes_table``, ``save_calibration``, and ``save_magnitudes_ascii``
are removed.

**Still kept (read old files):** ``legacy_wide_table_to_epoch_native`` /
``ensure_epoch_native_photometry_table`` accept wide tables with column ``i``.
N2 ``2b_post_process.py`` prefers ECSV and converts a leftover ``.dat`` on
input; it does not write wide tables. Keep this dual-read until old course
``.dat`` files no longer matter, then drop it (P3 below).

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

### Remove deprecated `estimate_fwhm` (P3)

`reduce_main(estimate_fwhm=True)` and `reduce.utilities.estimate_fwhm` are
deprecated since 0.6.0 (replaced by `measure_frame_quality` /
`reduce.quality`). The course and auxiliary scripts no longer pass
`estimate_fwhm` (checked October 2026), so both can go in the next minor
release.

### Small compatibility leftovers (P3)

- Re-export stubs such as ``analyze/utils/simbad_annotate.py`` → real module in
  ``post_processing``.
- ``populate_legacy_calibration_epoch_meta`` / legacy column helpers used only
  for old wide tables — remove with the legacy-wide **read** drop.
- Deprecated preset aliases (``n2_stack``, ``c7_variable``, …) are **already
  removed**; use canonical preset names only.

### `old_legacy_function/` — removed

Archived Image-based ZP/plot helpers outside ``src/`` are gone. Do not restore.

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

1. **Done:** Light curves — residual follow-ups: sensor position, joint residual fit, pier-side step (honest \(\sigma\), residuals vs observables, differential product, quiet ensemble and `flag_epoch` before).
2. **P2:** Camera catalog — QHY268 system-gain vs GAIN (all readout modes), then dark current for 485C / 462 / ASI2600.
3. **Done:** Registration tests (axes, `aa_true`, shift outliers; fixed the 2 px offset of `own` and NaN-triggered outlier flags).
4. **Done:** Registration — backend protocol (`prepare` → `apply` → YAML) and pragmatic unification: every method on the reference grid, `make_big_images` out of the workflow, optional `crop_to_common_coverage`; filter-then-inter-filter kept.
5. **P2:** Difference images — internal night template + detection/linking + `diff_candidates.ecsv` (HiPS fetch hardening is done; do not start with legacy trim or extra survey strings).
6. **P2:** Diagnostic plots — inventory, per-epoch plots as overview + examples, merge duplicates, tiers, explanations for students (see *Diagnostic plots*). Light curves: calibrator count (5σ), period search, colour vs phase, shape benchmark, pier-flip flat correction done.
7. **P2:** Overhaul isochrone handling (refresh grids, fetch+cache, named-column loaders) **and** split `plots/cmds.py` in the same pass.
8. **P2:** Split `extraction.py` only when touching that area; keep script-facing APIs stable.
9. **P3:** Light curves — period error with night offsets, forced photometry of all tracked stars (HD 229588 follow-ups).
10. **P3:** Light curves — APER vs PSF amplitude, mag/colour-matched ensemble, aperture blend fraction.
11. **P3:** Difference images — ZOGY backend; RASA field-wise HiPS cache / tiles; separate monitoring preset.
12. **P3:** Registration — thin method zoo; then `shift_method="drizzle"`; optional global single-grid alignment (only after the pragmatic path, and only if course filenames are agreed).
13. **P3:** Star-wise k″ fit (optional alternative to mk_calib campaign).
14. **P3:** OST filter throughput → synphot Vega↔AB offsets.
15. **P3:** Drop remaining **read** support for legacy wide tables / column `i` (adapter dual-read), when old `.dat` files no longer matter; drop related legacy meta helpers.
16. **P3:** Remove `differential_photometry` deprecation shim once imports use `analyze.calibration`; remove deprecated `estimate_fwhm`.
17. **P3:** Mag vs. uncertainty optional ylim / source-Poisson term, only if the log-scale QC is still hard to read.
18. **P3:** CMD colour window for the isochrone fit (`color_fit_range`), when a mag-only cut is not enough.
19. **P3:** Hess / density underlay on crowded CMDs (default off).
20. **P3:** Parse isochrone headers — only if not already done by the loader overhaul.
21. **P3:** Discrete age×\(Z\) map / MCMC, after the new loader exists.
22. **P3:** Interactive supervisor CMD (optional GUI; batch/PDF stay static).
23. **P3:** Aperture correction from growth curve (optional APER; one correction per image, not per star).
24. **P2:** Reduce user guide (`reduce_main` option catalogue).
25. **P3:** Archive pipeline — write mount sessions back to the archive.
26. **On utilities changes:** extract only the affected area of `reduce/utilities.py`.
