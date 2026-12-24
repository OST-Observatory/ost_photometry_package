# Pipeline configuration

Analysis scripts pass a `[PipelineConfig](../src/ost_photometry/analyze/pipeline/config.py)` to `Observation.run_pipeline()`. The options below are the main **typed choices** that control WCS, extraction, correlation, and calibration. They are independent of the N2/C7 course scripts; use this guide to pick settings for any field, survey, or lab run.

For breaking renames and named presets (`linear_fit_per_image`, `linear_fit_per_night`, …) see [ARCHITECTURE_AND_MIGRATION.md](ARCHITECTURE_AND_MIGRATION.md).

## Quick start

```python
from ost_photometry.analyze.pipeline import PipelineConfig

# Named recipe (calibration fields only; other steps keep defaults)
config = PipelineConfig.from_preset("linear_fit_per_night")

# Or build explicitly
config = PipelineConfig(
    wcs_method="astap",
    photometry_extraction_method="PSF",
    correlation_method="astropy",
    calibration_strategy="linear_fit",
    calibration_grouping="per_night",
    extinction_mode="none",
    color_term_fit="auto",
)
```



## Option reference


| Config field                   | Values                                                             | Pipeline step                   | Role                                                            |
| ------------------------------ | ------------------------------------------------------------------ | ------------------------------- | --------------------------------------------------------------- |
| `wcs_method`                   | `astrometry`, `astap`, `twirl`                                     | WCS                             | Astrometric solution per image                                  |
| `n_cores_multiprocessing`      | `int` or `None` (default `None` → half the CPUs)                   | Extraction (multi-image)        | Worker processes; `None` or `<= 0` uses `cpu_count() // 2`      |
| `photometry_extraction_method` | `PSF`, `APER`                                                      | Extraction                      | PSF fitting vs aperture photometry                              |
| `radii_unit`                   | `fwhm` (default), `arcsec`, `pixel`                                | Extraction (`APER`)             | Unit of `radius_aperture` / annulus radii (default 1.0 / 2.5 / 4.0 FWHM) |
| `poor_seeing_radius_aperture` / `poor_seeing_fwhm_arcsec` | float or `None` (default `None`) / float (default `4.0`) | Extraction (`APER`) | Smaller aperture (in `radii_unit`) for images with FWHM above the threshold: less light of unresolved faint stars in crowded fields |
| `cosmic_ray_removal`           | `auto`, `always`, `never` (bool `True`/`False` still accepted)     | Extraction                      | Skip lacosmic when reduction set `CRIDENT` / `cosmics_*`        |
| `psf_find_in_residuals`        | `True`, `False` (default `False`)                                  | Extraction (PSF)                | If False, fit finder positions only (no residual re-find)       |
| `finder_sharpness_range` / `finder_roundness_range` | tuples (defaults `(0.2, 1.0)` / `(-1.0, 1.0)`) | Extraction                      | Shared quality cuts. IRAF remaps a DAO-style signed roundness window to `(0, 0.5)` (IRAF ellipticity, not DAO ±1). |
| `finder_min_separation_fwhm`   | float (default `1.0`)                                              | Extraction                      | `min_separation = max(2, int(fwhm * factor))`                   |
| `finder_fwhm_scale_range`      | tuple or `None` (default `(0.5, 2.0)`)                             | Extraction                      | After detection, keep sources whose finder FWHM is this factor times the image FWHM. `None` disables. IRAF only (needs a `fwhm` column). |
| `annotate_image` / `annotate_reference_image` | `True`, `False` (default `True`)                          | Simbad annotate                 | Overlay Simbad objects on each filter's reference image (after extraction) |
| `magnitude_limit_image_annotation` | float or `None` (default `None`)                           | Simbad annotate                 | TAP + plot: keep objects brighter than this mag (band from `filter_magnitude_limit_image_annotation`, default `V`). Clusters (`OpC`, `GlC`, `Cl*`, `As*`) are kept even without a flux in that band. TAP `ra`/`dec` are degrees. |
| `filter_magnitude_limit_image_annotation` | `"V"`, `"B"`, … or `None`                              | Simbad annotate                 | Photometric band for the magnitude cut |
| `simbad_annotate_otypes`       | list of types or `None` (default `None`)                       | Simbad annotate                 | Hierarchical types, e.g. `["Star", "Galaxy", "Cl*"]` → TAP `otype = 'Star..'` |
| `simbad_annotate_require_common_name` | `True`, `False` (default `False`)                     | Simbad annotate                 | Only objects with a SIMBAD `NAME …` identifier |
| `simbad_annotate_criteria`     | ADQL fragment or `None`                                        | Simbad annotate                 | Extra TAP `WHERE` clause, ANDed with the cuts above |
| `correlation_method`           | `astropy`, `own`                                                   | Correlation (intra/inter)       | Match detections across exposures                               |
| `protected_object_ids`         | list of row indices                                                | Correlation (intra/inter)       | Explicit reference-image rows to keep (any object type)         |
| `protect_ooi`                  | `True`, `False`                                                    | Correlation (intra/inter)       | Auto-add identified objects of interest to the protected set    |
| `protect_calibration_objects`  | `True`, `False`                                                    | Correlation (intra/inter)       | Auto-add catalog-matched calibration stars to the protected set |
| `calibration_strategy`         | `median_zp`, `linear_fit`                                          | Calibration                     | ZP-only vs linear T/ZP fit                                      |
| `calibration_grouping`         | `per_image`, `per_night`, `ensemble`, `fixed`                      | Calibration                     | How coefficients are shared across epochs                       |
| `extinction_mode`              | `none`, `tabulated`, `from_comparison_stars`, `from_value_airmass` | Extinction fit + calibration    | Whether/how to correct for airmass                              |
| `extinction_order`             | `first`, `second`                                                  | Calibration                     | Apply k′ only, or also k″ (tabulated / `k_second`)              |
| `k_second`                     | `{filter: float}` or `None`                                        | Calibration                     | Optional per-filter k″ overrides                                |
| `color_term_fit`               | `always`, `auto`, `never`                                          | Calibration (`linear_fit` only) | Color-term handling in linear fit                               |
| `uncertainty_mode`             | `fit_errors`, `flux_monte_carlo`, `both`                           | Calibration                     | Propagated `err_cal_*` after calibration apply                  |




### `wcs_method`


| Value        | When to use                                    | Requirements / notes                                         |
| ------------ | ---------------------------------------------- | ------------------------------------------------------------ |
| `astap`      | Default; fast blind solve                      | ASTAP binary on `PATH`                                       |
| `astrometry` | Highest accuracy when it converges             | Local [astrometry.net](https://nova.astrometry.net/) install |
| `twirl`      | Small fields with Gaia-visible stars           | Internet for catalog query                                   |


WCS must succeed (or be copied from another filter) before extraction and correlation. `hips_reference_subtraction_wcs_method` can override `wcs_method` for the optional HiPS subtraction step only. Default solves the reference image and copies that WCS onto every frame (`image_series.set_wcs(..., broadcast=True)`). Set `wcs_solve_all_images=True` for native (unaligned) series so each `image.wcs` is solved; `image_series.wcs` stays the reference-frame solution for plots and FOV.

### `photometry_extraction_method`


| Value  | When to use                                        | Notes                                                                          |
| ------ | -------------------------------------------------- | ------------------------------------------------------------------------------ |
| `PSF`  | Crowded fields, variable seeing, course default    | Needs enough PSF stars (`minimum_n_eps_stars`–`maximum_n_eps_stars`); ePSF path in single-image mode |
| `APER` | Very sparse fields, quick checks, extended sources | Radii in FWHM by default; `radii_unit='arcsec'` / `'pixel'` with explicit radii |


Both methods feed the same downstream tables (`mag_<filter>`, `err_<filter>`). Choice does not change calibration strategy, but PSF is usually preferred when stars overlap.

**Unusable frames in multi-image extraction** (`extraction_mode="multi"`, C7): if a frame cannot determine an ePSF (too few usable stars, NaN/inf cutouts, empty photometry table) it is **skipped** with a warning and the rest of the series continues. If the reference image is skipped, the first remaining frame becomes the reference. If **every** frame fails, extraction still raises. Single-image mode (`extraction_mode="single"`, typical N2) still fails immediately on that image.

### Forced photometry of the objects of interest: `forced_photometry_ooi`

`forced_photometry_ooi=True` (default): when the star finder misses an
object of interest on a frame — a deep eclipse, a faint minimum, a nova
before outburst — the object is measured at its known sky position anyway
(proper motion applied): `APER` puts the aperture there, `PSF` fits only
the flux with the position fixed on the residual image (all other stars
removed). The row is flagged `forced` (column `forced` = 1 in
`light_curves.ecsv`, open markers in the light-curve plots). Without it the
correlation drops the whole frame because the protected object is missing
on it (HW Vir binary MGAB-V1289: 22 frames, the whole primary eclipse).
A detection within `forced_photometry_radius_fwhm` (default 1) FWHM of the
position counts as the object. The flux may be zero or negative (no
magnitude then); the flux and differential light curves keep it.

### APER radii: `radius_aperture`, `inner_annulus_radius`, `outer_annulus_radius`, `radii_unit`

One **radius per image** (not per star), in `radii_unit`:

| `radii_unit` | Radii | Defaults (`None`) |
| ------------ | ----- | ----------------- |
| `fwhm` (default) | multiples of each image's FWHM | 1.0 / 2.5 / 4.0 |
| `arcsec` | arcsec, with the pixel scale of the image's WCS | 5 / 7 / 10 |
| `pixel` | pixels | none: all three must be set |

Radii must satisfy `aperture < annulus inner < annulus outer`. With `fwhm`
every frame and every stack measures the same fraction of its stars, also
when the seeing changes or a stack is much broader than its frames (a fixed
4″ aperture held less than half the flux of the 12 px FWHM NGC 7789 stack).
The aperture correction (see `aperture_correction` in DIAGNOSTICS) brings
all images to a common flux scale; `aperture_correction_surface` (default
`True`) adds its variation across the field, because the PSF changes
across the sensor and a 1-FWHM aperture loses a position-dependent part of
the light (see UNCERTAINTIES, "Aperture correction across the field"). The limiting magnitude uses the same
aperture unless `aperture_radius` is set (then in `radii_unit`).

**Poor seeing in crowded fields:** `poor_seeing_radius_aperture` (in
`radii_unit`, default `None` = off) replaces `radius_aperture` for every
image whose FWHM exceeds `poor_seeing_fwhm_arcsec` (default 4″; needs the
pixel scale, otherwise the normal radius is kept with a note). The light of
unresolved faint stars in the aperture is skewed: the typical faint star
appears too faint, a few much too bright, the mean is unbiased (see
`confusion_bias` in DIAGNOSTICS and "Accuracy" in UNCERTAINTIES). A smaller
aperture holds less of it: on the NGC 7789 stack in 5.5″ seeing the
faint-end offset against a good night drops from +76 to +50 mmag with
0.7 FWHM instead of 1 FWHM. It does not remove it. The aperture
correction brings both to the total flux; it is larger and slightly less
precise for the small aperture.
Example: `poor_seeing_radius_aperture=0.7`.

Removed (error): `aperture_scale_with_fwhm`, `aperture_fwhm_factor`,
`inner_annulus_fwhm_factor`, `outer_annulus_fwhm_factor` — use
`radii_unit='fwhm'`.

### `cosmic_ray_removal`


| Value    | When to use                                      | Notes |
| -------- | ------------------------------------------------ | ----- |
| `auto`   | Default after reduction that sets cosmic flags   | Skips lacosmic if `CRIDENT`, `cosmics_rm`, `cosmics_msk`, or legacy `cosmic_mas` is set |
| `always` | Force lacosmic even if reduction already ran     | Bool `True` maps here |
| `never`  | Never run lacosmic in analysis                   | Bool `False` maps here; use when you handle cosmics elsewhere |

Reduction writes `CRIDENT=True` plus `cosmics_rm` (interpolated) or `cosmics_msk` (mask-only); stacks of at least three frames add `CRCLIP` (rejected by the sigma clipping). The finder still respects the image mask.

When lacosmic runs, `read_noise` and `saturation_level` (`None` by default) come from the header keywords `RDNOISE` and `SATLEVEL` that the reduction writes: electrons per pixel for the image times `EXPTIME`, converted for stacks (read noise of the weighted mean at the total exposure, lowest saturating rate). Images without them fall back to 8 e- / 65535 with a note; explicit values always win.

### Saturation and calibrator quality

| Option | Default | Role |
|--------|---------|------|
| `saturation_fraction` | 0.9 | `saturated` when a pixel within the measurement radius reaches this fraction of `SATLEVEL` (frame before 2D background subtraction) |
| `calibrator_max_masked_fraction` | 0.05 | Calibrators with a larger masked aperture fraction are excluded in every case |
| `ooi_calibrator_exclusion_arcsec` | 5.0 | Objects of interest are never calibrators or comparison stars: by photometry id and, in case the correlation did not identify them, every detection within this radius of their coordinates |
| `calibrator_max_confusion_bias` | 0.005 | Calibrators whose `confusion_bias` (APER, mag) exceeds this in any filter are left out (crowded fields, poor seeing; matters with deep catalogs such as Stetson). `None` disables; skipped when too few remain |

Saturated, non-positive or too-masked measurements are excluded from the
calibrators however few remain. See [UNCERTAINTIES.md](UNCERTAINTIES.md).

### `scintillation_noise`

Atmospheric scintillation is a relative flux error that is the same for
bright and faint stars and does not cancel in differential photometry. After
the extraction, `ExtractionStep` adds it in quadrature to `flux_err` /
`mags_unc` of every source (so to `err_*`, `mag_inst_err`, `dmag_err` and the
calibration weights); the photon / sky error stays in `flux_err_phot`.

`σ_S² = 10⁻⁵ C_Y² D^(−4/3) t⁻¹ X³ exp(−2h / 8000 m)` (Young 1967 in the form
of Osborn et al. 2015, eq. 7), with the aperture `D` in m, `EXPTIME` `t` in s
(the summed exposure for stacks), airmass `X`, site altitude `h` from
`observatory_location`.

| Option | Default | Role |
|--------|---------|------|
| `scintillation_noise` | True | Add the term; `False` keeps the photon / sky error only |
| `scintillation_coefficient` | 1.5 | `C_Y`; Osborn et al. find Young's coefficient too low by a median 1.5 |
| `telescope_aperture_m` | None | Aperture in m; `None` uses `TELESCOP` (else `FOCALLEN` ± 2 %) and `data/telescopes.json` |

The catalog holds the OST telescopes from the OST wiki: CDK20 (508 mm), C14,
C11, C8, RASA 11, TS 130 mm APO and the H-alpha solar telescopes. A
telescope that is not in it gets no term and a warning. Typical values:
CDK20, 20 s, X = 1.15: 0.0022 mag; 300 s: 0.0006 mag. On the HAT-P-20 test
night this term was the missing part of the differential scatter (see
[TODO.md](TODO.md), light-curve uncertainties).

### `psf_find_in_residuals`


| Value   | Behaviour |
| ------- | --------- |
| `False` | Default. Fit the positions from `find_stars` only (`PSFPhotometry`). |
| `True`  | Legacy iterative search on residuals (`IterativePSFPhotometry`, `mode="all"`). Can add false detections. |

### `correlation_method`


| Value     | When to use                                 | Notes                                       |
| --------- | ------------------------------------------- | ------------------------------------------- |
| `astropy` | Default; standard OST pipelines             | Duplicate handling: smallest sky separation |
| `own`     | Legacy / reproducibility with older scripts | Duplicate handling: first match in list     |


Requires a valid WCS. Affects intra-filter tracking (same object across exposures) and inter-filter matching (B with V on the same night). Tune `separation_limit`, `max_pixel_between_objects`, and `exposure_pairing` if matches fail. Catalog matching uses the separate `calibration_match_radius` (default 2″).

**Intersection vs sparse tracks** — default `require_complete_intersection=True` keeps only stars found on every remaining frame (mk_calib / stacked N2). Long C7 visits should set `require_complete_intersection=False` and `min_detection_fraction` (e.g. 0.3). The fraction is then the only completeness criterion (`n_allowed_non_detections_object` is ignored; it only matters in dense mode, where it decides which objects are removed before bad frames are rejected). Photometry tables keep native rows and a shared `id`; light curves drop non-finite epochs.

**Frame WCS** — matching uses `image.wcs` per frame **when the series is not registered**. `image_series.wcs` is the reference-image WCS (plots, FOV, catalog cone). After a successful `aa_true` / `wcs` warp, frames share a pixel grid: intra-filter tracking then matches **in pixels** (`correlation_coordinates="auto"` / `"pixel"`) and calibration epoch RA/Dec use the series WCS. Independent `wcs_solve_all_images=True` solutions on that grid make the same pixel look like a different sky position and mix track IDs — keep it **False** when reduce used `shift_all=True`. Use `wcs_solve_all_images=True` only for native (unwarped) pixels.

**`correlation_coordinates`** — `"auto"` (default) checks the median pixel shift vs the reference; if it is ≲ 4 px the series is treated as registered and tracks are joined in pixel space (`max_pixel_between_objects`, default 3 px). `"pixel"` / `"sky"` force that choice. Inter-filter matching stays on the sky.

**`correlation_link_mode`** — `"to_reference"` (default) matches every frame to the reference; tracks are exactly the reference-frame detections. `"sequential"` seeds on the reference and walks outward in both time directions, linking each frame from every track's **last known** detection (a miss on one frame does not end the track), starts new tracks for unmatched detections, and finally drops members that walk off the track anchor. It can therefore keep stars that the reference frame missed. Sequential vs to_reference barely matters if matching is still on noisy per-frame WCS; pixel matching on an aligned grid is the identity-preserving mode for C7.

**Track QC** — after intra-filter correlation every filter gets `diagnostics/correlation/track_qc_<filter>.<ext>` and `track_qc_<filter>.ecsv` (`correlation_track_qc`, on by default) and a one-line summary `Track QC (V): 325 tracks, median completeness …, median position scatter …, N suspect track(s); M of 173 frames shifted > 3 px vs reference`. Panels: (a) tracks matched per frame — dips mark clouds or bad frames; (b) median pixel shift of each frame vs the reference — a registered series (`aa_true`/`wcs` with `shift_all`) stays inside the dotted ±match-radius band, a translation-only (`aa`) or unaligned series drifts and then `correlation_coordinates="auto"` matches on the sky; (c) completeness histogram with the `min_detection_fraction` cut; (d) maximum position offset of each track from its median position vs instrumental magnitude — points above the dashed match radius (red) are tracks that mixed two stars; (e) RMS of the instrumental magnitude per track after removing the per-frame median offset (clouds), so high RMS means identity error or variable, the object of interest is the orange star; (f) field map coloured by position scatter with the residual vectors of the most-shifted frame, which reveals rotation/scale residuals of the registration.

**Identity QC** — in pixel mode the intra step additionally prints `Track position QC: … N track(s) spread > 3.0 px`; a track that spreads over several pixels mixes different stars. The light-curve step repeats the check on the sky (`Track identity QC (V): …`), `calibrator_variability_stats.ecsv` gets `pos_rms_arcsec` / `pos_max_arcsec`, and the check-star QC panels print the maximum position offset. Level jumps in a calibrator light curve **with** a small position scatter point at calibration (zero point / colour term), jumps **with** a large scatter at correlation.

**`ooi_separation_limit`** — sky radius for finding the science target(s) on the reference image. Default `None` means **at least 5″** (or `separation_limit` if that is larger). Tightening `separation_limit` for crowding does not hide the OOI.

**Reference image** — `reference_image_index=0` or `"auto"` (most finite detections, then smallest FWHM) after extraction. C7 uses `"auto"`; N2 stays `0`.

**Protected objects during correlation** — sources are combined (deduplicated) into one set of reference-image row indices:

1. `protected_object_ids` — explicit list (any science case)
2. `protect_ooi=True` — objects of interest after identification (C7 variables)
3. `protect_calibration_objects=True` — catalog-matched comparison stars (mk_calib, extinction fields)

All three can be active at once, e.g. a variable star in a field that also needs calibration stars preserved:

```python
PipelineConfig(
    protect_ooi=True,
    protect_calibration_objects=True,
    protected_object_ids=[42],  # optional extra row, e.g. a known comparison star
)
```

Intra correlation uses `correlate_preserve_objects`; inter correlation resolves IDs on the reference filter before matching across bands.

**Rename (July 2026):** `protect_reference_obj` was renamed to `protect_ooi`. The old name still works as a `PipelineConfig` alias.

### `calibration_source`: the calibration catalog

| Value | Catalog | Bands | Coverage |
|-------|---------|-------|----------|
| `auto` (default) | first of `calibration_auto_sources` (default Stetson → APASS → GaiaXP → SDSS DR12) with at least `calibration_auto_min_stars` (20) stars in every filter | — | — |
| `Stetson` | Stetson's and Landolt's standards, Pancino et al. 2022 (Vizier `J/A+A/664/A109/table5`); variables and binaries removed | U B V I (R sparse), errors of a few mmag, to V ≈ 18 | standard fields and many clusters (NGC 7789, 188, 2420, 6791, 6939, 6940, 7142, 7790, M 67, M 11, …) |
| `APASS` | APASS DR9 (`II/336/apass9`) | B V g′ r′ i′ (R, I from r′, i′, Lupton) | all sky, about 10–17 mag; blends in crowded fields |
| `GaiaXP` | Gaia DR3 synthetic photometry from the XP spectra (`I/360/syntphot`); a band only where its flag marks the validated G / BP−RP range; sources with BP/RP flux excess beyond 3σ (blends) dropped; errors from the fluxes (photon part only) | U B V R I and u g r i z (u noisy: about 25 mmag) | all sky, G ≲ 17.65; BP/RP windows of 3.5″ × 2.1″ blend in dense cluster cores |
| any key of `vizier_dict` | free Vizier catalog (`calibration_parameters.vizier_dict` / `catalog_properties_dict`), e.g. `SDSS_Release_16` (u g r i z), `Pancino_2022` (all collections, no flag cut), `UCAC4`, `GSPC2.4` | per catalog | per catalog |
| `vsp`, `simbad`, `simbad_vot` | AAVSO VSP chart, Simbad, Simbad VO table (`path_calibration_file`) | | VSP: only AAVSO standard fields by default; `vsp_standard_fields_only=False` takes the comparison stars of any field |

`GaiaXP` comes before SDSS DR12 in the default `auto` order: all sky, and
SDSS saturates near 14 mag. It takes u and z (and g r i where APASS is too
thin). It is also the independent reference of
`scripts/validation/gaia_synthetic_comparison.py`: calibrated on Gaia, check
against Stetson instead.
NGC 7789, 2025-06-19, against Stetson: zero point +11 / +8 mmag (B / V) with
GaiaXP (Gaia itself +10 / +4 off Stetson), +28 / +48 with APASS; magnitude
trends flat with both.

**When CDS does not answer** (Strasbourg: VizieR, Simbad, Sesame, xMatch),
the queries go to the US mirrors (`ost_photometry.core.services`; one probe
per run with a one-row query, so a CDS that answers every request with an
error counts as down; a warning names the mirror):

| Service | Without CDS |
|---------|-------------|
| Stetson, VSX (known variables) | VizieR mirror `vizier.cfa.harvard.edu` |
| GaiaXP | Gaia archive of ESA, else ARI Heidelberg (`gaiadr3.synthetic_photometry_gspc`, the same table) |
| Gaia DR3 (cluster selection) | Gaia archive of ESA, else ARI Heidelberg (`gaiadr3.gaia_source`) |
| Simbad (`simbad`, overlays, proper motions) | `simbad.harvard.edu` |
| Object names | Simbad mirror, then NED (Sesame is CDS only) |
| APASS, SDSS and other large VizieR catalogs | not available: `auto` skips them, a direct choice stops with a clear message |

So `auto` still calibrates: Stetson in standard fields, GaiaXP elsewhere.
`OST_PHOTOMETRY_VIZIER_SERVER` / `OST_PHOTOMETRY_SIMBAD_SERVER` fix a
server without the probe.

`auto` logs its choice ("Calibration catalog (auto): Stetson (B 237, V 261
stars)"); sources without one of the filters are skipped without download
(Stetson and APASS have no u, z: GaiaXP takes those). The magnitude system
(Vega / AB) follows the catalog actually used. One catalog serves all
filters of a run, so colour indices stay in one system. Stetson reaches
fainter than APASS: widen `calibration_catalog_mag_range` (e.g. 12–17.5)
to use it; `calibrator_max_confusion_bias` keeps confusion-biased faint
stars of a poor-seeing image out of the fit.

NGC 7789 (two nights, APER, independent check against Gaia DR3 synthetic
Johnson photometry): with APASS the zero point is +16 … +33 mmag off Gaia
(APASS itself is +11 / +32 mmag off in B / V); with Stetson (chosen by
`auto`, range 12–17.5) −13 … +2 mmag, from about 600 instead of about 200
calibrators, and smaller zero-point errors (V, 2025-06-19: 9.3 → 6.6 mmag).
The magnitude trends do not change (the calibration fits zero point and
colour term only).

### `calibration_strategy` and `calibration_grouping`

**Strategy** — what is fitted:


| `calibration_strategy` | Fits                           | Typical science case                                              |
| ---------------------- | ------------------------------ | ----------------------------------------------------------------- |
| `median_zp`            | Zero point per epoch (T = 0)   | Single epoch or stacked images; cluster colour–magnitude diagrams |
| `linear_fit`           | Color term T and zero point ZP | Multi-epoch light curves; passband mismatch matters               |


**Grouping** — how epochs share coefficients (applies to both strategies):


| `calibration_grouping` | Behaviour                                      | When to use                                                             |
| ---------------------- | ---------------------------------------------- | ----------------------------------------------------------------------- |
| `per_image`            | One coefficient set per exposure epoch         | Each image calibrated independently (e.g. one stacked frame per filter) |
| `per_night`            | Per-epoch fits combined (generalised least squares with the 2×2 covariances; the calibrators' catalog part does not average down; epoch scatter beyond the errors is kept as `zero_point_sys`) | Multi-epoch variable stars on the same night |
| `ensemble`             | One fit to the per-star means of all (extinction-corrected) epochs: each star counts once | Stable transform from many nights; assumes constant instrument response |
| `fixed`                | Colour term from `transformation_coefficients_dict` (`{"V": {"color_term": T, "color_term_err": σ}}` or the OST `Tcs` format), zero point fitted per epoch; σ_T stays in `err_cal_sys` | Known colour terms from a calibration campaign |

**Fit statistics** (both strategies, `analyze.calibration.statistics`):
- calibrators are weighted by `1/(σ_inst² + σ_cat² + T²σ_C² + σ_int²)`;
- `σ_cat` comes from `err_std_*` (0.02 mag where missing or zero);
- the intrinsic scatter σ_int is solved so that χ²_ν = 1; when χ²_ν < 1
  with at least 10 calibrators, the catalog errors are scaled down
  instead (`catalog_error_scale`; APASS B errors are often too large);
  with clipping the target χ²_ν is that of a truncated normal (0.91 at
  2.5σ);
- `T` is fitted around the mean colour;
- clipping uses residuals normalised by their own error at `fit_sigma_clip`;
- when σ_int had to be estimated, the errors carry the Student-t factor
  (matters for few calibrators; n < 5 is flagged `few_calibrators`).

Per epoch and filter, zero point, colour term, their errors split into
photometric and catalog parts, σ_int, χ²_ν, `catalog_error_scale`, the number of calibrators and
the flags are written to `tables/calibration_epochs.ecsv`. See
[UNCERTAINTIES.md](UNCERTAINTIES.md).


`median_zp` ignores `color_term_fit`. `linear_fit` with `per_image` can smooth night-to-night drift via `per_image_rolling_*` options.

**Related (not in the Literal list but coupled):**

- `derive_transform_from_data` — only with `linear_fit`, `calibration_grouping="per_image"` and exactly **two** filters. Calibrators are selected jointly in both filters (clip on the summed zero points and on the residuals). The weighted colour-term / zero-point fits are then applied like `linear_fit`, with the two filters solved jointly. Incompatible with using `color_term_fit` on the standard calibrator path (derive path bypasses it). No preset enables it any more. Writes QC under `<output>/diagnostics/calibration/`: `derive_transform_<epoch>_<filter>.*` (catalog-color slope fits), `derive_transform_fit_overview_*.*` (T/ZP/RMS/n vs epoch), and `derive_transform_summary_*.*` (applied `c`/ZP vs epoch). Outlier rejection uses `fit_sigma_clip` (default `2.5`; lower = stricter) on both `zp_sum` and fit residuals — gray points on the QC plots are excluded stars.
- `exposure_pairing` (`jd_nearest` / `index`) and `reference_filter` — build multi-band epochs before calibration. `jd_nearest` is for variable-star series (C7) when B and V of a visit should be close in time. Stacked cluster fields (N2, one image per filter) are paired by file order; the ΔJD window is not applied. Preset `median_zp_per_image` sets `exposure_pairing="index"`. `linear_fit_per_image` does not: N2 stacks pass `index` in the script, C7 keeps `jd_nearest`.
- `zp_subsample_statistic` — extra ZP stability reporting for `median_zp` only.
- `calibration_match_radius` — on-sky radius for matching detections to the calibration catalog (default `2 arcsec`). Independent of `separation_limit`. Tightening this cuts the tail on `differential_catalog_crossmatch_separations` in crowded fields.
- **Known variables** — before the fit, catalog stars that coincide with [VSX](https://cdsarc.cds.unistra.fr/viz-bin/cat/B/vsx) (`exclude_known_variables_radius`, default `3 arcsec`) are dropped so they never get `mag_std_*`. Matching uses CDS **xMatch** of the catalog positions (not a Vizier cone of the whole field). Disable with `exclude_known_variables=False`. A failed query leaves the catalog unchanged and does not abort calibration.
- **Objects of interest** — after catalog cross-match, pipeline OOI photometry `id`s have their `mag_std_*` / match columns cleared so the target (C7 variable) cannot enter the T/ZP fit. The star is still calibrated. This is independent of VSX exclusion.
- **Calibrator quality (before the fit)** — catalog matches are further filtered so junk does not enter the ZP / T+ZP / derive-transform fit. Rejected stars stay `is_comparison` (grey on QC) and are not `is_calibrator_<filter>`. Each cut is skipped if it would leave fewer than `calibrator_min_keep` (default 3) candidates, rather than failing the epoch.
  - `calibrator_error_p84_clip` (default `True`) — drop stars whose `err_<filter>` sits above the binned **p84** ridge of **all** detections at that magnitude (faint stars are allowed larger σ).
  - `calibrator_photon_factor` (default `2.0`; `None` disables) — also drop if σ exceeds this factor times the photon+sky envelope fitted to the same ridge.
  - `calibrator_qfit_max` / `calibrator_cfit_max` (default `0.2`) and `calibrator_qfit_bright_percentile` / `calibrator_cfit_bright_percentile` (default 90th percentile among the brightest `calibrator_bright_frac`, default 40%). The applied cap is `min(fixed, percentile)` when both exist. Missing/NaN `qfit`/`cfit` (typical for `APER`) skips that cut.
  - `calibrator_apply_finder_shape_cuts` (default `True`) — re-apply `finder_sharpness_range` / `finder_roundness_range` to catalog stars. NaN shape columns are kept.
  - Residual clip for `median_zp` uses `fit_sigma_clip` (default `2.5`) on residuals normalised by their error, like `linear_fit`.
  - Saturated, non-positive or more than `calibrator_max_masked_fraction` masked measurements are always excluded.



### `pier_flip_flat_correction`

Off by default. After a meridian flip the field lies rotated by 180° on the
sensor, so every star sits on another spot and an error of the flat field
becomes a step in its light curve. Only the part of the flat error that is
odd under the rotation causes steps, and only that part is measured: per
night and filter with frames on both sides of the pier, the step
(`PierFlipFlatStep`, after correlation, before calibration) fits
`m = a_star + c_frame + ε(x, y)` to the instrumental magnitudes of all
stars with sensor positions (alignment mapping in the header) on both
sides: a constant per star, a common offset per frame (transparency and the
common part of the flip) and ε an odd polynomial about the rotation centre
(`pier_flip_flat_order`: 1 linear, 3 up to cubic; linear below 25 stars).
Objects of interest stay out of the fit, variable stars and outliers are
clipped. `mags_fit` / `flux_fit` / `flux_err` of every frame of the night
are then corrected (column `flat_flip_correction`, mag subtracted), so the
catalog zero point, the differential product and the check stars all use
the corrected photometry. Output: `tables/pier_flip_flat.ecsv`,
`diagnostics/calibration/pier_flip_flat_<filter>_<night>`. Nights without
a flip or with fewer than 8 suitable stars stay unchanged.

| Option | Default | Role |
|--------|---------|------|
| `pier_flip_flat_correction` | False | Enable the correction |
| `pier_flip_flat_order` | 3 | 1: linear (a gradient), 3: up to cubic odd terms |

### `diagnostic_plots`


Most QC figures under `<output>/diagnostics/<step>/` are **on by default** (growth curves stay off). Toggle via nested overrides, e.g. `diagnostic_plots__photometry_mag_vs_error_scatter=False`. How to read the mag–error figures and the inter-filter geometry plots: [DIAGNOSTICS.md](DIAGNOSTICS.md). Folder layout is in that page (`extraction`, `correlation`, `calibration`, `extinction`, `cluster`).

| Flag / option | What it checks |
|---------------|----------------|
| `calibration_crossmatch_separation_histogram` | Catalog match separations, plus **diagnostics** (mag/radius/ambiguity) and **geometry** (quiver on the image). See [DIAGNOSTICS.md](DIAGNOSTICS.md). |
| `combined_separation_histograms` | Combined separation panels |
| `photometry_mag_vs_error_scatter` | Mag vs photometric error. After extraction: all detections + one panel per quality column. After calibration: same density with stars **used in the fit** (and unused catalog matches). See [DIAGNOSTICS.md](DIAGNOSTICS.md). |
| `photometry_mag_vs_error_overview` | Same density over **all** images + median err vs JD and/or airmass (image index as fallback) |
| `photometry_radial_growth_curve` | Aperture growth for brightest star (off by default) |
| `correlation_track_qc` | Per-filter track QC after intra-filter correlation: matched tracks and pixel shift per frame, completeness, position and magnitude scatter per track, field map with residual vectors (`track_qc_<filter>` + `.ecsv`). See **Track QC** above. |
| `correlation_inter_filter_separation_plot` | Inter-filter match separations **and** residual geometry (quiver on the reference image, radial vs tangential vs radius, plus overview). See [DIAGNOSTICS.md](DIAGNOSTICS.md). |
| `correlation_inter_filter_max_pair_plots` | Cap on individual pair PDFs **and** geometry figures (default `25`; `None` = all; `0` = overview only) |
| `calibration_max_epoch_plots` | Cap on **per-epoch** calibration QC PDFs (cross-match, mag–error, catalog checks). Default `25`; `None` = all epochs; `0` = skip (combined histogram still uses the first epoch). C7 nights with many exposures otherwise write ~10 PDFs per epoch with no terminal progress after `Magnitude output`. |
| `exposure_pairing_overview` | Pairing table `diagnostics/correlation/exposure_pairing_pairs.ecsv` + ΔJD plot (same groups as `exposure_pairing`) |
| `calibration_instrumental_vs_catalog` | Instrumental vs catalog magnitudes (fit residual vs mag; used vs excluded) |
| `calibration_zeropoint_residual_histogram` | Fit-residual histogram (same \(r\) as the calibration model) |
| `calibration_zeropoint_residual_vs_color` | Fit residuals vs catalog color |
| `calibration_color_check_cal_stars` | Color–color check of comparison stars (calibrated observed color) |

Catalog QC plots use the **same residual as the calibration fit** (median ZP or \(T\cdot c+\mathrm{ZP}\)). How to read a slope vs color: [DIAGNOSTICS.md](DIAGNOSTICS.md).

**Exposure pairing:** after calibration, `context.calibration_epoch_meta[epoch_id]` also lists `image_id_by_filter` and `jd_by_filter`. Set `debug_exposure_pairing=True` for a terminal dump of each epoch’s pairing. The diagnostics ECSV/plot make the same pairing inspectable without re-running.

Standard `linear_fit` (non-derive) also writes transformation panels under `<output>/diagnostics/calibration/` (`calibration_<epoch>_<filter>.*`, night/per-image summaries).


### `extinction_mode`


| Value                   | `ExtinctionFitStep` | Coefficients in calibration                                                                                  | When to use                                                                              |
| ----------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `none`                  | skipped             | no correction                                                                                                | Short runs, low airmass range, or extinction absorbed in ZP drift                        |
| `tabulated`             | skipped             | bundled site JSON (`path_extinction_coefficients` or package default) + builtin fallback for missing filters | Routine science with maintained OST k′ table                                             |
| `from_comparison_stars` | skipped             | fit from catalog stars across epochs                                                                         | Multi-epoch data with airmass span and enough comparison stars (≥ 3 epochs, spread in X) |
| `from_value_airmass`    | **runs**            | fit from mag/flux vs airmass, then passed to calibration                                                     | Dedicated extinction fields (same stars over several hours)                              |


Requires `observatory_location` (or per-epoch airmass columns) for any mode except `none`. `from_comparison_stars` needs `linear_fit` and catalog cross-match (`mag_std_*`). `from_value_airmass` runs before `CalibrationStep` and writes `extinction_coefficients.json`.

**Related config:**

| Field | Role |
|-------|------|
| `path_extinction_coefficients` | Custom site JSON for `tabulated` (default: bundled `ost_potsdam_extinction.json`) |
| `extinction_order` | `first` (default) or `second` — whether to apply k″ as well as k′ when extinction is enabled |
| `k_second` | Optional `{filter: k''}` overrides (mag/airmass/mag_color); applied on top of tabulated / fitted coefficients |

With `extinction_order="second"`, k″ comes from the site table (or builtin defaults) when the night fit only determined k′; user `k_second` always wins. Color indices for the k″ term use `color_indices` when set, otherwise the tabulated / default color pair. See [EXTINCTION_COEFFICIENTS.md](EXTINCTION_COEFFICIENTS.md).

### `extinction_order`


| Value | Behaviour |
|-------|-----------|
| `first` | Correct `m_0 = m − k'·X` only (default) |
| `second` | Also apply `k''·X·(color)` using tabulated and/or `k_second` overrides |

Ignored when `extinction_mode="none"`. Example:

```python
PipelineConfig(
    extinction_mode="tabulated",
    extinction_order="second",
    k_second={"B": 0.03, "V": 0.01},  # optional override
)
```

### `color_term_fit` (`linear_fit` only)


| Value    | Behaviour                                                  |
| -------- | ---------------------------------------------------------- |
| `never`  | Median ZP, T = 0; no extinction correction before ZP       |
| `always` | Always fit T and ZP when color columns exist               |
| `auto`   | Linear fit if catalog color spread > 0.1 mag, else ZP-only |


Use `never` for single-filter data or when colors are unreliable. Use `auto` as the general default for multi-filter work. Use `always` when you need a color term even with narrow color range (may be poorly constrained).

### `uncertainty_mode`

Calibrated magnitudes carry three error columns:
- `err_cal_rand_*`: instrumental errors (photon, sky, scintillation). With a
  catalog colour it also includes T²σ_C². This part is independent from star
  to star.
- `err_cal_sys_*`: zero point, T·colour, their covariance, `zero_point_sys`
  and, for shared zero points, σ_k·(X − X_ref) of the extinction. This part
  is common to all stars of the epoch. It is split into `err_cal_epoch_*`
  (changes from epoch to epoch) and `err_cal_common_*` (one offset for all
  epochs sharing the calibrators).
- `err_cal_*`: all in quadrature.
- Colour indices of the joint solution get the same columns
  (`err_cal_rand_B-V`, …).

Light curves use `mag_err` = `err_cal_rand` ⊕ `err_cal_epoch` and
`mag_err_sys` = `err_cal_common` (see [UNCERTAINTIES.md](UNCERTAINTIES.md)).

The colour filters are solved jointly, so the (1 + T) factors and the
correlation of a colour with its own magnitude are included.

| Value         | Behaviour |
| ------------- | --------- |
| `fit_errors`  | Default. Analytic propagation as above. |
| `monte_carlo` | Cross-check. `err_cal_*` is replaced by half the 16–84 % range of a Monte Carlo: ZP/T drawn once per epoch (shared by all stars), flux and catalog colour per star, joint solution per draw. Stars with S/N < 3 get `cal_low_snr_<f>`; NaN where > 16 % of draws have non-positive flux. `err_cal_rand/sys` stay analytic. |

Uses `distribution_samples` (default 1000). The former `both` (counted the
instrumental error twice) and `flux_monte_carlo` (dropped ZP/T errors)
raise an error.

### Magnitude output (`output_filter_set` / `output_magnitude_system`)

Calibrated `mag_cal_*` inherit the **calibration catalog** zero-point system and the observation **filter set**. After calibration you may convert:

| Config | Values | Default |
|--------|--------|---------|
| `output_filter_set` | `auto`, `bessell`, `sdss` | `auto` (keep calibrated set) |
| `output_magnitude_system` | `auto`, `vega`, `ab` | `auto` (catalog system; SDSS forces AB) |
| `convert_magnitudes` | `bool` | `False` (annotate/label only unless True) |

**Consistency:** `output_filter_set="sdss"` with `output_magnitude_system="vega"` aborts at pipeline start. Missing catalog `mag_std_<filter>` for an instrumental filter aborts at calibration crossmatch.

**Conversions when `convert_magnitudes=True`:** same-set Vega↔AB (literature Δ); Bessell→SDSS (Jordi); SDSS→Bessell (Lupton). Deprecated alias: `target_filter_system` in `{SDSS, AB, BESSELL}`.

Catalog systems (examples): APASS/Stetson → Vega; SDSS DR → AB (with `auto`: the catalog it chose). See `CATALOG_MAGNITUDE_SYSTEMS` in `post_processing.magnitude_systems`.

## Decision tables



### 1. What kind of observation do you have?


| Your situation                                        | Suggested starting point                                                                          |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| One or few images per filter, stacked or single epoch | `median_zp` + `per_image` + `extinction_mode="none"`                                              |
| Multi-epoch light curve, same filters each night      | `linear_fit` + `per_night` + `color_term_fit="auto"`                                              |
| Multi-epoch, large airmass range, many cal stars      | add `extinction_mode="from_comparison_stars"`                                                     |
| Dedicated extinction field (hours-long star trail)    | `extinction_mode="from_value_airmass"`                                                            |
| Two filters, legacy C7-style derive transform         | `linear_fit` + `derive_transform_from_data=True` (2 filters only)                                 |
| Known T/ZP from elsewhere                             | `linear_fit` or `median_zp` + `calibration_grouping="fixed"` + `transformation_coefficients_dict` |




### 2. Calibration strategy × grouping


|              | `per_image`                                | `per_night`                     | `ensemble`              | `fixed`           |
| ------------ | ------------------------------------------ | ------------------------------- | ----------------------- | ----------------- |
| `median_zp`  | One ZP per exposure (e.g. stacked fields)  | One ZP per night                | One ZP for all data     | Apply preset ZP   |
| `linear_fit` | T/ZP per exposure; rolling smooth optional | One T/ZP per night (default for time series) | One T/ZP for all nights | Apply preset T/ZP |

Filters without catalog standards (Clear, luminance, white, …) skip the catalog
download and ZP fit. Mixed campaigns (e.g. V + Clear) still calibrate V; Clear
keeps instrumental flux and gets a relative light curve (continuum ≈ 1).




### 3. Extinction choice


| Airmass span | Comparison stars in field? | Dedicated extinction observations? | Choose                    |
| ------------ | -------------------------- | ---------------------------------- | ------------------------- |
| small        | —                          | —                                  | `none`                    |
| any          | no                         | no                                 | `tabulated` (approximate) |
| large        | yes, multi-epoch           | no                                 | `from_comparison_stars`   |
| large        | —                          | yes (same stars, many X)           | `from_value_airmass`      |




### 4. Extraction and correlation (upstream of calibration)


| Condition                           | `photometry_extraction_method` | `correlation_method` | Other                                                   |
| ----------------------------------- | ------------------------------ | -------------------- | ------------------------------------------------------- |
| Stellar PSF, course / OST default   | `PSF`                          | `astropy`            | Ensure `minimum_n_eps_stars` met; dense fields capped by `maximum_n_eps_stars` (default 50; `None` = no cap). Auto-FWHM uses `fwhm_estimate_min`/`fwhm_estimate_max` (default 2–15 px). Finder roundness is method-aware (IRAF ellipticity vs DAO signed); `finder_fwhm_scale_range=(0.5, 2.0)` drops noise peaks without raising the detection threshold. Set `psf_find_in_residuals=False` (default) unless you need residual re-find. |
| Quick test, very sparse field       | `APER`                         | `astropy`            | Widen aperture (`radius_aperture` in FWHM) if SNR low |
| Reproduce pre-2024 script behaviour | `PSF`                          | `own`                | Check `duplicate_handling_object_identification`        |
| B/V not aligned by index            | either                         | `astropy`            | `exposure_pairing="jd_nearest"`, set `reference_filter` |
| Long C7 visits, some missed frames  | either                         | `astropy`            | `require_complete_intersection=False`, `min_detection_fraction=0.3`, `wcs_solve_all_images=True`, `reference_image_index="auto"` |




## Valid combinations and constraints


| Constraint                                | Details                                                                                                      |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `derive_transform_from_data=True`         | Only with `calibration_strategy="linear_fit"` and exactly 2 filters; bypasses standard `color_term_fit` path |
| `color_term_fit`                          | Only affects `linear_fit`; ignored by `median_zp`                                                            |
| `extinction_mode="from_comparison_stars"` | Meaningful with `linear_fit`, multi-epoch data, and catalog matches                                          |
| `extinction_mode="from_value_airmass"`    | Runs `ExtinctionFitStep`; calibration should use `linear_fit` to consume coefficients                        |
| `calibration_grouping="fixed"`            | Requires `transformation_coefficients_dict` (set on calibrator via advanced API; pipeline field exists)      |
| `calibration_grouping="ensemble"`         | All epochs must be combinable; poor if instrument response drifts between nights                             |
| WCS failure                               | Extraction and correlation cannot proceed; try `astrometry` or `twirl`, or `force_wcs_determination`         |




## Named presets (shortcuts)


| Preset                   | Key settings                                                                                                 | Typical use                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------- |
| `linear_fit_per_image`              | `linear_fit`, `per_image`, `color_term_fit="auto"`, no derive-transform | T+ZP each epoch (N2 stacks / C7 visits; pairing is not in the preset) |
| `linear_fit_per_image_extinction`   | same + `from_comparison_stars` | Light curves with airmass range, still per visit |
| `median_zp_per_image`               | `median_zp`, `per_image`, `extinction_mode="none"`, `exposure_pairing="index"` | Same geometry, median ZP only (no color term) |
| `linear_fit_per_night`            | `linear_fit`, `per_night`, `derive_transform_from_data=True` | Combine visits; derive-transform |
| `linear_fit_per_night_extinction` | same + `from_comparison_stars` | Combine visits, plus extinction from comparison stars |
| `extract_protect_calibrators` | `protect_calibration_objects=True`, `skip_calibration`, `skip_correlation_inter` | Extract + intra-correlate while protecting catalog calibrators (no apply) |
| `linear_fit_ensemble` | `linear_fit`, `derive_transform_from_data=True`, `calibration_grouping="ensemble"` | Single ensemble transform / derive-transform over all epochs |
| `tabulated_extinction` | `extinction_mode="tabulated"`, bundled site JSON when path is `None` | Apply a site extinction table |


Field transformation output: legacy ASCII `trans_para_<field>.dat` (unchanged column names) plus JSON sidecar `trans_para_<field>.json` with structured coefficients. Second-order scripts accept either format.

```python
config = PipelineConfig.from_preset("linear_fit_per_night", overrides={"fit_sigma_clip": 3.0})
config_mk = PipelineConfig.from_preset("extract_protect_calibrators", overrides={"calibration_source": "APASS"})
```

## Light curves

`LightCurveStep` is off by default (`skip_light_curve=True`). C7 sets it False.
The step writes `tables/light_curves.ecsv` and plots views of that table.
Replot one night with `3_plot_lightcurve.py`; overlay nights with
`4_compare_nights.py`.

| Flag | Default | Role |
|------|---------|------|
| `plot_light_curve_objects_of_interest` | True | JD (and folded) plots for OOI under `results/lightcurves/` |
| `plot_light_curve_calibration_objects` | False | Check-star QC (OOI vs K most variable **catalog** calibrators; OOI ids are dropped from that pool) and ensemble variability under `diagnostics/lightcurves/` |
| `plot_light_curve_all_objects` | False | Overview raster (OOI + `light_curve_overview_n` random stars), not one PDF per star |
| `plot_light_curve_residuals` | True | Residual sheet per OOI: differential residual vs airmass, FWHM, sky and pixel position on the sensor, plus a joint fit over all of them and the time in the night (`diagnostics/lightcurves/residuals_vs_observables_*`, `residuals_joint_fit_*.ecsv`) |
| `plot_light_curve_color_phase` | True | With `light_curve_color` and a period (given or measured): colour sheet per OOI, both bands and the colour vs phase, colour vs brightness with slope (`results/lightcurves/lightcurve_color_phase_*`); the slope line is printed also without a period |
| `plot_light_curve_shape_models` | True | Shape benchmark per OOI and filter: constant, with a period also sinusoid and trapezoid minimum; χ²/ν, BIC (`diagnostics/lightcurves/shape_models_*`, `tables/shape_fits.ecsv`, one terminal line) |
| `light_curve_period_search` | `none` | Period search on the differential curve of each OOI: `lombscargle` (pulsating / rotating stars), `bls` (transits, eclipses), `both`. Writes `tables/period_search.ecsv` and `diagnostics/lightcurves/periodogram_*`; one terminal line per object, filter and method |
| `light_curve_period_min` / `light_curve_period_max` | None | Trial period range (d). Default 0.05 d (Lomb–Scargle) / 0.3 d (BLS) up to the baseline / half of it. Narrow it for long baselines (> ~95 d) |
| `light_curve_period_fold` | True | OOI without `period` / `transit_time` are folded on the significant measured period with at least two cycles in the baseline, no phase gap over half the cycle and no alias that fits as well (BLS first, else smallest FAP; see `ambiguous` in [DIAGNOSTICS.md](DIAGNOSTICS.md)), title "measured" |
| `light_curve_calibrator_qc_n` | 3 | How many calibrators (largest excess RMS, excluding OOI) appear on the QC panel |
| `light_curve_quantity` | `magnitude` | Use `mag_cal_*` when present; otherwise the normalized-flux fallback (Clear / no catalog ZP). `flux` forces that fallback even when `mag_cal_*` exist. |
| `light_curve_color` | None | e.g. `B-V` colour rows and colour light curve |
| `light_curve_time_scale` | `bjd_tdb` | Barycentric JD when RA/Dec + site exist; else `jd`. All times are mid-exposure (stacks: `MJD_MID` / `DATE-MID`), per filter (`observation_jd_<f>`). Folding uses `bjd_tdb` only (rows without it are left out) and reads `transit_time` as BJD_TDB: a full JD (`2459110.54167`) or an ISO date in TDB |
| `light_curve_outlier_sigma` | 5 | Per-source MAD clip. Flags **short** faint runs (up to 15 min within a night, at least 2 epochs, measured with their faint flanks) and any bright-side spike; a coherent longer dip (eclipse) is kept. `None` disables. Flags stay in the table |
| `light_curve_binning_factor` | None | Folded-curve phase bin width (0–1) or number of bins (≥ 1) |
| `light_curve_differential` | True | Differential product (`dflux` / `dmag`: OOI / quiet comparison ensemble, instrumental magnitudes only) and `flag_epoch` |
| `light_curve_ensemble_size` | 10 | Quiet comparison stars per filter |
| `light_curve_ensemble_mag_window` | 1.0 | Half width (mag) of the brightness window around the OOI; doubled (up to three times) when too few candidates |
| `light_curve_ensemble_min_coverage` | 0.8 | Fraction of epochs a candidate must be measured in |
| `light_curve_epoch_flag_sigma` | 5 | Robust sigma for the transparency and ensemble-scatter epoch tests; `None` keeps only the completeness test |
| `light_curve_epoch_flag_min_mag` | 0.05 | Smallest deviation (mag) that flags an epoch |
| `light_curve_epoch_min_ensemble_fraction` | 0.5 | Fraction of ensemble stars an epoch needs |

See [DIAGNOSTICS.md](DIAGNOSTICS.md#light-curves).

## HiPS reference subtraction

`HipsReferenceSubtractStep` is off by default (`skip_hips_reference_subtraction=True`).
It subtracts one archival HiPS cutout from one science image. The default
template is PanSTARRS DR1 (linear CCD). `backend="auto"`
uses HOTPANTS when the binary is on `PATH`, otherwise a Python Alard–Lupton
kernel (numpy/scipy/photutils). With enough stamps the Python kernel is
quadratic in \(x,y\) (HOTPANTS-like); 8–15 stamps stay linear, fewer stay
spatially constant. The HiPS cutout is requested with SIP (not TAN-only) and
the template is affinely aligned to science stars before the kernel fit, so
a field-dependent WCS residual is not mistaken for PSF variation. A failed
HiPS download or subtraction **does not
abort** the rest of the analysis.

| Flag | Default | Role |
|------|---------|------|
| `hips_reference_subtraction_backend` | `auto` | `auto` / `hotpants` / `alard_lupton`. `auto` falls back to Alard–Lupton if HOTPANTS is missing; `hotpants` skips the step if the binary is absent |
| `hips_reference_subtraction_hips_source` | `None` (auto) | Explicit HiPS id, or bandpass-matched PanSTARRS DR1 (`U`/`B`/`u`/`g` → `g`, `V`/`r` → `r`, `R`/`i` → `i`, `I`/`z` → `z`, `y` → `y`). PanSTARRS is a linear CCD survey (Dec ≳ −30°). DSS2 remains available as an explicit id (`CDS/P/DSS2/blue` / `red`) |
| `hips_reference_subtraction_use_cache` | `True` | Reuse cutouts under `work/subtract/` keyed by survey + WCS fingerprint |
| `hips_reference_subtraction_retries` | `3` | Attempts per hips2fits server |
| `hips_reference_subtraction_retry_backoff_s` | `1.5` | Exponential backoff between attempts |
| `hips_reference_subtraction_fallback_servers` | CDS `alasky` mirror | Tried after the primary `hips_reference_subtraction_server` |
| `hips_reference_subtraction_timeout_ms` | `120000` | Converted to seconds for astroquery (`hips2fitsClass.timeout`) |
| `hips_reference_subtraction_reuse_pipeline_wcs` | `True` | Same WCS on the science `CCDData` and the HiPS query |
| `hips_reference_subtraction_output_filename` | `diff.fits` | Difference image under `work/subtract/` (legacy `hotpants_diff.fits` is no longer the default) |

Cutouts are cached; `diff.fits` is a single output name (one image per run).
Night templates, detection, and candidate tables are not in
this step — see [TODO.md](TODO.md#difference-images).

## Reduction (`reduce_main`)

CCD reduction is **not** a `PipelineConfig` step. Course scripts call
`ost_photometry.reduce.redu.reduce_main(...)`. Keywords live on
[`workflow/main.py`](../src/ost_photometry/reduce/workflow/main.py).

| Keyword | Default | Role |
|---------|---------|------|
| `shift_method` | `aa_true` | Alignment backend. Canonical names: `ost_photometry.reduce.registration.SHIFT_METHODS`. |
| `wcs_method` | `astap` | Solver after stacking, and during align when `shift_method="wcs"`. |
| `crop_to_common_coverage` | `False` | Every method puts the frames on the reference pixel grid (reference shape and WCS; pixels a frame does not cover are NaN and masked). `True` crops the aligned frames of each alignment group (per filter, the stacks across filters, or all with `shift_all`) to the largest box every frame covers, shifts the WCS and records the box in `CROPCOV`. Frames of different shapes are left uncropped with a warning. |
| `n_cores_multiprocessing` | `None` | Worker processes for calibration frames, alignment, and stacking. `None` or `<= 0` → half the logical CPUs. |
| `find_wcs` | `True` | Solve WCS on reduced / stacked frames. Skipped after `shift_method="wcs"` unless `force_wcs_determination`. |
| `gain` / `read_noise` / `dark_rate` | `None` | Electronics overrides; `read_noise` is per pixel of the images (per binned pixel). If unset, see `camera_noise_source`; the dark current comes from `data/cameras.json`. |
| `camera_noise_source` | `auto` | `auto`: `measured` when the header does not name the readout mode (missing keyword, or MaxIm DL's exposure-tab setting `Fast` / `Normal` / `Slow`, which is not the QHY driver mode), else `catalog`. `catalog`: gain from header / `data/cameras.json`, catalog read noise (per native pixel) scaled to the binned pixel. `measured`: read noise from bias pairs (dark pairs without bias), gain from flat pairs of equal filter and exposure time (`reduce.detector_noise`); falls back to the OST measurements (`data/camera_measurements.json`, per gain setting, offset and binning) or the catalog when no pairs exist. With an unknown mode no catalog mode is assumed; the saturation level is the smallest full well of the catalog modes that agree with the gain and read noise (at most the ADC limit). |
| `binning_mode` | `auto` | Read noise per binned pixel: `digital` (CMOS, summed after readout, × √(xbin·ybin)), `charge` (CCD on-chip binning, unchanged), `auto` (catalog field `binning_mode`, else QHY/ZWO → digital, SBIG/CCD → charge). |
| `storage_dtype` | `float32` | Floating type of written masters, reduced / aligned frames and stacks (`float32` or `float64`). Calculations run in float64; alignment and stacking keep their input's type. The existing `dtype` keyword stays the calculation type of the combine steps. |
| `rm_cosmic_rays` | `auto` | L.A.Cosmic: `True`, `False` or `auto` (only when not stacking or for filters with fewer than `cosmic_ray_auto_min_frames`, default 7, frames; larger stacks reject cosmics by sigma clipping). |
| `measure_frame_quality` | `True` | Per-frame FWHM (Gaussian fits), roundness, star count, sky background and masked fraction, measured on the reduced lights **before** alignment. Written to `<output>/frame_quality.ecsv` and the frame headers (`FWHM`, `FWHMAS`, `ROUNDNES`, `NSTARS`, `BACKGRND`, `BKGRMS`, `MASKFRAC`, `QCSTAT`). Required by the three options below. |
| `frame_selection` | `None` | Rejection criteria (mapping or `reduce.frame_selection.FrameSelection`), AND-combined and evaluated per filter: `fwhm_max` (+ `fwhm_unit` `px`/`arcsec`), `best_fraction`, `fwhm_sigma_clip`, `rank_by`, `roundness_max`, `n_stars_min`, `background_max`, `masked_fraction_max`, `min_frames`, `reject_no_stars`. Rejected frames move to `<output>/rejected_lights/` (`QCREJ` / `QCREASON` in the header). `None` measures only. |
| `reference_image_selection` | `best_fwhm` | Alignment reference when `reference_image_index` is `None`: sharpest kept frame per filter (one global frame with `shift_all`), or `first`. |
| `reference_image_index` | `None` | Explicit reference index (time-sorted); always wins over `reference_image_selection`. |
| `stack_weighting` | `none` | Per-frame weights for `stack_method="average"` (see below). Stored as `FRMWGHT` in each frame; the stack records `WEIGHTNG`, `NFRAMES0`, `NREJECT`, `NALIGNFL`, `FWHMMED`, `FWHMMAX`. `median` ignores weights (ccdproc). |
| `stack_background` | `gradient` | Sky matching of the frames before stacking (`match_background` of `reduce.weighted_combine.combine_images`). `gradient`: level and large-scale shape. Moon, light pollution, twilight and thin clouds change the gradient from frame to frame; every frame minus the weighted mean frame (both binned to about 512 px, stars and objects of the mean masked) is fitted with a 2-D polynomial whose degree 0–4 is chosen by cross-validation, and subtracted. Stars and objects are the same in all frames and drop out; the gradient all frames share stays. `level`: a constant per frame (the behaviour before). `none`. Header: `BGMATCH`, `BGGRADN` (frames with a gradient), `BGGRADMX` (largest model range, data units). Also in `StackSettings` of the archive pipeline. |
| `keep_aligned_lights` | `False` | Keep `<output>/aligned_lights/` after stacking (re-stack with another selection, export registered frames). |
| `estimate_fwhm` | `False` | **Deprecated** alias for `measure_frame_quality=True`. |

| `shift_method` | When to use |
|----------------|-------------|
| `aa_true` | Default. Astroalign similarity; dense fields and sub-pixel stacks. |
| `wcs` | Reproject onto the reference celestial WCS. Large dithers, sparse fields, filter-to-filter stacks, or when astroalign fails. |
| `aa` / `skimage` | Translation only. `skimage` moves by whole pixels (no resampling); `aa` keeps sub-pixel shifts (bilinear). The masked phase correlation of `skimage` needs about 0.5 kB per pixel and worker (7.6 GB for a full QHY600 frame); its workers are capped to 60 % of the available memory. |
| `own` / `flow` | Not recommended (`own`: FFT phase correlation, whole pixels; `flow` is a poor stacking warp). |

| `stack_weighting` | Formula (per filter, kept frames, mean 1, clipped to 0.1–10) |
|-------------------|----------------------------------------------------------------|
| `none` | equal weights |
| `fwhm` | `(median FWHM / FWHM)²` — sharp frames dominate |
| `n_stars` | `N_stars / median(N_stars)` — transparency proxy |
| `noise` | `(median sky RMS / sky RMS)²` — inverse-variance-like |

Siril equivalents: *stack frames below FWHM X* → `frame_selection={"fwhm_max": X}`;
*best 80 %* → `{"best_fraction": 0.8}` (`rank_by="fwhm_weighted"` for Siril's
wFWHM); *roundness* → `{"roundness_max": 0.3}`; *k-sigma* →
`{"fwhm_sigma_clip": 3.0}`; *weighted by FWHM / number of stars / noise* →
`stack_weighting="fwhm" | "n_stars" | "noise"`; *reference = best frame* is the
default. Per-filter QC plots: `<output>/diagnostics/frame_quality/`
([DIAGNOSTICS.md](DIAGNOSTICS.md#frame-quality-reduction)). The
astro-imaging reference workflow (reduce, select, weighted stack, re-stack,
standalone quality CLI) lives in `auxiliary_scripts/astro_imaging/`.
Data from the archive with changing instruments: group-wise calibration and
per-target stacking in `auxiliary_scripts/archive_pipeline/`, see
[ARCHIVE_PIPELINE.md](ARCHIVE_PIPELINE.md).

Analysis WCS (`PipelineConfig.wcs_method`) is independent and still defaults to ASTAP. A full `reduce_main` option catalogue is a documentation follow-up — see [TODO.md](TODO.md#documentation).

## Further reading

- [EXTINCTION_COEFFICIENTS.md](EXTINCTION_COEFFICIENTS.md) — site extinction table and dedicated-night best practices
- [ARCHITECTURE_AND_MIGRATION.md](ARCHITECTURE_AND_MIGRATION.md) — breaking changes and epoch-native architecture
- [DIAGNOSTICS.md](DIAGNOSTICS.md) — QC plot layout
- Source of truth for analysis defaults: [`pipeline/config.py`](../src/ost_photometry/analyze/pipeline/config.py)

