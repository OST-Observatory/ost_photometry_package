# Diagnostic plots

QC figures live under `<output>/diagnostics/<step>/` when the corresponding
`PipelineConfig.diagnostic_plots` flags are on (most are on by default). Toggles
are listed in [PIPELINE_CONFIG.md](PIPELINE_CONFIG.md).

```
<output>/
  diagnostics/
    frame_quality/   # reduction: FWHM / roundness / stars / sky per frame and filter
    calibration_groups/  # archive pipeline: orientation, sessions, frames per night
    extraction/      # mag–error, growth, starmaps, aperture, ePSF, residual
    correlation/     # track QC per filter, inter-filter separations/geometry, exposure pairing
    calibration/     # catalog match, fit panels, residuals, night summary
    extinction/      # k′ vs airmass
    cluster/         # Gaia μ–π membership (P_mem vs field)
    lightcurves/     # check-star QC, calibrator variability, overview raster
  results/
    lightcurves/     # OOI JD / folded / colour curves
    cmds/
    starmaps/        # Simbad-annotated maps
  tables/
  work/
    wcs_images/
    extraction/      # all-image galleries when plots_for_all_images
    subtract/        # HiPS cache + difference FITS (optional step)
```

Former top-level plot folders (`calibration/`, `lightcurve/`, `extinction_fit/`,
`compare/`, `scatter/`, `wcs_images/`, `subtract/`) are no longer written.

## Frame quality (reduction)

Written by `reduce_main(measure_frame_quality=True)` (default) after the
alignment, one PDF per filter. The numbers behind the plot are in
`<output>/frame_quality.ecsv`.

| File (stem) | When | Content |
|-------------|------|---------|
| `frame_quality_<filter>` | After **alignment** in `reduce_main` | Four panels over the frame index (observation order): FWHM (px, or arcsec when the pixel scale is known), IRAF roundness, stars detected, sky background. Kept frames are filled dots, **rejected** frames red crosses (`reject_reason` in the table), the alignment **reference** a star marker, kept frames that failed alignment hollow dots. The `fwhm_max` threshold is drawn when set. |

## Calibration groups (archive pipeline)

Written by `2_classify_and_group.py` (`reduce.grouping.plots.plot_night_timelines`)
into `<workspace>/diagnostics/calibration_groups/`.

| File (stem) | When | Content |
|-------------|------|---------|
| `timeline_<night>_<telescope>` | After the grouping | Top: camera orientation (mod 180°) of plate-solved lights over the night, mount sessions shaded and labelled. Bottom: lights (coloured by target), flats (labelled with filter and the best session probability), darks, bias, spectroscopy and frames of other cameras over time. |

Check that orientation jumps line up with session boundaries and that flats
sit inside or next to the session they are assigned to; correct with the
`overrides` block of `calibration_plan.yaml`.

Use it to check whether a `frame_selection` cut sits where you expect
(seeing trend, cloud passages as star-count dips, tracking as roundness
spikes) before re-stacking with a tighter or looser selection.

## Starmaps

QC overlays are written to `<output>/diagnostics/<step>/starmaps/` (not
`results/`). Extraction, correlation, and cluster membership each get their
own subdirectory. Simbad-annotated maps stay in `<output>/results/starmaps/`.
The HiPS subtraction pair is `<output>/work/subtract/img_comparison.*`
(titles **Science** / **HiPS**).

Extraction **aperture** maps (`diagnostics/extraction/aperture/`) show only
stars that remain after the edge cut (outer annulus must fit on the chip) and
the positive-flux cut — the same set as the extraction starmap.

**Aperture correction across the field**
(`diagnostics/extraction/aperture/aperture_correction_surface_<filter>_<image>`,
reference image; every image with `plots_for_all_images`; APER and PSF):
how much more or less light than average a star loses outside the aperture,
because the PSF changes across the sensor (see UNCERTAINTIES, "Aperture
correction across the field"). Left: the fitted surface in mmag (red:
more light outside the aperture, the star is brightened; blue: less),
contours, and the bright isolated stars it was fitted to, coloured by their
own measured value on the same scale (grey crosses: clipped). Right:
measured against fitted per star with the 1 : 1 line, star scatter before
and after the surface. A range of a few mmag is harmless; tens of mmag
(HAT-P-20 with a 1-FWHM aperture: ~90 mmag) mean the uncorrected
magnitudes would carry a gradient across the field that changes with the
seeing. The title gives the p-value against a constant; a surface that is
not significant (p ≥ 0.01: few or noisy stars) is shown with "NOT applied"
and leaves the magnitudes unchanged; so is one in a crowded field ("crowded
field (blank-aperture noise N×)": blank r_in apertures scatter more than
2 × the uncertainty map, unresolved stars in the reference flux; the
terminal log gives the factor). Per-source values: `aperture_correction_position` and
`aperture_correction_position_err` in the photometry tables.

In **multi-image** extraction, frames that fail ePSF construction (too few
stars after NaN/border cuts, empty photometry) are skipped rather than aborting
the night. Look for `Skipping image …` / `Skipped N … image(s)` in the
terminal log; those ids are missing from later light-curve epochs.

On a two-table overlay, **purple** markers are the primary catalog (detections,
or all photometry on the cluster map) and **green** markers are the second
table: ePSF stars, objects of interest / calibrators (“Protected objects”
when both are shown), or Gaia cluster members. IDs are labelled on the green
set, and on the purple set only when there are at most 40 sources (unless
`mode='mags'` or `'list'`).

Galaxies, open/globular clusters, and nebulae on the annotated map use SIMBAD
`galdim_*` / `dimensions` as an ellipse (a circle if only a diameter is
given). If that size is larger than about three times the image diagonal, the
ellipse is omitted and only a larger type marker is drawn — typical for nearby
H II regions that would otherwise be an invisible giant ring. The Gaia
membership map adds a 2σ covariance ellipse from member pixels when there are
enough members and the ellipse fits in the same way. Magnitude cuts for Simbad
markers are applied in the query, not a second time when plotting.

This page explains the **magnitude vs. uncertainty** plots
(`photometry_mag_vs_error_*`), the **inter-filter residual geometry**
figures that sit next to the correlation separation histograms, the
**catalog cross-match** geometry/diagnostics next to the calibration
separation histogram, and the **catalog vs. extraction** checks that use
the same residual as the calibration fit.

## Magnitude vs. uncertainty

Two kinds of figure, on purpose:

| File (stem) | When | Content |
|-------------|------|---------|
| `photometry_mag_vs_error_<filter>` | After **extraction** (reference image) | Density of instrumental mag vs \(\sigma_m\) for **all** detections. One extra panel per quality column (`qfit`, `cfit`, `sharpness`, `roundness*`, finder FWHM) when those columns exist. **No** comparison-star overlay — the later fit still rejects stars. |
| `photometry_mag_vs_error_overview_<filter>` | After extraction, if more than one image | Same density for **all** images, plus median \(\sigma\) vs time and/or airmass |
| `photometry_mag_vs_error_<filter>_<epoch>` | After **calibration** | Same density for that epoch, with stars **used in the fit** (open stars) and catalog matches that were clipped or otherwise unused (grey crosses) |

\(\sigma_m\) is the **1σ magnitude uncertainty** (always plotted positive, log
y-axis). After a new extraction it is
\((2.5 / \ln 10)\,\sigma_F / |F|\). Older tables that still stored the signed
derivative are shown with \(|\sigma|\). For **PSF**, \(\sigma_F\) is the
photutils fit error from the per-pixel uncertainty map; for **APER** it is
\(\sqrt{\sigma_\mathrm{sum}^{2}+\sigma_\mathrm{sky}^{2}}\) (photutils aperture-sum
error plus the scaled annulus subtraction). Treating the photutils σ as a
variance and multiplying the sky term by the aperture area used to inflate
APER — and therefore CMD colour — error bars. A PSF ridge at many-tenths of a
magnitude for bright stars is not expected — that used to happen when the
pixel-error map was accidentally flattened to \(\max(\sigma)\) before the fit.

Finder quality (`sharpness`, `roundness*`) and PSF-fit quality (`qfit`, `cfit`,
`flags`) are copied onto the photometry table at extraction so both figures can
use them. Comparison / calibrator flags are written only after the calibration
step (`is_comparison` = catalog match; `is_calibrator_<filter>` = survived the
pre-fit quality cuts and the residual clip for that band). The quality cuts
are: σ above the binned p84 ridge of all detections (and optionally the
photon+sky envelope), `qfit`/`cfit` caps, and the finder sharpness/roundness
windows. See [PIPELINE_CONFIG.md](PIPELINE_CONFIG.md) (`calibrator_*`). APER
tables often have no `qfit`; that cut is then skipped.

### How to read the top panel

- **X:** instrumental magnitude (brighter = smaller / more negative, to the left).
- **Y:** \(\sigma_m\) on a **log** scale, so the useful 0.01-mag locus stays visible
  while faint non-detections at \(\sigma \sim 1\) mag do not squash the plot.
- **Colour:** number of stars per bin (log). The dense ridge is the typical
  photometric error at that magnitude.
- **Cyan line + white band:** binned **median** and 16–84% range (high contrast
  on the viridis density; the legend uses a black-edged patch so the band stays
  visible). Compare nights with this curve, not with individual faint outliers.
- **Dashed orange curve:** two-component noise envelope (see below). The data
  ridge should follow it. A high floor at the bright end often means saturation
  or a poor PSF; a ridge well above the curve at all mags often means extra
  sky/read noise or underestimated flux errors.
- **Navy dash-dot / dark dotted lines:** \(\sigma_m\) for **10σ** (≈ 0.11 mag)
  and **5σ** (≈ 0.22 mag). Stars above the 5σ line are barely detections.

The stats box (N, median \(\sigma\), 90th percentile) summarises the same sample.
After calibration it also counts stars used in the fit and catalog matches that
were not used.

### Extra panels (single-image figure)

One panel per available quality column (`qfit`, `cfit`, `sharpness`,
`roundness` / `roundness1` / `roundness2`, finder `fwhm`). If none of those
exist, the fallback is distance to the image edge or offset from the field
centre. After calibration, stars used in the fit are open stars; catalog
matches rejected by the quality cuts are grey crosses (overplotted on each
quality panel). Each panel has its own instrumental-magnitude x-axis. Used
stars should sit on the \(\sigma\) ridge and inside the
qfit/shape windows. Remaining outliers in the used sample mean a cut was
skipped (`calibrator_min_keep`) or the column was absent.

### Overview extra panels

Median \(\sigma_m\) of the **brightest 40%** of stars, vs **JD** and/or
**airmass** (image index if neither is available). A jump at high airmass or
late in the night is clouds, tracking, or extinction, not a single faint star.

## The dashed “photon + sky/read” curve

The overlay is

\[
\sigma(m) = \sqrt{\sigma_0^2 + \bigl(c \cdot 10^{0.4\,m}\bigr)^2}.
\]

\(\sigma_0\) is a **constant floor** (bright-end systematics). The second term
is **additive noise in flux** (sky in the aperture, read noise, dark) converted
to magnitudes: \(\sigma_m \propto \sigma_F / F\) and \(F \propto 10^{-0.4 m}\),
so a flux-independent \(\sigma_F\) becomes \(\propto 10^{0.4 m}\).

**This is not CCD-specific.** Photon arrival is Poisson for any silicon
detector. CMOS has per-pixel amplifiers instead of a CCD serial register, so the 
**read-noise number** can differ and may have a slightly non-Gaussian tail, but 
the same two-component shape is the right first-order QC model. Use the curve 
as a **guide to the ridge**, not as a fitted camera characterisation.

A source-Poisson term \(\propto 10^{0.2 m}\) is **not** fitted separately; it is
only loosely absorbed into \(\sigma_0\) and \(c\).

## Track QC (intra-filter correlation)

`track_qc_<filter>` (+ `track_qc_<filter>.ecsv`; toggle `correlation_track_qc`)
is written for every filter with more than one exposure, right after the
tracks are built. It answers three questions: *are the frames registered?*,
*are the tracks complete?*, *does each track follow one star?*

| Panel | Content | What to look for |
|-------|---------|------------------|
| (a) | tracks matched per frame | dips = clouds, trailing, bad frames |
| (b) | median Δx/Δy of each frame vs the reference (px) | inside the dotted match-radius band → registered grid, pixel matching; drifting → translation-only or unaligned series, matching on the sky needs per-frame WCS |
| (c) | detections per track (fraction of frames) | the `min_detection_fraction` line; a bump at low completeness = faint stars or a bad reference frame |
| (d) | max offset from the track median vs instrumental mag | above the dashed match radius (red) = the track jumped to another star |
| (e) | RMS of the instrumental magnitude per track | per-frame offset (clouds) removed, so high RMS = identity error or variable; the object of interest is the orange star |
| (f) | field map coloured by position RMS + residual vectors of the most shifted frame | rotation/scale pattern = the registration left more than a shift |

The `.ecsv` lists per track `n_detections`, `detection_fraction`, `pos_rms_px`,
`pos_max_px`, `pos_rms_arcsec`, `pos_max_arcsec`, `mag_inst_median`,
`mag_inst_rms`, `suspect`, `is_ooi`.

## Inter-filter residual geometry

When a separation histogram has a **tail to large offsets**, these figures show
*where* on the reference image those offsets sit. They are written together
with the existing inter-filter separation plots
(`correlation_inter_filter_separation_plot`; same
`correlation_inter_filter_max_pair_plots` cap).

| File (stem) | When | Content |
|-------------|------|---------|
| `inter_filter_correlation_geometry_reference_<other>` | After inter-filter correlation | 2×2: quiver on the **reference image**, \|offset\| vs radius, radial vs \(r\), tangential vs \(r\) |
| `inter_filter_correlation_geometry_pair_NNN_*_<other>` | Per paired exposure (capped) | Same 2×2 for that pair |
| `inter_filter_correlation_geometry_overview` | If more than one pair | RMS radial vs RMS tangential (1:1 line) and RMS vs pair |

Other-filter sky positions are reprojected onto the **reference WCS**. Arrows
are \((x_\mathrm{other\ on\ ref} - x_\mathrm{ref},\, y_\mathrm{other\ on\ ref} - y_\mathrm{ref})\)
in reference pixels (magnified so they are visible). Colour is on-sky
separation in arcsec.

A median \((\mathrm{d}x, \mathrm{d}y)\) is subtracted **only** for the radial /
tangential panels, so a bulk pointing/WCS offset does not leak into those
components. The quiver still shows the raw vectors.

### How to tell the patterns apart

- **Bulk shift** (wrong CRVAL / a constant pointing offset): all arrows nearly
  parallel and similar length. Histogram moves as a whole; no radius tail.
  Stats box: large median \((\mathrm{d}x, \mathrm{d}y)\); after removal, both
  RMS values are small.
- **Rotation** (images rotated relative to each other, or a CROTA/CD mismatch):
  arrows swirl around the field centre. \|offset\| and the **tangential**
  residual grow linearly with radius (dashed median \(d/r\) line). Points
  **above** the 1:1 line on the overview. Corner stars make the separation
  **tail**.
- **Plate-scale / magnification**: arrows point radially in or out.
  **Radial** residual grows linearly with radius. Points **below** the 1:1 line.
- **Field distortion** (pincushion/barrel, unmodelled SIP, differential
  refraction): radial (or mixed) residuals that **curve** or fan away from the
  dashed line, usually worse in the corners. Quiver is not a clean swirl or
  a clean radial field.
- **Wrong matches**: large arrows scattered with no spatial pattern; both RMS
  values high and the histogram tail is not concentrated at large \(r\).

The implied rotation (arcmin) and scale (%) in the stats box are the median
\(d/r\) converted to those units — a first-order number, not a fitted WCS.

## Catalog cross-match separations

The histogram (`differential_catalog_crossmatch_separations`) of
`match_sep_arcsec` often shows a **sharp core** (true matches, limited by
astrometry and centroids) plus a **tail** out to the search radius
(`calibration_match_radius`, default 2″). That tail is expected in a crowded
field such as NGC 7789; these extra figures say *which* of the usual causes it
is.

| File (stem) | Content |
|-------------|---------|
| `calibration_crossmatch_diagnostics` | Log-y histogram; \|offset\| vs magnitude; \|offset\| vs radius; nearest vs second-nearest catalog star |
| `calibration_crossmatch_geometry` | Same 2×2 quiver / radial / tangential layout as the inter-filter geometry (catalog projected onto the image WCS) |

Written with the histogram when `calibration_crossmatch_separation_histogram` is on.
Per-epoch copies of these figures (and mag–error / catalog-check panels) are
capped by `calibration_max_epoch_plots` (default 25), same idea as the
inter-filter pair cap. After `Magnitude output` the pipeline writes the
calibrated ECSV and then these plots — that was a silent wait on C7 nights
with many epochs.

### How to read them

- **Chance coincidences / crowding** (typical in an open cluster): tail is
  **not** a clean function of radius; many points sit near the **1:1 line** in
  nearest vs second-nearest (`match_sep2_arcsec` ≈ `match_sep_arcsec`); faint
  stars dominate the tail. The quiver looks **random**. Tighten
  `calibration_match_radius`, drop ambiguous pairs (`sep2` close to `sep`), or
  restrict to brighter catalog stars.
- **WCS rotation / scale / distortion**: \|offset\| **grows with radius**;
  quiver is a swirl (rotation) or radial field (plate scale). Same language as
  the inter-filter geometry section above. Re-solve WCS (SIP) or check the
  plate scale.
- **Bulk CRVAL offset**: histogram peak **not** at zero; arrows nearly parallel
  and similar length. Median \((\mathrm{d}x, \mathrm{d}y)\) in the stats box is
  large; after removing it, RMS radial/tangential are small.
- **Saturated / blended centroids**: tail at the **bright** end of \|offset\| vs
  mag, often in the cluster core. Those stars should not enter the ZP fit
  (they usually fail `is_calibrator` already).
- **Proper motion / epoch mismatch**: modest extra scatter with no spatial
  pattern, more for nearby high-\(\mu\) stars. Gaia with epoch correction is
  the next catalog step if the core itself is wider than the expected
  astrometric floor.

Orange stars on the diagnostic scatter are stars **used in the calibration
fit**; grey points are catalog matches that were rejected by the pre-fit
quality cuts or the residual clip. A tail that is almost only grey is already
handled. A tail that still contains orange stars is contaminating the ZP
(usually because a cut was skipped to keep `calibrator_min_keep` stars).

## Katalog vs. Extraktion

The four catalog-check figures use **one plot API** and the **same residual as
the fit** that produced the calibrated magnitudes. There is no second,
median-only ZP hidden in the diagnostics.

\[
r = m_\mathrm{cat} - m_\mathrm{inst} - T\cdot c - \mathrm{ZP}.
\]

| Fit | \(T\) | \(\mathrm{ZP}\) | What a slope of \(r\) vs color means |
|-----|-------|-----------------|--------------------------------------|
| Median-ZP (teaching script and pipeline `median_zp`) | \(0\) | median of \(m_\mathrm{cat}-m_\mathrm{inst}\) | the **missing color term** |
| Linear fit (pipeline `linear_fit`) | `color_term` from `TransformationCoefficients` | `zero_point` from the same object | a **leftover** trend after \(T\cdot c+\mathrm{ZP}\) |

Color \(c\) is the catalog index from `color_index_filters` (not hardcoded
\(B-V\)). Stars used in the fit (`is_calibrator_<filter>`) are overplotted on
catalog matches that were clipped. The student extract script has no clip, so
it passes no mask.

| File (stem) | Content |
|-------------|---------|
| `instrumental_vs_catalog_<filter>_<epoch>` | Observed vs catalog mag, **always** with \(r\) vs mag underneath. A 1:1 line only when x is already on the catalog scale (`show_one_to_one`, student script). |
| `zeropoint_residual_distribution_<epoch>` | Histogram of **fit** residuals (optional Gaussian with \(\sigma=\mathrm{RMS}\)). Overlay of several filters: the stats box lists **N / median / RMS per filter**. |
| `zeropoint_residual_vs_color_<f1>_<f2>_<epoch>` | Same \(r\) vs catalog color, with per-filter median, RMS, and slope. Title “Residual color term with pure ZP?” vs “Residuals after \(T\cdot c+\mathrm{ZP}\)”. |
| `calibration_color_color_cal_stars_<epoch>` | Catalog color vs **calibrated** observed color (after \(\Delta\mathrm{ZP}\), or after the full transformation). Guide line is slope 1 through the median offset, not a naive 1:1 on instrumental \((B-V)\). |

The transformation panels under `<output>/diagnostics/calibration/` are the fit view
with the line \(T\cdot c+\mathrm{ZP}\). These diagnostic figures must agree
with that residual, not invent a second one.

**Calibrators per epoch** — `calibration_night_summary_*.pdf` (and
`calibration_per_image_summary_*.pdf`) plot T, ZP, **and n stars used in the
fit** vs epoch. The terminal prints `Calibrators in epoch …: V=12, B=11`. A
drop in n on later visits is the old intra-correlation intersection (star must
be on every frame). Sparse tracks (`require_complete_intersection=False`)
should keep n roughly stable if the catalog is still in the field.

## Pier-flip flat correction

`diagnostics/calibration/pier_flip_flat_<filter>_<night>` (with
`pier_flip_flat_correction`, nights with frames on both sides of the pier).
**Left:** the fitted odd flat error ε (mmag, red = stars measured fainter)
over the sensor area the stars cover, the rotation centre (+) and one arrow
per star from its position before the flip to the one after, coloured by
its measured step. **Right:** measured step per star (mean on side 1 minus
side 0, common mode of each frame removed) against the step predicted by ε,
with the 1 : 1 line; grey open symbols were left out of the fit (variable
stars, outliers). Steps are relative to the common mode, so ε is fixed only
up to a constant (that goes into the zero point). The title gives the
linear terms (mmag per 1000 px), the subtitle the rms of the star-wise
steps before and after.

How to read it: points along the 1 : 1 line and a clear drop of the rms —
the flat error explains the steps; scatter left around the line — flat
structure on scales smaller than the polynomial (rings, dust) or too few
frames per side. An object of interest near the rotation centre hardly
moves and barely changes; stars near the edge move most. Even parts of the
flat error (vignetting, a radial pattern) map onto themselves under the
rotation and can neither cause steps nor be measured here.

## Cluster membership (Gaia)

Supervisor post-processing (`identify_cluster_gaia_data`) selects members in
**astrometric** space \((\mu_{\alpha*},\,\mu_\delta,\,\varpi)\), not in
distance \(d=1/\varpi\). Figures land under `diagnostics/cluster/`.

| File (stem) | Content |
|-------------|---------|
| `cluster_pm_members` | \(\mu_{\alpha*}\) vs \(\mu_\delta\): field in grey, members coloured by \(P_\mathrm{mem}\), Simbad μ as a star. Axes follow the member clump (median ± MAD), not PM outliers. |
| `cluster_parallax` | Left: \(\varpi\) histogram in the member window. Right: \(G\) vs \(\varpi\) (same \(\varpi\) limits). Nearby dwarfs at \(\varpi\gtrsim 10\,\mathrm{mas}\) are kept off-axis. |
| `cluster_pmem` | Histogram of \(P_\mathrm{mem}\) with the keep-threshold; a clean split looks bimodal. |
| `cluster_mu_plx_3d` | Four views of \((\mu_{\alpha*},\,\mu_\delta,\,\varpi)\) as QC only — this is not where members are defined. |

The pipeline mixture model (or HDBSCAN fallback) writes `is_cluster_member`
and `cluster_p_mem` on the full post-processed ECSV. With the Gaia errors and
correlations (always queried) it is fitted by extreme deconvolution (Bovy
et al. 2011, EM in log space; 2–5 components chosen by BIC, so a wide field
can take several): the components are the intrinsic distributions and each
star's \(P_\mathrm{mem}\) uses its own covariance, so faint members with
large errors are not pushed into the field component. The cluster is the
component with the highest density at the Simbad (μ, ϖ)
(`cluster_membership_method`: `gmm` = XD when errors exist, `xd` requires
them, `hdbscan`). The **student** extract
script uses a **parallax window** on Gaia \(G\) vs \(\varpi\) (optional μ box
and RUWE). That is a teaching cut, not \(P_\mathrm{mem}\). A star on the edge
of the window can be a member in the supervisor table and field in the student
CMD, or the other way around.

## Light curves

The pipeline writes one long table `tables/light_curves.ecsv` (source × filter ×
epoch). JD and folded figures under `results/lightcurves/` are views of that
table. QC lives under `diagnostics/lightcurves/`.

**Catalog bands** (Bessell UBVRI, SDSS ugriz) use `mag_cal_*` after the ZP /
colour-term fit. **Unfiltered bands** (Clear, luminance, white, …) have no
catalog standards: calibration skips the catalog download and ZP fit, and
`LightCurveStep` writes **relative flux** (each star against the weighted
leave-one-out common mode of the field, then divided by its own median so the
continuum sits at ≈ 1). The long table then
has `quantity="flux"` for those rows.

Time is `BJD_TDB − 2450000` when barycentric correction succeeds (observatory
location + RA/Dec), otherwise `JD − 2450000`. Grey bands mark local nights
(`night_id = floor(JD)`: a night runs from noon UT to noon UT, so a
European night is not split at midnight UT; labels give the evening date).
Short faint outlier runs (up to 15 min, with their faint flanks) and
bright spikes stay in the table (`flag_outlier`) and are drawn as open grey
points; a coherent eclipse dip is not flagged. Y-limits follow unflagged points.

**Two products on one table.** `mag` / `mag_err` (or `flux` for unfiltered
bands) is the **catalog-transformed** curve: absolute level and colour.
`mag_err` is the point-to-point error (photometry and the zero point of the
epoch's own fit); `mag_err_sys` is the offset common to all points sharing
the calibrators (catalog σ, a zero point shared by the night). The
**differential** product (`light_curve_differential=True`, default) uses only
instrumental magnitudes (`mag_inst`, from `mag_inst_*` / `mag_*` of the
photometry table): per filter, the quietest field stars of similar brightness
to the OOI (all field stars, not only catalog calibrators) form a comparison
ensemble. Their weighted mean offset per epoch is the common mode
(`ens_offset`: clouds, extinction, tracking). Every source is divided by it in
flux: `dmag = mag_inst − ens_offset` (median 0), `dflux = 10^(−0.4 dmag)`
(continuum ≈ 1). `dmag_err` is `√(σ_inst² + σ_ens²)`, without any catalog
term. Ensemble stars (`is_ensemble`) are measured against the ensemble
without themselves, so their `dmag` scatter is a fair check. Selection runs
twice: a robust (MAD) preselection, so one bad epoch cannot hide by picking
the stars it spared, then the plain RMS without the flagged epochs, so stars
with short eclipses drop out. Candidates and the chosen ensemble are listed
in `tables/light_curve_ensemble.ecsv`.

**Observables per row.** `fwhm` (median FWHM of the frame, px), `sky`
(median sky per pixel before the background was subtracted, image units)
and `x` / `y` (pixel position of the source) belong to the frame of the
row's filter. On aligned frames `x` / `y` are positions on the common grid,
not on the sensor; `x_sensor` / `y_sensor` are the positions on the
reduced, unaligned frame. reduce writes the mapping frame -> aligned grid
of every aligned frame into its header (`ALGNM11` … `ALGNM23`, top two rows
of the 3×3 matrix, 0-based pixels, pier flip and `crop_to_common_coverage`
included; `wcs`: affine fit of the WCS mapping; none for `flow`; stacks drop
it), and the extraction inverts it. `pier_flip` is 1 for frames from the other side of the pier than the reference (rotated by more than 90°), else 0. `forced` is 1 where the object was not detected on the frame and was measured at its known position (`forced_photometry_ooi`, deep minima), else 0. Colour rows, frames aligned before
these keywords existed and tables written before these columns existed
carry NaN (old tables: `x` / `y` of the reference filter only).

**Bad epochs** (`flag_epoch`, reason in `flag_epoch_reason`) are global: a
cloud dims every star. Reasons: `ensemble_incomplete` (fewer than half of
the ensemble measured), `transparency` (the common mode leaves its night's
extinction trend, linear in airmass, by more than
`max(5 σ_robust, 0.05 mag)`), `ensemble_scatter` (the ensemble stars disagree
with each other: patchy clouds). A thin cloud that the ensemble corrects is
not flagged. Bad epochs are drawn as orange ×, distinct from per-source
outliers (open grey), and stay out of the y-limits. Rows are never deleted.

| File (stem) | Content |
|-------------|---------|
| `lightcurve_jd_<name>_<filter>` | Science light curve (OOI). Magnitudes inverted; y-limits span unflagged points (eclipse dips stay in view). Open circles: the object was not detected on the frame and was measured at its known position (forced photometry, e.g. in a deep eclipse); these points are real measurements with larger errors. |
| `lightcurve_diff_jd_<name>_<filter>`, `lightcurve_diff_folded_<name>_<filter>` | Differential product (`dflux`, OOI / ensemble) of the same source. |
| `ensemble_qc_<filter>` | Common mode per epoch with bad epochs by reason; scatter of the ensemble stars; `dmag` of ensemble stars (leave-one-out) and OOI. Under `diagnostics/lightcurves/`. |
| `residuals_vs_observables_<name>_<filter>` | Top row: differential residual of the OOI (`dmag`, Clear: relative flux; minus the nightly median) vs airmass, FWHM, sky, pixel x / y and time. Bottom row: the same for a check star, the quietest star within ±1 mag of the OOI outside the comparison ensemble (ensemble members cannot serve: their leave-one-out residuals average to zero by construction). Theil–Sen slope with 95 % interval and Spearman ρ per panel; red when significant. Outliers, bad epochs and eclipse windows are grey and stay out of the trend; give the OOI a `transit_duration` (hours), otherwise the ±0.05-phase window can cover the whole night. x / y are the positions on the sensor (`x_sensor` / `y_sensor`) when the frames carry the alignment mapping, else on the aligned grid. Last column: **joint fit**, one weighted linear fit of the residual on all observables and the time in the night (hours from the night's median time) at once, coefficients in mmag per 1σ of the observable (comparable across observables), errors scaled by \(\sqrt{\chi^2_\mathrm{red}}\) when the scatter exceeds the error bars, red when p < 0.01. Grey terms have a variance inflation factor VIF > 10: the other observables predict them, so the data cannot tell them apart (airmass and time within one night, often the FWHM too); use several nights. With frames from both sides of the pier (meridian flip; `pier_flip` in `light_curves.ecsv`, from the alignment mapping: frame rotated by more than 90° against the reference) the sensor position is a two-valued switch: it enters as a **pier-side step** in mmag (flat-field difference between the two sensor regions) instead of x / y; the drift within a side follows time. RMS before and after the fit. Under `diagnostics/lightcurves/` (`plot_light_curve_residuals`). |
| `residuals_joint_fit_<name>_<filter>.ecsv` | The joint fits of the OOI (`role` `ooi`) and its check star (`check`): per observable `coef` (mag per unit), `coef_mmag_per_sigma` with errors, `p_value`, `vif`, `separable`, `significant`, and `n`, `rms_before_mmag`, `rms_after_mmag`, `chi2_reduced`. One summary line per source in the terminal. |
| `shape_models_<name>_<filter>` | Simple shape benchmark (`plot_light_curve_shape_models`) on the differential curve: **constant** (is the star variable at all?), and with a period (given or measured) a **sinusoid** (pulsation, rotation) and a **trapezoid minimum** (transit, eclipse: depth, total duration, ingress, centre within ±0.02 in phase) over the folded data (minimum at 0, zoomed to the covered phases; without a period against time, constant only). Legend: χ²/ν and ΔBIC against the best model (BIC = χ² + k ln N, lowest wins, ΔBIC > 10 strong). χ²/ν of the best model near 1: described down to the noise; well above 1: structure left or errors too small. The benchmark fits shapes, not causes: a pier-flip step or a cloud can "prefer" a trapezoid on a constant star — compare with the check star. Values in `tables/shape_fits.ecsv`. |
| `periodogram_<name>_<filter>` | Period search (`light_curve_period_search`), one row per method: periodogram over trial period (peak red, ephemeris period dashed green), the differential curve folded on the peak P and on 2P, brighter up. Lomb–Scargle fits a sinusoid: FAP is the chance that noise alone gives a peak this high (significant below 10⁻³); an eclipsing binary with similar minima appears at **P/2** — the 2P fold then shows two different minima. BLS fits a box (transit, eclipse): SDE = (peak − mean) / σ of the periodogram, significant above 7. A significant peak with fewer than two cycles in the baseline (one night: a transit or a trend) is a variation, not a period: "< 2 cycles", not used for folding (`usable` False). The FAP assumes white noise; trends within a night (Clear at high airmass, slow variables) make it far too small. Lomb–Scargle therefore also gives the red-noise factor β (scatter of the residuals binned over 15–60 min against white noise, 1 = white) and compares the best peak with the best other peak and with the daily aliases f ± 1, 2 d⁻¹ (with two nights these lie inside the main peak's envelope and are compared explicitly): their χ² difference divided by χ²_ν β² below 10 means **ambiguous** — another period fits as well, the curve is not folded (`usable` False). Neither is a period whose fold leaves more than half of the cycle without points (largest phase gap > 0.5, "cycle not covered"; e.g. the same hour every night and P = 0.5 d). Coverage counts the phase, not the observed time: one hour per night over two weeks covers a 5-d period. Example: two 3-h nights of an HW Vir binary in Clear gave FAP 10⁻⁵⁸ but Δχ² = 2.4 against an alias, and field stars with periods of months got "periods" of hours. Notes under the title: correlated noise (β > 1.5), ambiguous period, uncovered phases, daily aliases \(1/|1/P \pm 1\,\mathrm{d}^{-1}|\) (single site: compare the folds; with two nights the winner depends on the night-to-night zero point), fewer than two cycles in the baseline, one night only, coarsened grid (narrow `light_curve_period_min` / `_max`). Under `diagnostics/lightcurves/`; values in `tables/period_search.ecsv` (`period`, `period_err`, `t0`, `fap` / `sde`, `amplitude_mag`, `duration_d`, `red_noise_beta`, `alias_period`, `alias_dchi2`, `phase_gap`, `significant`, `ambiguous`, `usable`, `note`). |
| `lightcurve_color_phase_<name>_<colour>` | With `light_curve_color` (e.g. `B-V`) and a period (given or measured): top left both bands against phase (differential `dmag` minus median, minimum / transit at 0, zoomed to the covered phases), below the colour against phase (bluer up), phase-bin medians in black. Right: colour against the error-weighted mean brightness of both bands with a weighted line; the title gives d(colour)/d(second band) with error and p (red when p < 0.01) and the airmass term (colour extinction between object and ensemble, which differ in colour; both colour panels show the colour with it removed). The colour is the differential one (`dmag_B − dmag_V`, level from the catalog colour), which cancels the common mode in each band; the catalog colour only without the differential product. The mean brightness is used because against V alone the V noise sits in both axes with opposite signs and fakes a negative slope on flat curves. Reading: **pulsation** — colour follows brightness over the whole cycle (B−V ≈ +0.3…0.5 per mag); **eclipse** — colour changes only in the minima (redder when the hotter star is covered); **transit** — slope ≈ 0 (slightly positive: limb darkening makes the transit deeper in blue). Flagged points and bad epochs left out. |
| `lightcurve_folded_<name>_<filter>` | Phase \(0\ldots 1\) (optionally two cycles), marker at phase 0. |
| `check_star_qc_<filter>` | OOI vs the **K most variable catalog calibrators** (excess RMS, not raw RMS). OOI `id`s are removed from the calibrator pool even if they have `mag_std_*`. |
| `calibrator_variability_<filter>` | Catalog calibrators only (OOI excluded): excess RMS vs magnitude, residual LCs (top-K in colour). |
| `lightcurve_overview_<filter>` | OOI + N random field stars (only if `plot_light_curve_all_objects`). |
| `lightcurve_nights_jd_<name>_<filter>` | Same source, colour/marker per local night (C7 `4_compare_nights.py`). |
| `lightcurve_nights_folded_<name>_<filter>` | Folded overlay of those nights (needs period + `transit_time` as BJD_TDB). |
| `lightcurve_nights_panels_<name>_<filter>` | One JD panel per night, shared y-limits. |

**Excess RMS** is \(\sqrt{\max(0,\mathrm{RMS}^2-\mathrm{median}(\sigma_m)^2)}\)
on unflagged points. Faint, noisy stars have large raw RMS but little excess;
a calibrator that is actually variable ranks high. Stats:
`tables/calibrator_lc_stats.ecsv`. Replot from the long table with the C7
script `3_plot_lightcurve.py` (`tables/epoch_meta.json` is written at
calibration). Compare nights with `4_compare_nights.py` (one ECSV that
already spans several nights, or a list of per-night output directories).
Match the variable by `object_id`, sky coordinates, or `object_name` — ids
need not agree across separate pipeline runs.


