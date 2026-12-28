"""Background noise, saturation and aperture corrections for the extraction.

The pixel uncertainty map (``UNCERT``) holds photon, read and dark noise.
What it cannot know is measured here on the image itself:

* :func:`background_noise` places apertures at star-like blank positions
  and compares the scatter of their sky-subtracted sums with the map
  prediction. Unresolved faint stars (confusion), flat-field structure,
  scattered light and correlated noise all raise it; the background part of
  every flux error is scaled by ``max(1, factor)``. The median of the sums
  is the confusion offset of the typical star (:func:`confusion_bias`).
* :func:`saturated_sources` flags stars with a pixel near ``SATLEVEL`` in
  the frame *before* the 2D background subtraction.
* :func:`aperture_correction` measures, per image, how much flux bright
  isolated stars have outside the measurement aperture (or outside the PSF
  normalisation). It changes with seeing, so without it per-night or
  ensemble calibrations see seeing as a brightness change.
"""

from __future__ import annotations

import math

import numpy as np
from astropy.stats import SigmaClip
from photutils.aperture import (
    ApertureStats,
    CircularAnnulus,
    CircularAperture,
    aperture_photometry,
)

#: Error of a median relative to a mean for Gaussian data, sqrt(pi/2).
MEDIAN_ERROR_FACTOR = math.sqrt(math.pi / 2.0)
_MAD_TO_SIGMA = 1.4826


def _robust_std(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float("nan")
    return float(_MAD_TO_SIGMA * np.median(np.abs(v - np.median(v))))


def source_disk_mask(
    shape: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
) -> np.ndarray:
    """True within ``radius`` of every detected source (for the sky only).

    A neighbour's wings in the annulus raise even a clipped median; masking
    the detected sources removes that bias (the star itself is never in its
    own annulus as long as ``radius`` < annulus inner radius).
    """
    ny, nx = shape
    mask = np.zeros((ny, nx), dtype=bool)
    r = float(radius)
    ri = int(np.ceil(r))
    dy, dx = np.mgrid[-ri : ri + 1, -ri : ri + 1]
    disk = dx**2 + dy**2 <= r * r
    for xc, yc in zip(np.asarray(x, dtype=float), np.asarray(y, dtype=float), strict=True):
        if not (np.isfinite(xc) and np.isfinite(yc)):
            continue
        ix, iy = int(round(xc)), int(round(yc))
        x0, x1 = ix - ri, ix + ri + 1
        y0, y1 = iy - ri, iy + ri + 1
        sx0, sy0 = max(0, -x0), max(0, -y0)
        x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x1, nx), min(y1, ny)
        if x0c >= x1c or y0c >= y1c:
            continue
        mask[y0c:y1c, x0c:x1c] |= disk[sy0 : sy0 + (y1c - y0c), sx0 : sx0 + (x1c - x0c)]
    return mask


def annulus_sky(
    data: np.ndarray,
    sigma_map: np.ndarray,
    annulus: CircularAnnulus,
    mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Sky level and its map-predicted noise in each annulus.

    ``sky`` is the 3σ-clipped median per pixel of the annulus pixels outside
    ``source_mask`` (:func:`source_disk_mask` of the detected stars), so
    neighbours and cosmic rays in the annulus do not pull it up;
    ``sigma_map`` is the median map σ of the annulus pixels; ``n_sky`` the
    number of pixels used.
    """
    clip = SigmaClip(sigma=3.0, maxiters=10)
    sky_mask = mask
    if source_mask is not None:
        sky_mask = source_mask if mask is None else (np.asarray(mask, dtype=bool) | source_mask)
    stats = ApertureStats(data, annulus, mask=sky_mask, sigma_clip=clip)
    sky = np.atleast_1d(np.asarray(stats.median, dtype=float))
    n_sky = np.atleast_1d(np.asarray(stats.sum_aper_area.value, dtype=float))
    map_stats = ApertureStats(sigma_map**2, annulus, mask=mask)
    sigma = np.sqrt(np.atleast_1d(np.asarray(map_stats.median, dtype=float)))
    return {"sky": sky, "sigma_map": sigma, "n_sky": n_sky}


def aperture_flux_errors(
    aperture_sum_err: np.ndarray,
    sigma_sky_map: np.ndarray,
    aperture_area: np.ndarray,
    n_sky: np.ndarray,
    noise_factor: float = 1.0,
) -> np.ndarray:
    """1σ net flux error of aperture photometry with a median sky.

    ``aperture_sum_err²`` (map) holds source and background noise. Its
    background part ``A·σ_sky²`` is replaced by ``f²·A·σ_sky²`` and the error
    of the median sky ``f²·(π/2)·A²·σ_sky²/n_sky`` is added, with the
    empirical ``noise_factor`` ``f`` (:func:`background_noise_factor`).
    """
    a = np.asarray(aperture_area, dtype=float)
    s2 = np.asarray(sigma_sky_map, dtype=float) ** 2
    total = np.asarray(aperture_sum_err, dtype=float) ** 2
    source = np.maximum(total - a * s2, 0.0)
    f2 = float(noise_factor) ** 2
    n = np.maximum(np.asarray(n_sky, dtype=float), 1.0)
    background = f2 * (a * s2 + MEDIAN_ERROR_FACTOR**2 * a**2 * s2 / n)
    return np.sqrt(source + background)


def _empty_positions(
    shape: tuple[int, int],
    sources_xy: np.ndarray,
    exclusion_radius: float,
    edge: float,
    mask: np.ndarray | None,
    n_wanted: int,
    rng: np.random.Generator,
) -> np.ndarray:
    ny, nx = shape
    if nx <= 2 * edge or ny <= 2 * edge:
        return np.empty((0, 2))
    cand = np.column_stack(
        [rng.uniform(edge, nx - edge, 20 * n_wanted), rng.uniform(edge, ny - edge, 20 * n_wanted)]
    )
    if sources_xy is not None and len(sources_xy):
        from scipy.spatial import cKDTree

        dist, _ = cKDTree(np.asarray(sources_xy, dtype=float)).query(cand, k=1)
        cand = cand[dist > exclusion_radius]
    if mask is not None and cand.size:
        ix = np.clip(np.round(cand[:, 0]).astype(int), 0, nx - 1)
        iy = np.clip(np.round(cand[:, 1]).astype(int), 0, ny - 1)
        cand = cand[~np.asarray(mask, dtype=bool)[iy, ix]]
    return cand[:n_wanted]


#: Blank apertures for the background noise keep this many FWHM from every
#: detected star: as close as a resolved neighbour comes to a star. Apertures
#: in the voids between stars (the former ``r_out + r`` distance) missed the
#: light of unresolved faint stars that every real star has around it.
STAR_LIKE_SEPARATION_FWHM = 2.5


def _sigma68(values: np.ndarray) -> float:
    """Half the 16–84 % range (σ for Gaussian data, keeps moderate skew)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float("nan")
    p16, p84 = np.percentile(v, [15.865, 84.135])
    return float(0.5 * (p84 - p16))


def background_noise(
    data: np.ndarray,
    sigma_map: np.ndarray,
    sources_xy: np.ndarray,
    radius: float,
    r_in: float,
    r_out: float,
    *,
    min_separation: float,
    mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
    n_apertures: int = 400,
    seed: int = 0,
) -> dict[str, float]:
    """Background noise and confusion offset at star-like blank positions.

    Apertures of the measurement size are placed at random positions at
    least ``min_separation`` from every detected source (where a star could
    sit, see :data:`STAR_LIKE_SEPARATION_FWHM`) and measured exactly like a
    star (clipped-median sky in the annulus). ``data`` should be the image
    the stars are measured on (with the neighbour model removed when the
    photometry subtracts neighbours).

    Keys:

    * ``factor``: ``sigma`` / the map prediction of
      :func:`aperture_flux_errors` for zero source flux;
    * ``sigma``: half the 16–84 % range of the net sums;
    * ``offset``: their median. The light of unresolved faint stars in an
      aperture is skewed: most apertures hold less than the mean the annulus
      measures, a few much more. ``offset`` < 0 is what the typical star
      loses (crowded fields, poor seeing); the mean stays near zero;
    * ``p90``: 90th percentile of the net sums (the bright tail);
    * ``n``: apertures used.

    With fewer than 30 apertures all values are NaN.
    """
    rng = np.random.default_rng(seed)
    pos = _empty_positions(
        np.shape(data),
        sources_xy,
        exclusion_radius=float(min_separation),
        edge=r_out + 2.0,
        mask=mask,
        n_wanted=n_apertures,
        rng=rng,
    )
    nan = {"factor": float("nan"), "sigma": float("nan"), "offset": float("nan"),
           "p90": float("nan"), "n": int(len(pos))}
    if len(pos) < 30:
        return nan
    ap = CircularAperture(pos, radius)
    ann = CircularAnnulus(pos, r_in, r_out)
    phot = aperture_photometry(data, ap, error=sigma_map, mask=mask)
    sky = annulus_sky(data, sigma_map, ann, mask=mask, source_mask=source_mask)
    area = np.asarray(ap.area_overlap(data, mask=mask), dtype=float)
    net = np.asarray(phot["aperture_sum"], dtype=float) - sky["sky"] * area
    predicted = aperture_flux_errors(
        np.asarray(phot["aperture_sum_err"], dtype=float),
        sky["sigma_map"],
        area,
        sky["n_sky"],
        noise_factor=1.0,
    )
    measured = _sigma68(net)
    expected = float(np.nanmedian(predicted))
    if not (np.isfinite(measured) and np.isfinite(expected) and expected > 0):
        return nan
    return {"factor": measured / expected, "sigma": measured, "offset": float(np.nanmedian(net)),
            "p90": float(np.nanpercentile(net, 90)), "n": int(len(pos))}


def confusion_bias(flux: np.ndarray, offset: float) -> np.ndarray:
    """Magnitude by which the typical star of measured ``flux`` appears too
    faint when the median blank-aperture sum is ``offset`` (< 0 in crowded
    fields): ``2.5·log10((F − offset) / F)``; NaN where undefined. Not
    applied to the magnitudes (the mean flux is unbiased)."""
    f = np.asarray(flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        true = f - float(offset)
        out = 2.5 * np.log10(true / f)
    return np.where(np.isfinite(out) & (f > 0) & (true > 0), out, np.nan)


def saturated_sources(
    raw_counts: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
    saturation_level: float,
    fraction: float = 0.9,
) -> np.ndarray:
    """True where a pixel within ``radius`` reaches ``fraction·saturation``.

    ``raw_counts`` must be in the unit of ``saturation_level`` (electrons
    for the image times ``EXPTIME``, as ``SATLEVEL`` is written by the
    reduction) and include the sky, i.e. the frame before the 2D background
    subtraction.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.zeros(x.size, dtype=bool)
    if x.size == 0 or not np.isfinite(saturation_level):
        return out
    ap = CircularAperture(np.column_stack([x, y]), max(float(radius), 1.0))
    stats = ApertureStats(np.asarray(raw_counts, dtype=float), ap)
    peak = np.atleast_1d(np.asarray(stats.max, dtype=float))
    return np.isfinite(peak) & (peak >= float(fraction) * float(saturation_level))


def aperture_correction(
    data: np.ndarray,
    sigma_map: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flux_measured: np.ndarray,
    flux_err: np.ndarray,
    r_large: float,
    r_in: float,
    r_out: float,
    *,
    usable: np.ndarray | None = None,
    isolation_radius: float | None = None,
    mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
    min_snr: float = 50.0,
    min_stars: int = 5,
) -> tuple[float, float, int]:
    """Factor from the measured flux to the flux within ``r_large``.

    Uses bright (S/N > ``min_snr``), isolated, ``usable`` stars:
    ``c = median(F(r_large) / F_measured)``, error ``1.2533·σ_robust/√n``.
    Returns ``(nan, nan, n)`` with fewer than ``min_stars`` stars.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    flux = np.asarray(flux_measured, dtype=float)
    err = np.asarray(flux_err, dtype=float)
    ok = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (flux / err > min_snr)
    if usable is not None:
        ok &= np.asarray(usable, dtype=bool)
    if isolation_radius is not None and x.size > 1:
        from scipy.spatial import cKDTree

        dist, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
        ok &= dist[:, 1] > float(isolation_radius)
    idx = np.flatnonzero(ok)
    if idx.size < min_stars:
        return float("nan"), float("nan"), int(idx.size)
    pos = np.column_stack([x[idx], y[idx]])
    phot = aperture_photometry(data, CircularAperture(pos, r_large), mask=mask)
    sky = annulus_sky(
        data, sigma_map, CircularAnnulus(pos, r_in, r_out), mask=mask, source_mask=source_mask
    )
    area = np.pi * r_large**2
    big = np.asarray(phot["aperture_sum"], dtype=float) - sky["sky"] * area
    ratio = big / flux[idx]
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size < min_stars:
        return float("nan"), float("nan"), int(ratio.size)
    value = float(np.median(ratio))
    spread = _robust_std(ratio)
    error = MEDIAN_ERROR_FACTOR * spread / math.sqrt(ratio.size)
    return value, float(error), int(ratio.size)


#: Stars needed for a linear / quadratic aperture-correction surface.
SURFACE_MIN_STARS_LINEAR = 10
SURFACE_MIN_STARS_QUADRATIC = 30
#: Largest weight of one star in the surface fit, in units of the median
#: weight: a bright star has a tiny error, and a slightly saturated or
#: non-linear one would otherwise carry the fit (and stay within the clip).
SURFACE_MAX_WEIGHT_RATIO = 4.0
#: The surface is applied only when it fits the stars significantly better
#: than a constant (weighted F-test, p below this); the quadratic terms only
#: when they are significant against the plane. Frames with few or noisy
#: stars (crowded fields: neighbour light in the ring) otherwise get a
#: pattern of noise.
SURFACE_MAX_P_VALUE = 0.01
#: Crowded fields: the surface is not applied when the noise of blank
#: apertures of the large radius (``r_large``, on the image with the stars,
#: placed where an isolated star of the fit could sit) exceeds this multiple
#: of the uncertainty-map prediction. Unresolved faint stars then dominate
#: ``q``; in a cluster their light follows the cluster and the fit takes it
#: for a PSF change (significant, but wrong). Measured (1 / 2.5 / 4 FWHM):
#: uncrowded frames 0.98–1.42 (HAT-P-20, T CrB, also dense but resolved),
#: NGC 7789 stacks 2.4–2.9, single frames 1.4–2.1, a Galactic-plane field
#: 2.1–2.5. On the high side of the gap: switching off a real surface
#: (up to 130 mmag on HAT-P-20) costs more than a wrong one (a few mmag).
SURFACE_MAX_BLANK_NOISE_FACTOR = 2.0


def _surface_basis(u: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    columns = [np.ones_like(u)]
    if order >= 1:
        columns += [u, v]
    if order >= 2:
        columns += [u * u, u * v, v * v]
    return np.column_stack(columns)


def surface_offset(
    surface: dict, x: np.ndarray, y: np.ndarray, *, cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Offset (mag, level removed) of a fitted :func:`aperture_correction_surface`
    at pixel positions, clamped to the box of the fitted stars; with
    ``cov`` also its prediction error (else zeros)."""
    ny, nx = surface["shape"]
    scale = 0.5 * max(nx, ny)
    u = (np.asarray(x, dtype=float) - 0.5 * nx) / scale
    v = (np.asarray(y, dtype=float) - 0.5 * ny) / scale
    u0, u1, v0, v1 = surface["box"]
    u = np.clip(np.where(np.isfinite(u), u, 0.0), u0, u1)
    v = np.clip(np.where(np.isfinite(v), v, 0.0), v0, v1)
    basis = _surface_basis(u.ravel(), v.ravel(), surface["order"])
    offset = (basis @ surface["coef"] - surface["level"]).reshape(u.shape)
    if cov is None:
        return offset, np.zeros(u.shape)
    err = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", basis, cov, basis), 0.0))
    return offset, err.reshape(u.shape)


def aperture_correction_surface(
    data: np.ndarray,
    sigma_map: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flux_measured: np.ndarray,
    flux_err: np.ndarray,
    r_large: float,
    r_in: float,
    r_out: float,
    *,
    usable: np.ndarray | None = None,
    isolation_radius: float | None = None,
    mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
    min_snr: float = 50.0,
    clip_sigma: float = 3.0,
    blank_separation: float | None = None,
    check_crowding: bool = True,
) -> dict:
    """Position dependence of the aperture correction across one frame.

    The PSF changes across the field (focus, coma, tilt): a small aperture
    then loses a fraction of the light that depends on the position and,
    with the seeing, on the frame; the meridian flip turns the pattern
    with the field. For the stars of :func:`aperture_correction`,
    ``q = 2.5 log10(F(r_large) / F_measured)`` is fitted as a surface in
    the scaled position (linear from :data:`SURFACE_MIN_STARS_LINEAR`
    stars, quadratic from :data:`SURFACE_MIN_STARS_QUADRATIC`), weighted
    (no star above :data:`SURFACE_MAX_WEIGHT_RATIO` × the median weight),
    with iterative ``clip_sigma`` clipping in units of each star's error
    and the intrinsic scatter (starting from the median, so a few precise
    outliers cannot bend the first fit), and shifted so that its median
    over the fitted stars is 0 (the level stays with the global
    correction). Positions are clamped to the box of the fitted stars (no
    extrapolation). Applied only when significant against a constant
    (weighted F-test, ``p_value`` < :data:`SURFACE_MAX_P_VALUE`); the
    quadratic terms only when significant against the plane. With
    ``check_crowding``, not applied in crowded fields either: the noise of
    blank apertures of radius ``r_large`` (:func:`background_noise`, at
    least ``blank_separation`` from every source, default
    ``isolation_radius``, else ``r_out``: where a star of the fit could sit)
    above :data:`SURFACE_MAX_BLANK_NOISE_FACTOR` × the uncertainty-map
    prediction (unresolved stars in ``q``).

    Keys: ``offset`` (mag per source, to subtract: brighter where more
    light falls outside the aperture; zeros when not applied),
    ``offset_err`` (prediction error, mag), ``order`` (−1: too few stars;
    else the order of the fitted surface), ``applied``, ``p_value``,
    ``blank_noise_factor`` (NaN: not checked or too few blank positions),
    ``crowded``, ``n``, ``rms_before`` /
    ``rms_after`` (robust scatter of q about its median / the surface);
    for the diagnostic plot (:func:`surface_offset`): ``fit_x``,
    ``fit_y``, ``fit_q`` (q of the candidate stars minus the level),
    ``fit_used`` (not clipped), ``coef``, ``level``, ``shape``, ``box``.
    """
    from scipy import stats
    from scipy.spatial import cKDTree

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_src = x.size
    out = {"offset": np.zeros(n_src), "offset_err": np.zeros(n_src), "order": -1, "n": 0,
           "applied": False, "p_value": float("nan"),
           "blank_noise_factor": float("nan"), "crowded": False,
           "rms_before": float("nan"), "rms_after": float("nan")}
    flux = np.asarray(flux_measured, dtype=float)
    err = np.asarray(flux_err, dtype=float)
    ok = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (flux / err > min_snr)
    ok &= np.isfinite(x) & np.isfinite(y)
    if usable is not None:
        ok &= np.asarray(usable, dtype=bool)
    if isolation_radius is not None and n_src > 1:
        dist, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
        ok &= dist[:, 1] > float(isolation_radius)
    idx = np.flatnonzero(ok)
    if idx.size < SURFACE_MIN_STARS_LINEAR:
        out["n"] = int(idx.size)
        return out
    pos = np.column_stack([x[idx], y[idx]])
    phot = aperture_photometry(data, CircularAperture(pos, r_large), error=sigma_map, mask=mask)
    sky = annulus_sky(data, sigma_map, CircularAnnulus(pos, r_in, r_out), mask=mask,
                      source_mask=source_mask)
    area = np.pi * r_large**2
    big = np.asarray(phot["aperture_sum"], dtype=float) - sky["sky"] * area
    big_err = np.hypot(np.asarray(phot["aperture_sum_err"], dtype=float),
                       area * np.asarray(sky["sigma_map"], dtype=float)
                       / np.sqrt(np.maximum(np.asarray(sky["n_sky"], dtype=float), 1.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = 2.5 * np.log10(big / flux[idx])
        q_err = 2.5 / math.log(10.0) * np.hypot(big_err / big, err[idx] / flux[idx])
    good = np.isfinite(q) & np.isfinite(q_err) & (q_err > 0)
    idx, q, q_err = idx[good], q[good], q_err[good]
    if idx.size < SURFACE_MIN_STARS_LINEAR:
        out["n"] = int(idx.size)
        return out
    ny, nx = np.shape(data)
    scale = 0.5 * max(nx, ny)

    def _uv(xx, yy):
        return (np.asarray(xx) - 0.5 * nx) / scale, (np.asarray(yy) - 0.5 * ny) / scale

    u, v = _uv(x[idx], y[idx])
    order = 2 if idx.size >= SURFACE_MIN_STARS_QUADRATIC else 1
    keep = np.ones(idx.size, dtype=bool)
    s2 = 0.0

    def _weights(sel: np.ndarray) -> np.ndarray:
        w_ = 1.0 / (q_err[sel] ** 2 + s2)
        return np.minimum(w_, SURFACE_MAX_WEIGHT_RATIO * float(np.median(w_)))

    def _fit(sel: np.ndarray) -> np.ndarray:
        a_ = _surface_basis(u[sel], v[sel], order)
        sw = np.sqrt(_weights(sel))
        return np.linalg.lstsq(a_ * sw[:, None], q[sel] * sw, rcond=None)[0]

    def _clip(res: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, float]:
        scale_r = 1.4826 * float(np.median(np.abs(res[sel])))
        #   intrinsic star-to-star scatter about the surface, beyond the errors
        s2_ = max(0.0, scale_r**2 - float(np.median(q_err[sel] ** 2)))
        #   in units of each star's own error (with the intrinsic scatter):
        #   a precise star far off the surface (saturated, non-linear,
        #   blended) is an outlier even within the scatter of the faint stars
        z = res / np.sqrt(q_err**2 + s2_)
        scale_z = max(1.4826 * float(np.median(np.abs(z[sel]))), 1.0)
        return np.abs(z) <= clip_sigma * scale_z, s2_

    basis_all = _surface_basis(u, v, order)
    #   start from the median, not from a fit: a fit through a few precise
    #   outliers would bend towards them and hide them in the inflated
    #   scatter; stars clipped here come back once the surface fits them
    resid = q - float(np.median(q))
    for iteration in range(10):
        new_keep, s2 = _clip(resid, keep)
        if new_keep.sum() < SURFACE_MIN_STARS_LINEAR:
            break
        if iteration > 0 and np.array_equal(new_keep, keep):
            break
        keep = new_keep
        resid = q - basis_all @ _fit(keep)
    _, s2 = _clip(resid, keep)

    def _wls(order_: int) -> tuple[np.ndarray, float]:
        a_ = _surface_basis(u[keep], v[keep], order_)
        w_ = _weights(keep)
        sw = np.sqrt(w_)
        coef_ = np.linalg.lstsq(a_ * sw[:, None], q[keep] * sw, rcond=None)[0]
        return coef_, float(np.sum(w_ * (q[keep] - a_ @ coef_) ** 2))

    def _p_value(chi2_small: float, k_small: int, chi2_big: float, k_big: int) -> float:
        dof = int(keep.sum()) - k_big
        if dof <= 0:
            return 1.0
        if chi2_big <= 0.0:
            return 0.0
        f_stat = ((chi2_small - chi2_big) / (k_big - k_small)) / (chi2_big / dof)
        return float(stats.f.sf(max(f_stat, 0.0), k_big - k_small, dof))

    n_terms = {0: 1, 1: 3, 2: 6}
    _, chi2_const = _wls(0)
    coef, chi2 = _wls(order)
    if order == 2:
        coef_plane, chi2_plane = _wls(1)
        if _p_value(chi2_plane, 3, chi2, 6) > SURFACE_MAX_P_VALUE:
            order, coef, chi2 = 1, coef_plane, chi2_plane
    p_value = _p_value(chi2_const, 1, chi2, n_terms[order])
    a = _surface_basis(u[keep], v[keep], order)
    resid = q[keep] - a @ coef
    w = _weights(keep)
    dof = max(int(keep.sum()) - a.shape[1], 1)
    chi2_nu = float(np.sum(w * resid**2)) / dof
    cov = np.linalg.pinv((a * w[:, None]).T @ a) * max(chi2_nu, 1.0)
    level = float(np.median(a @ coef))
    box = (float(u[keep].min()), float(u[keep].max()), float(v[keep].min()), float(v[keep].max()))
    out.update({"coef": coef, "level": level, "shape": (int(ny), int(nx)), "box": box,
                "fit_x": x[idx], "fit_y": y[idx], "fit_q": q - level, "fit_used": keep})
    out["order"] = order
    out["p_value"] = p_value
    if check_crowding:
        finite = np.isfinite(x) & np.isfinite(y)
        blank = background_noise(
            data, sigma_map, np.column_stack([x[finite], y[finite]]), r_large, r_in, r_out,
            min_separation=float(
                blank_separation if blank_separation is not None
                else isolation_radius if isolation_radius is not None else r_out
            ),
            mask=mask, source_mask=source_mask,
        )
        out["blank_noise_factor"] = float(blank["factor"])
        out["crowded"] = bool(blank["factor"] > SURFACE_MAX_BLANK_NOISE_FACTOR)
    out["applied"] = bool(p_value < SURFACE_MAX_P_VALUE) and not out["crowded"]
    if out["applied"]:
        #   evaluate at every source, clamped to the box of the fitted stars
        out["offset"], out["offset_err"] = surface_offset(out, x, y, cov=cov)
    out["n"] = int(keep.sum())
    out["rms_before"] = 1.4826 * float(np.median(np.abs(q[keep] - np.median(q[keep]))))
    out["rms_after"] = 1.4826 * float(np.median(np.abs(resid)))
    return out


#: Growth-curve radii (FWHM) and sky ring (FWHM) of the total-flux correction.
GROWTH_RADII_FWHM = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
GROWTH_SKY_RING_FWHM = (7.0, 10.0)


def _moffat_encircled(r: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Encircled-energy fraction of a Moffat profile within radius ``r``."""
    return 1.0 - (1.0 + (np.asarray(r, dtype=float) / alpha) ** 2) ** (1.0 - beta)


def total_flux_correction(
    data: np.ndarray,
    sigma_map: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flux_measured: np.ndarray,
    flux_err: np.ndarray,
    fwhm: float,
    *,
    usable: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
    min_snr: float = 50.0,
    min_stars: int = 5,
) -> dict[str, float]:
    """Factor from the measured flux to the **total** flux of a star.

    Bright (S/N > ``min_snr``), ``usable`` stars without a detected
    neighbour within the sky ring are measured in apertures of
    :data:`GROWTH_RADII_FWHM` with the sky from the ring
    :data:`GROWTH_SKY_RING_FWHM` (other stars masked). A Moffat
    encircled-energy curve ``C·EE(r; α, β) − d·πr²`` fitted to the median
    growth curve ``F(r) / F_measured`` extrapolates beyond 6 FWHM (``d``:
    the stars' own wings in the sky ring); per star
    ``C_i = (F_i(6 FWHM)/F_meas,i + d·π(6 FWHM)²) / EE(6 FWHM)``, the result is their
    median (error ``1.2533·σ_robust/√n``). Keys: ``value``, ``error``, ``n``,
    ``beta``, ``beyond`` (fraction of the light outside 6 FWHM).
    """
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    nan = {"value": float("nan"), "error": float("nan"), "n": 0, "beta": float("nan"),
           "beyond": float("nan")}
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    flux = np.asarray(flux_measured, dtype=float)
    err = np.asarray(flux_err, dtype=float)
    radii = float(fwhm) * np.asarray(GROWTH_RADII_FWHM)
    ring_in, ring_out = (float(fwhm) * r for r in GROWTH_SKY_RING_FWHM)
    ok = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (flux / err > min_snr)
    if usable is not None:
        ok &= np.asarray(usable, dtype=bool)
    if x.size > 1:
        dist, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
        ok &= dist[:, 1] > radii[-1]
    ny, nx = np.shape(data)
    ok &= (x > ring_out) & (x < nx - 1 - ring_out) & (y > ring_out) & (y < ny - 1 - ring_out)
    idx = np.flatnonzero(ok)
    nan["n"] = int(idx.size)
    if idx.size < min_stars:
        return nan
    pos = np.column_stack([x[idx], y[idx]])
    sky = annulus_sky(data, sigma_map, CircularAnnulus(pos, ring_in, ring_out), mask=mask,
                      source_mask=source_mask)["sky"]
    growth = np.empty((idx.size, radii.size))
    for k, r in enumerate(radii):
        sums = np.asarray(aperture_photometry(data, CircularAperture(pos, r), mask=mask)["aperture_sum"], dtype=float)
        growth[:, k] = (sums - sky * np.pi * r**2) / flux[idx]
    good = np.all(np.isfinite(growth), axis=1)
    growth = growth[good]
    if growth.shape[0] < min_stars:
        nan["n"] = int(growth.shape[0])
        return nan
    curve = np.median(growth, axis=0)
    alpha0 = float(fwhm) / (2.0 * math.sqrt(2.0 ** (1.0 / 2.5) - 1.0))
    area = np.pi * radii**2
    #   d: the stars' own wings in the sky ring (a sky too high by a fixed
    #   fraction of the flux per pixel), fitted with the curve
    try:
        fit = least_squares(
            lambda p: p[0] * _moffat_encircled(radii, p[1], p[2]) - p[3] * area - curve,
            [float(curve[-1]), alpha0, 2.5, 0.0],
            bounds=([0.0, 0.1 * alpha0, 1.2, -np.inf], [np.inf, 10.0 * alpha0, 20.0, np.inf]),
        )
    except ValueError:
        return nan
    if not fit.success:
        return nan
    _c, alpha, beta, offset = (float(v) for v in fit.x)
    ee_last = float(_moffat_encircled(radii[-1], alpha, beta))
    per_star = (growth[:, -1] + offset * area[-1]) / ee_last
    value = float(np.median(per_star))
    error = MEDIAN_ERROR_FACTOR * _robust_std(per_star) / math.sqrt(per_star.size)
    return {"value": value, "error": float(error), "n": int(per_star.size), "beta": beta,
            "beyond": 1.0 - ee_last}


#: Neighbour light above this fraction of a star's own flux (within its
#: measurement radius) flags the star as ``blended``.
BLEND_FRACTION = 0.01


def _offset_circle_fraction(radius: float, fwhm: float, beta: float, distances: np.ndarray) -> np.ndarray:
    """Fraction of a unit-flux Moffat star at ``distances`` from a circle's
    centre that falls inside the circle of ``radius`` (numerical, 0.1 px)."""
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    step = min(0.1, radius / 20.0)
    g = np.arange(-radius, radius + step, step)
    gx, gy = np.meshgrid(g, g)
    inside = gx**2 + gy**2 <= radius**2
    px, py = gx[inside], gy[inside]
    norm = (beta - 1.0) / (np.pi * alpha**2) * step**2
    out = np.empty(distances.size)
    for k, d in enumerate(distances):
        out[k] = norm * np.sum((1.0 + ((px - d) ** 2 + py**2) / alpha**2) ** (-beta))
    return out


def neighbour_flux_fraction(
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    fwhm: float,
    radius: float,
    *,
    beta: float = 2.5,
    max_distance_fwhm: float = 10.0,
) -> np.ndarray:
    """Light of the detected neighbours inside each star's measurement circle,
    as a fraction of the star's own flux.

    ``Σ_j F_j · f(d_ij) / F_i`` with ``f(d)`` the fraction of a Moffat star
    (``fwhm``, ``beta``) at distance ``d`` inside a circle of ``radius``;
    neighbours beyond ``radius + max_distance_fwhm·fwhm`` are ignored. NaN
    for stars without a positive flux. Undetected (fainter) neighbours are
    not counted.
    """
    from scipy.spatial import cKDTree

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    f = np.asarray(flux, dtype=float)
    out = np.full(x.size, np.nan)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(f)
    if not np.any(good) or not np.isfinite(fwhm) or fwhm <= 0 or radius <= 0:
        return out
    d_max = float(radius) + float(max_distance_fwhm) * float(fwhm)
    table_d = np.linspace(0.0, d_max, 200)
    table_f = _offset_circle_fraction(float(radius), float(fwhm), float(beta), table_d)
    idx = np.flatnonzero(good)
    pos = np.column_stack([x[idx], y[idx]])
    tree = cKDTree(pos)
    f_pos = np.clip(f[idx], 0.0, None)
    for k, neighbours in enumerate(tree.query_ball_point(pos, d_max)):
        i = idx[k]
        if f[i] <= 0:
            continue
        others = [j for j in neighbours if j != k]
        if not others:
            out[i] = 0.0
            continue
        d = np.hypot(pos[others, 0] - pos[k, 0], pos[others, 1] - pos[k, 1])
        out[i] = float(np.sum(f_pos[others] * np.interp(d, table_d, table_f)) / f[i])
    return out


def moffat_star_model(
    shape: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    fwhm: float,
    beta: float,
    *,
    radius_fwhm: float = 6.0,
    aperture_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Image of Moffat stars (total ``flux``, FWHM, β; stamps of
    ``radius_fwhm`` FWHM) and, with ``aperture_radius``, each star's own
    model summed in a circle of that radius on the same pixels (exact
    overlap, as ``aperture_photometry``)."""
    ny, nx = shape
    alpha = float(fwhm) / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    norm = (beta - 1.0) / (np.pi * alpha**2)
    half = int(np.ceil(radius_fwhm * fwhm))
    model = np.zeros(shape, dtype=float)
    own = np.zeros(np.size(x))
    dy, dx = np.mgrid[-half:half + 1, -half:half + 1]
    for k, (xc, yc, f) in enumerate(zip(np.asarray(x, float), np.asarray(y, float), np.asarray(flux, float),
                                        strict=True)):
        if not (np.isfinite(xc) and np.isfinite(yc) and np.isfinite(f)) or f <= 0:
            continue
        ix, iy = int(round(xc)), int(round(yc))
        stamp = f * norm * (1.0 + ((dx + ix - xc) ** 2 + (dy + iy - yc) ** 2) / alpha**2) ** (-beta)
        y0, y1 = max(0, iy - half), min(ny, iy + half + 1)
        x0, x1 = max(0, ix - half), min(nx, ix + half + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        sub = stamp[y0 - (iy - half):y1 - (iy - half), x0 - (ix - half):x1 - (ix - half)]
        model[y0:y1, x0:x1] += sub
        if aperture_radius is not None:
            ap = CircularAperture((xc - x0, yc - y0), float(aperture_radius))
            own[k] = float(ap.do_photometry(sub)[0][0])
    return model, own


__all__ = [
    "BLEND_FRACTION",
    "GROWTH_RADII_FWHM",
    "GROWTH_SKY_RING_FWHM",
    "MEDIAN_ERROR_FACTOR",
    "annulus_sky",
    "moffat_star_model",
    "neighbour_flux_fraction",
    "aperture_correction",
    "aperture_correction_surface",
    "surface_offset",
    "aperture_flux_errors",
    "background_noise",
    "confusion_bias",
    "STAR_LIKE_SEPARATION_FWHM",
    "SURFACE_MAX_BLANK_NOISE_FACTOR",
    "saturated_sources",
    "source_disk_mask",
    "total_flux_correction",
]
