"""APER sky, flux errors, background noise and confusion, saturation, aperture correction.

The pull tests simulate frames with known star fluxes (Poisson + read
noise) and require ``(measured - true) / error`` to scatter by ~1.
"""

from __future__ import annotations

import numpy as np
import pytest
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry

from ost_photometry.analyze.photometry_quality import (
    MEDIAN_ERROR_FACTOR,
    annulus_sky,
    aperture_correction,
    aperture_flux_errors,
    background_noise,
    confusion_bias,
    saturated_sources,
    source_disk_mask,
)

SIZE = 200
SKY = 400.0  # e- per pixel
READ_NOISE = 8.0
FWHM = 4.0
R_AP, R_IN, R_OUT = 6.0, 10.0, 15.0


def _gaussian(x0, y0, flux, fwhm=FWHM, size=SIZE):
    sig = fwhm / 2.3548
    yy, xx = np.mgrid[:size, :size]
    return flux / (2 * np.pi * sig**2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig**2))


def _frame(stars, rng, extra=None):
    """Electrons, sky subtracted like the analysis frames; σ map as UNCERT."""
    model = np.full((SIZE, SIZE), SKY)
    for x0, y0, flux in stars:
        model += _gaussian(x0, y0, flux)
    data = rng.poisson(model).astype(float) + rng.normal(0.0, READ_NOISE, model.shape)
    if extra is not None:
        data += extra
    sigma = np.sqrt(model + READ_NOISE**2)
    return data - SKY, sigma


def _measure(data, sigma, pos, factor=1.0, detected=None):
    ap = CircularAperture(pos, R_AP)
    ann = CircularAnnulus(pos, R_IN, R_OUT)
    phot = aperture_photometry(data, ap, error=sigma)
    src = None
    if detected is not None:
        src = source_disk_mask(data.shape, detected[:, 0], detected[:, 1], 2 * FWHM)
    sky = annulus_sky(data, sigma, ann, source_mask=src)
    area = ap.area
    flux = np.asarray(phot["aperture_sum"]) - sky["sky"] * area
    err = aperture_flux_errors(
        np.asarray(phot["aperture_sum_err"]), sky["sigma_map"], area, sky["n_sky"], factor
    )
    return flux, err


def _enclosed(r, fwhm=FWHM):
    sig = fwhm / 2.3548
    return 1.0 - np.exp(-(r**2) / (2 * sig**2))


def test_aperture_flux_errors_source_and_background_parts():
    # Source-only part of the map error stays; background part is scaled.
    a, s, n = 100.0, 10.0, 400.0
    total = np.sqrt(5000.0 + a * s**2)
    out = aperture_flux_errors(total, s, a, n, noise_factor=2.0)
    expected = np.sqrt(5000.0 + 4.0 * (a * s**2 + MEDIAN_ERROR_FACTOR**2 * a**2 * s**2 / n))
    assert out == pytest.approx(expected)


def _pulls(with_neighbour: bool, n_trials: int = 500) -> np.ndarray:
    rng = np.random.default_rng(1)
    flux_true = np.array([2.0e4, 5.0e3, 1.5e3])
    xs = np.array([50.0, 100.0, 150.0])
    pulls = []
    for _ in range(n_trials):
        stars = [(x, 100.0, f) for x, f in zip(xs, flux_true, strict=True)]
        if with_neighbour:
            # 8x brighter neighbour at 3 FWHM, inside the annulus of the middle star
            stars.append((100.0 + 12.0, 100.0, 4.0e4))
        detected = np.array([[x, y] for x, y, _f in stars])
        data, sigma = _frame(stars, rng)
        flux, err = _measure(
            data, sigma, np.column_stack([xs, np.full(3, 100.0)]), detected=detected
        )
        pulls.append((flux - flux_true * _enclosed(R_AP)) / err)
    return np.array(pulls)


def test_aperture_pulls_are_unit_with_neighbours_in_annulus():
    """Errors match the scatter; a neighbour in the annulus does not bias."""
    isolated = _pulls(False)
    crowded = _pulls(True)
    assert np.std(isolated) == pytest.approx(1.0, abs=0.1)
    assert np.std(crowded) == pytest.approx(1.0, abs=0.1)
    # Masked detected sources + clipped median: the neighbour shifts the
    # middle star by < 0.2 σ (the former unclipped annulus mean: about -40 σ).
    shift = np.mean(crowded[:, 1]) - np.mean(isolated[:, 1])
    assert abs(shift) < 0.2


def test_background_noise_white_noise_and_structure():
    rng = np.random.default_rng(2)
    stars = [(40.0 + 30 * i, 40.0 + 25 * (i % 4), 1.0e4) for i in range(5)]
    data, sigma = _frame(stars, rng)
    src = np.array([[x, y] for x, y, _ in stars])
    white = background_noise(data, sigma, src, R_AP, R_IN, R_OUT, min_separation=2.5 * FWHM,
                             n_apertures=300)
    assert white["n"] >= 30
    assert white["factor"] == pytest.approx(1.0, abs=0.15)
    assert abs(white["offset"]) < 0.2 * white["sigma"]
    # Unmodelled structure (correlated on a few pixels) raises the factor.
    from scipy.ndimage import gaussian_filter

    blobs = gaussian_filter(rng.normal(0.0, 60.0, (SIZE, SIZE)), 2.0)
    data2, sigma2 = _frame(stars, rng, extra=blobs)
    struct = background_noise(data2, sigma2, src, R_AP, R_IN, R_OUT, min_separation=2.5 * FWHM,
                              n_apertures=300)
    assert struct["factor"] > 1.3


def _confusion_field(rng, size, n_faint, targets=()):
    """Sky + a power law of faint stars (N(>F) ∝ F^-0.8, 30–3000 e-) at the
    image FWHM, plus ``targets`` (x, y, flux); σ map without the faint stars
    (they are what the map cannot know)."""
    from scipy.ndimage import gaussian_filter

    u = rng.uniform(size=n_faint)
    flux = 30.0 * (1 - u * (1 - 0.01**0.8)) ** (-1 / 0.8)
    xs, ys = rng.uniform(0, size, n_faint), rng.uniform(0, size, n_faint)
    points = np.zeros((size, size))
    np.add.at(points, (ys.astype(int), xs.astype(int)), flux)
    model = SKY + gaussian_filter(points, FWHM / 2.3548)
    for x0, y0, f in targets:
        model += _gaussian(x0, y0, f, size=size)
    data = rng.poisson(model).astype(float) + rng.normal(0.0, READ_NOISE, model.shape) - SKY
    return data, np.sqrt(np.full(model.shape, SKY) + READ_NOISE**2)


def test_confusion_offset_is_the_bias_of_the_typical_star():
    """Unresolved faint stars: the median blank-aperture sum is what the
    median star loses (the annulus holds their mean light, a typical aperture
    less), the noise factor rises above 1."""
    rng = np.random.default_rng(7)
    size, r_ap, r_in, r_out = 400, FWHM, 2.5 * FWHM, 4.0 * FWHM
    grid = np.arange(30.0, size - 30.0, 8 * FWHM)
    targets = [(x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), 3000.0) for x in grid for y in grid]
    data, sigma = _confusion_field(rng, size, 8000, targets)
    xy = np.array([[x, y] for x, y, _ in targets])
    noise = background_noise(data, sigma, xy, r_ap, r_in, r_out, min_separation=2.5 * FWHM,
                             n_apertures=1500)
    assert noise["factor"] > 1.3
    assert noise["offset"] < -0.1 * noise["sigma"]
    # the targets, measured like stars, are short by the offset in the median
    src = source_disk_mask(data.shape, xy[:, 0], xy[:, 1], 2 * FWHM)
    ap = CircularAperture(xy, r_ap)
    sky = annulus_sky(data, sigma, CircularAnnulus(xy, r_in, r_out), source_mask=src)
    net = np.asarray(aperture_photometry(data, ap)["aperture_sum"]) - sky["sky"] * ap.area
    true_in_aperture = 3000.0 * (1 - np.exp(-(r_ap**2) / (2 * (FWHM / 2.3548) ** 2)))
    short = np.median(net - true_in_aperture)
    assert short == pytest.approx(noise["offset"], abs=0.35 * noise["sigma"])


def test_confusion_bias_in_magnitudes():
    flux = np.array([100.0, 1000.0, 0.0, -5.0, 3.0])
    out = confusion_bias(flux, -5.0)
    assert out[0] == pytest.approx(2.5 * np.log10(105 / 100))
    assert out[1] == pytest.approx(2.5 * np.log10(1005 / 1000))
    assert np.isnan(out[2]) and np.isnan(out[3])
    assert out[4] == pytest.approx(2.5 * np.log10(8 / 3))
    assert np.all(confusion_bias(np.array([50.0]), 0.0) == 0.0)


def test_saturated_sources_on_frame_with_sky():
    rng = np.random.default_rng(3)
    data, _sigma = _frame([(50.0, 50.0, 5.0e5), (150.0, 150.0, 2.0e4)], rng)
    raw = data + SKY  # saturation is judged with the sky
    sat_level = 0.8 * float(np.max(raw))
    flags = saturated_sources(raw, [50.0, 150.0], [50.0, 150.0], R_AP, sat_level, fraction=0.9)
    assert list(flags) == [True, False]


def test_aperture_correction_recovers_enclosed_fraction():
    rng = np.random.default_rng(4)
    xs = np.linspace(25.0, 175.0, 6)
    ys = np.tile([40.0, 120.0], 3)
    stars = [(x, y, 3.0e5) for x, y in zip(xs, ys, strict=True)]
    data, sigma = _frame(stars, rng)
    pos = np.column_stack([xs, ys])
    flux, err = _measure(data, sigma, pos)
    value, error, n = aperture_correction(
        data, sigma, xs, ys, flux, err, R_IN, R_IN, R_OUT, isolation_radius=R_OUT + R_AP
    )
    assert n == 6
    assert value == pytest.approx(_enclosed(R_IN) / _enclosed(R_AP), abs=3 * error + 1e-3)


def test_estimate_pixel_error_without_uncert_extension():
    import astropy.units as u

    from ost_photometry.analyze.extraction import estimate_pixel_error

    rng = np.random.default_rng(3)
    data = rng.normal(0.0, 0.8, (200, 200))  # background-subtracted sky, e-/s
    data[100, 100] += 500.0  # star peak
    sigma = estimate_pixel_error(data, u.electron / u.s, exposure_time=20.0)
    assert np.median(sigma) == pytest.approx(0.8, rel=0.05)
    assert sigma[100, 100] == pytest.approx(np.sqrt(0.8**2 + 500.8 / 20.0), rel=0.05)
    sigma_e = estimate_pixel_error(data * 20.0, u.electron, exposure_time=20.0)
    assert sigma_e[100, 100] == pytest.approx(np.sqrt(16.0**2 + 500.8 * 20.0), rel=0.05)
    with pytest.raises(ValueError, match="unit"):
        estimate_pixel_error(data, u.adu, exposure_time=20.0)


def _frame_varying_psf(rng, size=400, n_side=8, flux=4.0e5):
    """Stars on a grid; FWHM grows along y from 3.0 to 4.5 px."""
    coords = np.linspace(30.0, size - 30.0, n_side)
    xs, ys = (a.ravel() for a in np.meshgrid(coords, coords))
    fwhms = 3.0 + 1.5 * ys / size
    yy, xx = np.mgrid[:size, :size]
    model = np.full((size, size), SKY)
    for x0, y0, f in zip(xs, ys, fwhms, strict=True):
        sig = f / 2.3548
        model += flux / (2 * np.pi * sig**2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig**2))
    data = rng.poisson(model).astype(float) + rng.normal(0.0, READ_NOISE, model.shape)
    return data - SKY, np.sqrt(model + READ_NOISE**2), xs, ys, fwhms


def test_aperture_correction_surface_follows_a_psf_that_changes_across_the_field():
    from ost_photometry.analyze.photometry_quality import aperture_correction_surface

    rng = np.random.default_rng(11)
    data, sigma, xs, ys, fwhms = _frame_varying_psf(rng)
    r_ap = 3.75  # 1 FWHM of the mean PSF: the loss depends on the local width
    pos = np.column_stack([xs, ys])
    phot = aperture_photometry(data, CircularAperture(pos, r_ap), error=sigma)
    sky = annulus_sky(data, sigma, CircularAnnulus(pos, R_IN, R_OUT))
    flux = np.asarray(phot["aperture_sum"]) - sky["sky"] * np.pi * r_ap**2
    err = np.asarray(phot["aperture_sum_err"])

    def enclosed(r, f):
        return 1.0 - np.exp(-(r**2) / (2.0 * (f / 2.3548) ** 2))

    truth = 2.5 * np.log10(enclosed(R_IN, fwhms) / enclosed(r_ap, fwhms))
    truth -= np.median(truth)
    assert np.ptp(truth) > 0.1  # 1-FWHM aperture: > 0.1 mag across the field

    out = aperture_correction_surface(data, sigma, xs, ys, flux, err, R_IN, R_IN, R_OUT,
                                      isolation_radius=R_OUT + r_ap)
    assert out["order"] == 2 and out["n"] == xs.size
    assert out["applied"] and out["p_value"] < 1e-6
    assert not out["crowded"] and out["blank_noise_factor"] < 1.5
    assert np.std(out["offset"] - truth) < 0.005
    assert out["rms_after"] < 0.3 * out["rms_before"]
    assert np.all((out["offset_err"] > 0) & (out["offset_err"] < 0.005))

    #   few stars: linear; too few: nothing
    sub = np.arange(0, xs.size, 4)
    #   (crowding check off: the stars not passed would count as blank-aperture light)
    lin = aperture_correction_surface(data, sigma, xs[sub], ys[sub], flux[sub], err[sub],
                                      R_IN, R_IN, R_OUT, check_crowding=False)
    assert lin["order"] == 1 and lin["applied"]
    none = aperture_correction_surface(data, sigma, xs[:5], ys[:5], flux[:5], err[:5],
                                       R_IN, R_IN, R_OUT)
    assert none["order"] == -1 and not np.any(none["offset"])


def test_aperture_correction_surface_ignores_precise_outliers():
    """Two slightly saturated stars in the corners (frames without
    ``SATLEVEL``): their tiny errors made the weighted fit follow them,
    within the clip of the faint stars' scatter; now they are clipped in
    units of their own error and the surface stays flat."""
    from ost_photometry.analyze.photometry_quality import (
        aperture_correction_surface,
        surface_offset,
    )

    rng = np.random.default_rng(21)
    size, fwhm = 400, 3.75
    sig = fwhm / 2.3548
    coords = np.linspace(30.0, size - 30.0, 8)
    xs, ys = (a.ravel() for a in np.meshgrid(coords, coords))
    fluxes = 2.5e4 * rng.uniform(1.0, 4.0, xs.size)
    saturated = [0, 7]
    fluxes[saturated] = 1.0e7
    yy, xx = np.mgrid[:size, :size]
    model = np.full((size, size), SKY)
    for x0, y0, f in zip(xs, ys, fluxes, strict=True):
        model += f / (2 * np.pi * sig**2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig**2))
    data = rng.poisson(model).astype(float) + rng.normal(0.0, READ_NOISE, model.shape)
    data = np.minimum(data, 2.0e5) - SKY  # full well: flat-topped cores
    sigma = np.sqrt(model + READ_NOISE**2)
    pos = np.column_stack([xs, ys])
    phot = aperture_photometry(data, CircularAperture(pos, fwhm), error=sigma)
    sky = annulus_sky(data, sigma, CircularAnnulus(pos, R_IN, R_OUT))
    flux = np.asarray(phot["aperture_sum"]) - sky["sky"] * np.pi * fwhm**2
    err = np.asarray(phot["aperture_sum_err"])

    out = aperture_correction_surface(data, sigma, xs, ys, flux, err, R_IN, R_IN, R_OUT,
                                      isolation_radius=R_OUT + fwhm)
    assert not np.any(out["fit_used"][saturated])
    assert out["fit_q"][saturated].min() > 0.02  # they do deviate
    #   the fitted surface is flat (before: up to 36 mmag at 6 mmag error)
    #   and not significant, so nothing is applied
    fitted, _ = surface_offset(out, xs, ys)
    assert np.ptp(fitted) < 0.015
    assert not out["applied"] and out["p_value"] > 0.01
    assert not np.any(out["offset"]) and not np.any(out["offset_err"])


def test_aperture_correction_surface_is_flat_for_a_constant_psf():
    from ost_photometry.analyze.photometry_quality import aperture_correction_surface

    rng = np.random.default_rng(12)
    coords = np.linspace(25.0, SIZE - 25.0, 6)
    xs, ys = (a.ravel() for a in np.meshgrid(coords, coords))
    data, sigma = _frame([(x, y, 3.0e5) for x, y in zip(xs, ys, strict=True)], rng)
    flux, err = _measure(data, sigma, np.column_stack([xs, ys]))
    out = aperture_correction_surface(data, sigma, xs, ys, flux, err, R_IN, R_IN, R_OUT)
    #   no significant surface: nothing applied
    assert out["order"] >= 1 and not out["applied"] and out["p_value"] > 0.01
    assert not np.any(out["offset"]) and not np.any(out["offset_err"])


def test_aperture_correction_surface_plot(tmp_path):
    from ost_photometry.analyze.photometry_quality import aperture_correction_surface
    from ost_photometry.analyze.plots import plot_aperture_correction_surface

    rng = np.random.default_rng(13)
    data, sigma, xs, ys, _fwhms = _frame_varying_psf(rng)
    pos = np.column_stack([xs, ys])
    phot = aperture_photometry(data, CircularAperture(pos, 3.75), error=sigma)
    sky = annulus_sky(data, sigma, CircularAnnulus(pos, R_IN, R_OUT))
    flux = np.asarray(phot["aperture_sum"]) - sky["sky"] * np.pi * 3.75**2
    out = aperture_correction_surface(data, sigma, xs, ys, flux, np.asarray(phot["aperture_sum_err"]),
                                      R_IN, R_IN, R_OUT)
    assert len(out["fit_q"]) == xs.size and out["fit_used"].sum() == out["n"]
    path = plot_aperture_correction_surface(str(tmp_path), out, "V_0", file_type="png")
    assert path is not None and (tmp_path / "aperture" / "aperture_correction_surface_V_0.png").exists()
    assert plot_aperture_correction_surface(str(tmp_path), {"order": -1}, "V_1") is None
    #   a surface that was fitted but not applied is still shown
    flat = dict(out, applied=False, p_value=0.4)
    assert plot_aperture_correction_surface(str(tmp_path), flat, "V_2", file_type="png") is not None
    crowded = dict(out, applied=False, crowded=True, blank_noise_factor=6.3)
    assert plot_aperture_correction_surface(str(tmp_path), crowded, "V_3", file_type="png") is not None


def test_aperture_correction_surface_not_applied_in_a_crowded_field():
    """The same PSF change plus many unresolved faint stars: the noise of
    blank r_in apertures is several times the map prediction, the surface is
    fitted (shown in the plot) but not applied; without them it is."""
    from scipy.ndimage import gaussian_filter

    from ost_photometry.analyze.photometry_quality import (
        SURFACE_MAX_BLANK_NOISE_FACTOR,
        aperture_correction_surface,
    )

    rng = np.random.default_rng(31)
    data, sigma, xs, ys, _fwhms = _frame_varying_psf(rng)
    size, r_ap = data.shape[0], 3.75
    pos = np.column_stack([xs, ys])

    def run(image):
        phot = aperture_photometry(image, CircularAperture(pos, r_ap), error=sigma)
        sky = annulus_sky(image, sigma, CircularAnnulus(pos, R_IN, R_OUT))
        flux = np.asarray(phot["aperture_sum"]) - sky["sky"] * np.pi * r_ap**2
        return aperture_correction_surface(image, sigma, xs, ys, flux, np.asarray(phot["aperture_sum_err"]),
                                           R_IN, R_IN, R_OUT, isolation_radius=R_OUT + r_ap)

    clean = run(data)
    assert clean["applied"] and not clean["crowded"]
    assert clean["blank_noise_factor"] < 1.5

    n_faint = 12000
    u = rng.uniform(size=n_faint)
    faint = 100.0 * (1 - u * (1 - 0.01**0.8)) ** (-1 / 0.8)
    points = np.zeros(data.shape)
    np.add.at(points, (rng.integers(0, size, n_faint), rng.integers(0, size, n_faint)), faint)
    crowded = run(data + gaussian_filter(points, 3.75 / 2.3548))
    assert crowded["crowded"] and not crowded["applied"]
    assert crowded["blank_noise_factor"] > SURFACE_MAX_BLANK_NOISE_FACTOR
    assert crowded["order"] >= 1 and np.isfinite(crowded["p_value"])
    assert not np.any(crowded["offset"]) and not np.any(crowded["offset_err"])
    #   switched off: the factor is not measured
    unchecked = aperture_correction_surface(data, sigma, xs, ys, np.ones(xs.size) * 1e5,
                                            np.ones(xs.size) * 1e3, R_IN, R_IN, R_OUT,
                                            check_crowding=False)
    assert np.isnan(unchecked["blank_noise_factor"]) and not unchecked["crowded"]
