"""Forced photometry of objects of interest the finder does not detect."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.table import Table
from astropy.wcs import WCS

FWHM, BETA, EXPTIME, SKY = 4.0, 3.0, 60.0, 20.0
SHAPE = (300, 300)


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [282.0, 12.0]
    w.wcs.crpix = [150.0, 150.0]
    w.wcs.cdelt = [-3e-4, 3e-4]
    return w


def _sky(x, y) -> SkyCoord:
    """Sky position of 0-based pixel (x, y)."""
    return _wcs().pixel_to_world(x, y)


def _moffat(xx, yy, x0, y0, flux):
    alpha = FWHM / (2 * np.sqrt(2 ** (1 / BETA) - 1))
    return flux * (BETA - 1) / (np.pi * alpha**2) * (1 + ((xx - x0) ** 2 + (yy - y0) ** 2) / alpha**2) ** (-BETA)


def _scene(seed=3, faint_flux=150.0):
    """Bright stars on a grid plus a faint star at (152.3, 147.6) that the
    finder list leaves out; (60.4, 240.2) is empty sky."""
    rng = np.random.default_rng(seed)
    stars = [(x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), 10 ** rng.uniform(3.3, 4.3))
             for y in range(40, 280, 60) for x in range(40, 280, 60)]
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    model = np.zeros(SHAPE)
    for x, y, f in stars:
        model += _moffat(xx, yy, x, y, f)
    model += _moffat(xx, yy, 152.3, 147.6, faint_flux)
    data = rng.poisson((model + SKY) * EXPTIME) / EXPTIME - SKY
    sigma = np.sqrt((model + SKY) * EXPTIME + 25.0) / EXPTIME
    positions = Table({"x_centroid": [s[0] for s in stars], "y_centroid": [s[1] for s in stars],
                       "flux": [s[2] for s in stars]})
    return data, sigma, positions, stars


def _image(tmp_path, data, sigma, positions):
    ccd = CCDData(data, unit="electron/s", uncertainty=StdDevUncertainty(sigma), meta={"EXPTIME": EXPTIME})
    return SimpleNamespace(
        out_path=tmp_path, read_image=lambda: ccd, get_data=lambda: data, image_id=0, filter_="V",
        fwhm=FWHM, pixel_scale=1.0, wcs=_wcs(), positions=positions,
    )


def test_only_undetected_objects_inside_the_frame_are_forced(tmp_path):
    from ost_photometry.analyze.extraction import add_forced_positions, forced_pixel_positions

    data, sigma, positions, stars = _scene()
    image = _image(tmp_path, data, sigma, positions)
    detected = _sky(stars[0][0] + 0.8, stars[0][1])  # within 1 FWHM of a detection
    coords = SkyCoord([detected, _sky(152.3, 147.6), _sky(-50.0, 20.0)])
    xy = forced_pixel_positions(image, coords)
    np.testing.assert_allclose(xy, [[152.3, 147.6]], atol=1e-6)
    assert add_forced_positions(image, coords) == 1
    forced = np.asarray(image.positions["forced"], dtype=bool)
    assert forced.sum() == 1 and forced[-1] and len(image.positions) == len(stars) + 1
    # no WCS or no coordinates: nothing forced
    assert len(forced_pixel_positions(SimpleNamespace(wcs=None), coords)) == 0
    assert add_forced_positions(image, None) == 0


@pytest.mark.parametrize("method", ["APER", "PSF"])
def test_forced_flux_of_a_faint_star_and_of_empty_sky(tmp_path, method):
    pytest.importorskip("photutils")
    from photutils.psf import MoffatPSF

    from ost_photometry.analyze.extraction import (
        add_forced_positions,
        extraction_aperture,
        extraction_epsf,
    )

    faint = 150.0
    data, sigma, positions, stars = _scene(faint_flux=faint)
    image = _image(tmp_path, data, sigma, positions)
    assert add_forced_positions(image, SkyCoord([_sky(152.3, 147.6), _sky(60.4, 240.2)])) == 2
    alpha = FWHM / (2 * np.sqrt(2 ** (1 / BETA) - 1))
    if method == "APER":
        extraction_aperture(image, 1.5 * FWHM, 2.5 * FWHM, 4.0 * FWHM, radii_unit="pixel")
        ee = 1 - (1 + (1.5 * FWHM / alpha) ** 2) ** (1 - BETA)
    else:
        image.epsf = MoffatPSF(alpha=alpha, beta=BETA)
        extraction_epsf(image, background_rms=np.sqrt(SKY / EXPTIME), size_extraction_region=17)
        ee = 1.0
    res = image.photometry
    forced = np.asarray(res["forced"], dtype=bool)
    assert forced.sum() == 2 and (~forced).sum() == len(stars)
    x = np.asarray(res["x_fit"], float)[forced]
    y = np.asarray(res["y_fit"], float)[forced]
    np.testing.assert_allclose(np.column_stack([x, y]), [[152.3, 147.6], [60.4, 240.2]], atol=1e-6)
    flux = np.asarray(res["flux_fit"], float)[forced]
    err = np.asarray(res["flux_err"], float)[forced]
    assert np.all(err > 0)
    assert abs(flux[0] - faint * ee) < 4 * err[0]  # the faint star at its position
    assert abs(flux[1]) < 4 * err[1]  # empty sky: zero within the errors
    # the bright stars are not disturbed by the forced rows
    bright = np.asarray(res["flux_fit"], float)[~forced]
    true = np.array([s[2] for s in stars]) * ee
    order = np.lexsort((np.asarray(res["x_fit"], float)[~forced], np.asarray(res["y_fit"], float)[~forced]))
    true_order = np.lexsort((np.array([s[0] for s in stars]), np.array([s[1] for s in stars])))
    assert np.median(np.abs(bright[order] / true[true_order] - 1)) < 0.02


def test_forced_column_reaches_the_light_curve_observables():
    from ost_photometry.analyze.pipeline.bridge import PER_FILTER_QC_COLUMNS
    from ost_photometry.analyze.post_processing.light_curve import (
        OBSERVABLE_COLUMNS,
        observables_from_photometry_tables,
    )

    assert "forced" in PER_FILTER_QC_COLUMNS and OBSERVABLE_COLUMNS["forced"] == "forced"
    tables = [Table({"id": [1, 2], "forced": [False, False]}), Table({"id": [1, 2], "forced": [True, False]})]
    obs = observables_from_photometry_tables(tables, np.array([1, 2]))
    np.testing.assert_array_equal(obs["forced"], [[0.0, 0.0], [1.0, 0.0]])


def test_forced_points_are_drawn_open_with_a_legend(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    from ost_photometry.analyze.plots import lightcurves as plots

    n = 40
    jd = 2460575.3 + np.arange(n) * 0.003
    dmag = np.where((np.arange(n) > 15) & (np.arange(n) < 22), 2.0, 0.0)
    tbl = Table({
        "id": np.zeros(n, int), "filter": np.full(n, "Clear"), "jd": jd, "bjd_tdb": jd,
        "mag": dmag + 16.0, "mag_err": np.full(n, 0.01), "quantity": np.full(n, "magnitude"),
        "flag_outlier": np.zeros(n, bool), "night_id": np.zeros(n, int),
        "forced": np.where(dmag > 1, 1.0, 0.0),
    })
    assert plots._forced_points(tbl).sum() == 6
    labels = []
    original = plots._legend_if_labelled

    def spy(ax):
        labels.extend(ax.get_legend_handles_labels()[1])
        original(ax)

    monkeypatch.setattr(plots, "_legend_if_labelled", spy)
    path = plots.light_curve_jd_from_table(tbl, str(tmp_path), name_object="HW Vir", filter_="Clear")
    assert path.is_file() and "not detected: measured at its position" in labels
    folded = plots.light_curve_fold_from_table(
        tbl, str(tmp_path), transit_time="2460575.36", period=0.1068, name_object="HW Vir",
        filter_="Clear", phase_cycles=2)
    assert folded.is_file()
