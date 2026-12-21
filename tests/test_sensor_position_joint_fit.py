"""Sensor position from the alignment mapping, and the joint residual fit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from ost_photometry.analyze.extraction import _attach_image_observables
from ost_photometry.analyze.plots.lightcurve_residuals import (
    plot_residuals_vs_observables,
    write_residual_joint_fits,
)
from ost_photometry.analyze.post_processing.light_curve import observables_from_photometry_tables
from ost_photometry.analyze.post_processing.residual_observables import (
    ObservableResiduals,
    joint_fit,
    observable_columns,
    observable_residuals,
    observable_trend,
)
from ost_photometry.core.alignment_header import (
    ALIGN_MATRIX_KEYWORDS,
    alignment_matrix,
    clear_alignment_matrix,
    sensor_positions,
    set_alignment_matrix,
    shift_alignment_matrix,
)
from ost_photometry.reduce.registration.wcs_align import affine_on_reference
from test_registration_backends import NX, NY, _align, _field, _frames, _stars, _write  # noqa: E402

# --- header mapping ---------------------------------------------------------

def test_matrix_round_trip_shift_and_inverse():
    header = fits.Header()
    theta = 0.3
    m = [[np.cos(theta), -np.sin(theta), 12.0], [np.sin(theta), np.cos(theta), -7.0], [0, 0, 1]]
    set_alignment_matrix(header, m)
    np.testing.assert_allclose(alignment_matrix(header), m, atol=1e-8)
    x, y = np.array([10.0, 200.0]), np.array([30.0, 5.0])
    aligned = np.asarray(m) @ np.vstack([x, y, np.ones(2)])
    xs, ys = sensor_positions(header, aligned[0], aligned[1])
    np.testing.assert_allclose(xs, x, atol=1e-6)
    np.testing.assert_allclose(ys, y, atol=1e-6)
    # crop: the aligned grid starts at (5, 3) of the old one
    shift_alignment_matrix(header, 5, 3)
    xs, ys = sensor_positions(header, aligned[0] - 5, aligned[1] - 3)
    np.testing.assert_allclose(xs, x, atol=1e-6)
    clear_alignment_matrix(header)
    assert alignment_matrix(header) is None
    assert np.isnan(sensor_positions(header, [1.0], [2.0])[0]).all()
    # plain dict meta keeps (value, comment) until written
    meta = {}
    set_alignment_matrix(meta, m)
    np.testing.assert_allclose(alignment_matrix(meta), m, atol=1e-8)
    set_alignment_matrix(meta, None)
    assert not set(ALIGN_MATRIX_KEYWORDS) & set(meta)


@pytest.mark.parametrize("method", ["skimage", "aa", "aa_true"])
@pytest.mark.parametrize("crop", [False, True])
def test_aligned_frames_give_back_the_sensor_position(tmp_path, method, crop):
    names = _frames(tmp_path)
    result, out, _ = _align(tmp_path, names, method, crop_to_common_coverage=crop)
    assert result.n_aligned == 3
    ys, xs, fluxes = _stars()
    k = int(np.argmax(fluxes))
    header = fits.getheader(out / "f1.fit")
    y0, x0 = (int(v.split(":")[0]) for v in header["CROPCOV"].split(",")) if crop else (0, 0)
    # the star sits at the reference position on the aligned grid and was
    # 4 rows down, 6 columns left on the sensor of frame 1
    sx, sy = sensor_positions(header, [xs[k] - x0], [ys[k] - y0])
    assert sx[0] == pytest.approx(xs[k] - 6.0, abs=0.1)
    assert sy[0] == pytest.approx(ys[k] + 4.0, abs=0.1)


def test_pier_flip_is_part_of_the_mapping(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    names = [_write(src / "f0.fit", _field(noise_seed=0)), _write(src / "f1.fit", np.flip(_field(noise_seed=1)))]
    for name, side in zip(names, ("EAST", "WEST"), strict=True):
        with fits.open(name, mode="update") as hdul:
            hdul[0].header["PIERSIDE"] = side
    result, out, _ = _align(tmp_path, names, "skimage")
    assert result.n_aligned == 2
    sx, sy = sensor_positions(fits.getheader(out / "f1.fit"), [40.0], [30.0])
    assert sx[0] == pytest.approx(NX - 1 - 40.0, abs=0.5)
    assert sy[0] == pytest.approx(NY - 1 - 30.0, abs=0.5)


def test_affine_fit_of_the_wcs_mapping():
    def wcs(crpix, angle):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [290.0, 54.8]
        w.wcs.crpix = crpix
        c, s = np.cos(angle), np.sin(angle)
        w.wcs.cd = 2e-4 * np.array([[-c, s], [s, c]])
        return w

    src, dst = wcs([110.0, 80.0], 0.02), wcs([100.0, 90.0], 0.0)
    m = np.asarray(affine_on_reference(src, (160, 220), dst))
    for x, y in [(0.0, 0.0), (219.0, 159.0), (50.0, 120.0)]:
        x1, y1 = dst.world_to_pixel(src.pixel_to_world(x, y))
        np.testing.assert_allclose(m @ [x, y, 1.0], [float(x1), float(y1), 1.0], atol=0.02)


def test_extraction_writes_the_sensor_position():
    header = fits.Header()
    set_alignment_matrix(header, [[1, 0, 6.0], [0, 1, -4.0], [0, 0, 1]])
    phot = Table({"id": [0, 1], "x_fit": [16.0, 56.0], "y_fit": [16.0, 26.0]})
    image = SimpleNamespace(photometry=phot, fwhm=3.0, get_header=lambda: header)
    _attach_image_observables(image, 100.0)
    np.testing.assert_allclose(image.photometry["x_sensor"], [10.0, 50.0])
    np.testing.assert_allclose(image.photometry["y_sensor"], [20.0, 30.0])
    # without a mapping (old runs): NaN
    image = SimpleNamespace(photometry=Table({"id": [0], "x_fit": [1.0], "y_fit": [1.0]}),
                            fwhm=3.0, get_header=lambda: fits.Header())
    _attach_image_observables(image, 100.0)
    assert np.isnan(image.photometry["x_sensor"][0])
    tables = [Table({"id": [3], "x_sensor": [7.5], "y_sensor": [8.5]})]
    obs = observables_from_photometry_tables(tables, np.array([3]))
    assert obs["x_sensor"][0, 0] == 7.5 and obs["y_sensor"][0, 0] == 8.5


# --- joint fit --------------------------------------------------------------

def _night(n: int = 120, *, seed: int = 2, fwhm_effect: float = 0.004) -> Table:
    """One night: FWHM follows the airmass (r ~ 0.8); only FWHM acts."""
    rng = np.random.default_rng(seed)
    jd = 2459000.3 + np.linspace(0.0, 0.3, n)
    airmass = 1.1 + 1.5 * (jd - jd[0])
    fwhm = 3.0 + 4.0 * (airmass - 1.1) + rng.normal(0.0, 0.25, n)
    fwhm_z = (fwhm - fwhm.mean()) / fwhm.std(ddof=1)
    dmag = fwhm_effect * fwhm_z + rng.normal(0.0, 0.0015, n)
    return Table({
        "id": np.zeros(n, dtype=int), "filter": np.full(n, "V"), "jd": jd, "bjd_tdb": jd,
        "night_id": np.zeros(n, dtype=int), "airmass": airmass, "fwhm": fwhm,
        "sky": rng.uniform(300.0, 400.0, n), "x": np.full(n, 50.0), "y": np.full(n, 50.0),
        "x_sensor": 1000.0 + rng.normal(0.0, 1.0, n), "y_sensor": 800.0 + rng.normal(0.0, 1.0, n),
        "dmag": dmag, "dmag_err": np.full(n, 0.0015),
        "flag_outlier": np.zeros(n, dtype=bool), "flag_epoch": np.zeros(n, dtype=bool),
    })


def test_sensor_position_replaces_the_grid_position_when_known():
    tbl = _night()
    assert list(observable_columns(tbl)) == ["airmass", "fwhm", "sky", "x_sensor", "y_sensor"]
    tbl["x_sensor"] = np.nan
    tbl["y_sensor"] = np.nan
    assert list(observable_columns(tbl)) == ["airmass", "fwhm", "sky", "x", "y"]


def test_joint_fit_puts_the_trend_on_the_acting_observable():
    tbl = _night()
    res = observable_residuals(tbl)
    # one slope per panel: airmass looks significant through the FWHM
    assert observable_trend(tbl["airmass"], res.residual, res.used).p_value < 1e-6
    fit = joint_fit(tbl, res)
    terms = {t.name: t for t in fit.terms}
    assert set(terms) == {"airmass", "fwhm", "sky", "x_sensor", "y_sensor", "time_in_night"}
    # airmass and time in the night are the same in one night: not separable
    assert not terms["airmass"].separable and not terms["time_in_night"].separable
    assert terms["fwhm"].separable and terms["fwhm"].significant
    assert 1e3 * terms["fwhm"].coefficient_std == pytest.approx(4.0, abs=1.0)
    for name in ("sky", "x_sensor", "y_sensor"):
        assert not terms[name].significant
    assert fit.rms_after < 0.6 * fit.rms_before
    assert fit.chi2_reduced == pytest.approx(1.0, abs=0.35)


def test_joint_fit_drops_missing_and_constant_observables():
    tbl = _night()
    tbl["sky"] = np.nan
    tbl["x_sensor"] = np.nan
    tbl["y_sensor"] = np.nan  # back to grid x / y, which are constant here
    fit = joint_fit(tbl, observable_residuals(tbl))
    assert {t.name for t in fit.terms} == {"airmass", "fwhm", "time_in_night"}
    assert set(fit.dropped) == {"sky", "x", "y"}
    few = _night(n=8)
    assert joint_fit(few, observable_residuals(few)) is None  # 8 points, 6 terms
    empty = ObservableResiduals(residual=np.full(len(tbl), np.nan), error=np.ones(len(tbl)),
                                used=np.zeros(len(tbl), dtype=bool), kind="differential")
    assert joint_fit(tbl, empty) is None


def test_sheet_and_joint_fit_table_are_written(tmp_path):
    ooi = _night()
    check = _night(seed=7, fwhm_effect=0.0)
    check["id"] = 1
    from astropy.table import vstack

    lc = vstack([ooi, check])
    lc["mag_inst"] = -10.0
    lc["is_ensemble"] = False
    paths = plot_residuals_vs_observables(lc, str(tmp_path), filter_="V", ooi_ids=[(0, "star")], file_type="png")
    assert len(paths) == 1 and paths[0].is_file()
    lines = write_residual_joint_fits(lc, str(tmp_path), filter_="V", ooi_ids=[(0, "star")])
    assert [label for label, _ in lines] == ["star (V)", "star check star 1 (V)"]
    assert "fwhm" in lines[0][1] and "not separable" in lines[0][1]
    table = Table.read(Path(paths[0]).parent / "residuals_joint_fit_star_V.ecsv")
    assert set(table["role"]) == {"ooi", "check"}
    row = table[(table["role"] == "ooi") & (table["observable"] == "fwhm")][0]
    assert row["significant"] and row["separable"]
    check_rows = table[table["role"] == "check"]
    assert not np.any(check_rows["significant"] & check_rows["separable"])


# --- pier side ----------------------------------------------------------------

def test_pier_flip_from_the_mapping():
    from ost_photometry.core.alignment_header import pier_flipped

    header = fits.Header()
    assert np.isnan(pier_flipped(header))
    set_alignment_matrix(header, [[1, 0, 3.0], [0, 1, -2.0], [0, 0, 1]])
    assert pier_flipped(header) == 0.0
    set_alignment_matrix(header, [[-1, 0, 3191.0], [0, -1, 2128.0], [0, 0, 1]])
    assert pier_flipped(header) == 1.0
    image = SimpleNamespace(photometry=Table({"id": [0], "x_fit": [10.0], "y_fit": [20.0]}),
                            fwhm=3.0, get_header=lambda: header)
    _attach_image_observables(image, 100.0)
    assert image.photometry["pier_flip"][0] == 1.0
    assert image.photometry["x_sensor"][0] == pytest.approx(3181.0)


def _flip_night(step: float = 0.005, n: int = 120, seed: int = 11) -> Table:
    """Meridian flip after half of the night; a flat-field step between the sides."""
    tbl = _night(n=n, seed=seed, fwhm_effect=0.0)
    rng = np.random.default_rng(seed)
    flip = (np.arange(n) >= n // 2).astype(float)
    drift = np.linspace(0.0, 30.0, n)  # tracking drift in px
    tbl["pier_flip"] = flip
    tbl["x_sensor"] = np.where(flip == 1, 3191.0 - 1000.0, 1000.0) + drift
    tbl["y_sensor"] = np.where(flip == 1, 2128.0 - 800.0, 800.0) - 0.5 * drift
    tbl["dmag"] = step * flip + rng.normal(0.0, 0.0015, n)
    return tbl


def test_joint_fit_finds_the_pier_side_step():
    tbl = _flip_night()
    fit = joint_fit(tbl, observable_residuals(tbl))
    terms = {t.name: t for t in fit.terms}
    assert "pier_flip" in terms
    assert "x_sensor" not in terms and "y_sensor" not in terms
    assert {"x_sensor", "y_sensor"} <= set(fit.dropped)
    step = terms["pier_flip"]
    assert step.step and step.separable and step.significant
    assert 1e3 * step.coefficient == pytest.approx(5.0, abs=1.5)
    from ost_photometry.analyze.post_processing.residual_observables import joint_fit_summary

    assert "pier-side step +" in joint_fit_summary(fit)
    # one side only: no step term, sensor position as before
    one = _flip_night()[:60]
    terms = {t.name for t in joint_fit(one, observable_residuals(one)).terms}
    assert "pier_flip" not in terms and "x_sensor" in terms


def test_sheet_with_pier_flip(tmp_path):
    lc = _flip_night()
    lc["mag_inst"] = -10.0
    lc["is_ensemble"] = False
    paths = plot_residuals_vs_observables(lc, str(tmp_path), filter_="V", ooi_ids=[(0, "star")], file_type="png")
    assert len(paths) == 1 and paths[0].is_file()
