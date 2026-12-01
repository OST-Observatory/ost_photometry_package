"""Stacks on moving solar system objects (planets, minor planets, comets)."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
import requests
from astropy.io import fits
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from ost_photometry.reduce.registration import moving_object as mo

NY, NX = 120, 160
SCALE = 0.449 / 3600.0
RATE_X = 4.0  # object motion on the frame, px per hour (+x)
T0 = Time("2021-11-09T21:00:00", scale="utc")


def _grid_wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [39.97, 15.12]
    w.wcs.crpix = [NX / 2, NY / 2]
    w.wcs.cd = [[-SCALE, 0.0], [0.0, SCALE]]
    return w


def _blob(x, y, flux, sigma=1.5):
    yy, xx = np.indices((NY, NX))
    return flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def _aligned_frames(tmp_path, hours=(0.0, 1.0, 2.0)):
    """Frames aligned on the stars (same WCS): fixed stars, the object moving +x."""
    w = _grid_wcs()
    stars = _blob(30, 30, 500) + _blob(120, 90, 800)
    names = []
    for i, h in enumerate(hours):
        data = 10.0 + stars + _blob(60 + RATE_X * h, 60, 3000)
        ccd = CCDData(data.astype(np.float32), unit="electron/s", wcs=w,
                      uncertainty=StdDevUncertainty(np.full((NY, NX), 1.0, dtype=np.float32)))
        ccd.meta.update({"IMAGETYP": "Light Frame", "FILTER": "V", "EXPTIME": 0.0,
                         "DATE-OBS": (T0 + h * u.hour).isot})
        name = f"f{i}.fit"
        ccd.write(tmp_path / name, overwrite=True)
        names.append(name)
    return w, names


def _fake_ephemeris(w):
    """RA / Dec of an object moving RATE_X px per hour along +x on ``w``."""
    def positions(name, times, location=None, *, indent=2):
        hours = (times - T0).to_value("hour")
        ra, dec = w.all_pix2world(60 + RATE_X * hours, np.full(len(hours), 60.0), 0)
        return np.asarray(ra), np.asarray(dec)
    return positions


def test_frames_are_shifted_onto_the_object(tmp_path, monkeypatch):
    w, names = _aligned_frames(tmp_path)
    monkeypatch.setattr(mo, "ephemeris_positions", _fake_ephemeris(w))
    written = mo.align_on_moving_object(tmp_path, names, tmp_path / "moved", "Uranus")
    assert sorted(written) == names
    peaks = []
    for name in names:
        ccd = CCDData.read(tmp_path / "moved" / name)
        data = np.nan_to_num(np.asarray(ccd.data, dtype=float))
        data[:, :45] = 0  # ignore the star at (30, 30)
        data[80:, :] = 0  # and the one at (120, 90)
        y, x = np.unravel_index(np.argmax(data), data.shape)
        peaks.append((x, y))
        assert ccd.header[mo.MOVING_OBJECT_KEY] == "Uranus"
        assert ccd.uncertainty is not None and ccd.mask is not None
    #   reference time = mean mid-exposure (1 h): the object at x = 64 in every frame
    assert all(abs(x - 64) <= 1 and y == 60 for x, y in peaks)
    dx = [fits.getheader(tmp_path / "moved" / n)["MOVDX"] for n in names]
    assert dx == pytest.approx([4.0, 0.0, -4.0], abs=0.05)


def test_shift_keeps_flux_and_marks_uncovered_pixels():
    data = _blob(80, 60, 1000) + 5.0
    ccd = CCDData(data, unit="electron/s", uncertainty=StdDevUncertainty(np.ones_like(data)))
    moved = mo.translate_ccd(ccd, 3.5, -2.0)
    assert np.nansum(np.asarray(moved.data) - 5.0) == pytest.approx(np.sum(data - 5.0), rel=1e-3)
    assert moved.mask[:, :3].all() and not moved.mask[60, 80]  # left edge uncovered


def test_no_ephemeris_is_a_warning_not_a_crash(monkeypatch):
    messages = []
    monkeypatch.setattr(mo.terminal_output, "print_to_terminal",
                        lambda text, **kw: messages.append(text))

    def offline(*args, **kwargs):
        raise requests.ConnectionError("Name or service not known")

    monkeypatch.setattr(mo, "_horizons_positions", offline)
    assert mo.ephemeris_positions("C/2023 A3", Time([T0, T0 + 1 * u.hour])) is None
    assert "JPL Horizons" in messages[0] and "star stack is written" in messages[0]


def test_planets_come_from_astropy_without_network(monkeypatch):
    def no_horizons(*args, **kwargs):
        raise AssertionError("planets need no network")

    monkeypatch.setattr(mo, "_horizons_positions", no_horizons)
    ra, dec = mo.ephemeris_positions("Uranus", Time([T0, T0 + 2 * u.hour]))
    rate = np.hypot((ra[1] - ra[0]) * np.cos(np.radians(dec[0])), dec[1] - dec[0]) * 3600 / 2
    assert rate == pytest.approx(6.2, abs=0.3)  # arcsec per hour, near the 2021 opposition
    assert mo.major_body("URANUS") == "uranus" and mo.major_body("NGC 7789") is None


HORIZONS_TEXT = """API VERSION: 1.2
*******************************************************************************
 Date__(UT)__HR:MN, Date_________JDUT, , , R.A._(ICRF), DEC_(ICRF),
*******************************************************************
$$SOE
 2021-Nov-09 21:09, 2459528.381250000, , ,   267.83294,   19.80691,
 2021-Nov-09 21:41, 2459528.403472222, s ,   267.83493,   19.80610,
$$EOE
"""


def test_horizons_table_with_presence_flags():
    """A set solar / lunar flag takes one field instead of two: the columns
    shift (astroquery read RA as text for periodic comets)."""
    jd, ra, dec = mo.parse_horizons_table(HORIZONS_TEXT)
    assert list(jd) == [2459528.38125, 2459528.403472222]
    assert list(ra) == [267.83294, 267.83493] and list(dec) == [19.80691, 19.80610]
    with pytest.raises(ValueError, match="No matches found"):
        mo.parse_horizons_table("API VERSION: 1.2\n No matches found.\n")


def test_site_from_the_header():
    header = fits.Header({"SITELAT": "+51 30 00", "SITELONG": "+10 00 00", "SITEELEV": 100.0})
    site = mo.site_location(header)
    assert site.lat.deg == pytest.approx(51.5) and site.lon.deg == pytest.approx(10.0)
    assert mo.site_location(fits.Header()) is mo.OST_LOCATION


def test_archive_pipeline_stacks_on_the_object(tmp_path, monkeypatch):
    from ost_photometry.reduce.workflow.combine import (
        StackSettings,
        moving_object_for,
        stack_on_moving_object,
    )

    settings = StackSettings(stack_weighting="none", moving_objects={"Ceres-field": "1"})
    assert moving_object_for("Uranus", settings) == "Uranus"
    assert moving_object_for("ceres field", settings) == "1"
    assert moving_object_for("NGC 7789", settings) is None

    w, names = _aligned_frames(tmp_path)
    monkeypatch.setattr(mo, "ephemeris_positions", _fake_ephemeris(w))
    table = Table({"file": names, "filter": ["V"] * 3, "camera": ["qhy600m"] * 3,
                   "rejected": [False] * 3, "aligned": [True] * 3, "stack_weight": [1.0] * 3,
                   "fwhm_px": [3.0] * 3, "exptime": [0.0] * 3})
    rows = stack_on_moving_object(table, tmp_path, tmp_path / "stack", name="Uranus",
                                  target_id="T01", settings=settings, log=lambda *_: None)
    assert len(rows) == 1 and rows[0]["target_name"] == "Uranus (on Uranus)"
    stack = CCDData.read(rows[0]["path"])
    assert "on_object" in rows[0]["path"] and stack.header[mo.MOVING_OBJECT_KEY] == "Uranus"
    data = np.nan_to_num(np.asarray(stack.data, dtype=float))
    #   sharp object: the stack peak is as high as in a single frame
    assert data[60, 64] == pytest.approx(10.0 + 3000.0, rel=0.05)

    monkeypatch.setattr(mo, "ephemeris_positions", lambda *a, **k: None)
    assert stack_on_moving_object(table, tmp_path, tmp_path / "stack2", name="Uranus",
                                  target_id="T01", settings=settings, log=lambda *_: None) == []
