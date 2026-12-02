"""Stacks on moving solar system objects (planets, minor planets, comets)."""

from __future__ import annotations

from pathlib import Path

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
    #   track: the object at x = 64 (FITS 65) at the reference time, 60 .. 68 over the run
    track = mo.object_track([tmp_path / "moved" / n for n in names])
    assert track["MOVPX"][0] == pytest.approx(65.0, abs=0.05)
    assert track["MOVPY"][0] == pytest.approx(61.0, abs=0.05)
    assert (track["MOVX1"][0], track["MOVX2"][0]) == pytest.approx((61.0, 69.0), abs=0.05)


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


def test_planets_from_horizons_with_an_offline_fallback(monkeypatch):
    messages = []
    monkeypatch.setattr(mo.terminal_output, "print_to_terminal",
                        lambda text, **kw: messages.append(text))
    asked = []

    def horizons(designation, times, location):
        asked.append(designation)
        return np.zeros(len(times)), np.zeros(len(times))

    monkeypatch.setattr(mo, "_horizons_positions", horizons)
    mo.ephemeris_positions("Uranus", Time([T0, T0 + 2 * u.hour]))
    assert asked == ["799"] and not messages  # the planet, not the system barycentre

    def offline(*args, **kwargs):
        raise requests.ConnectionError("Name or service not known")

    monkeypatch.setattr(mo, "_horizons_positions", offline)
    ra, dec = mo.ephemeris_positions("Uranus", Time([T0, T0 + 2 * u.hour]))
    assert "from astropy" in messages[0]
    rate = np.hypot((ra[1] - ra[0]) * np.cos(np.radians(dec[0])), dec[1] - dec[0]) * 3600 / 2
    assert rate == pytest.approx(6.2, abs=0.3)  # arcsec per hour, near the 2021 opposition
    #   astrometric like the star catalogues (Horizons 799: 39.96585, 15.11605),
    #   not GCRS with its 20" of aberration
    t = Time([2459528.41003], format="jd", scale="utc")
    ra, dec = mo.ephemeris_positions("Uranus", t)
    offset = np.hypot((ra[0] - 39.96585) * np.cos(np.radians(15.116)), dec[0] - 15.11605) * 3600
    assert offset < 8.0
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
    #   the track, not the shift of the first frame
    assert "MOVDX" not in stack.header and stack.header["MOVX1"] == pytest.approx(61.0, abs=0.05)
    #   no star stack in tmp_path / "stack": no composite
    assert not (tmp_path / "stack" / "composite").exists()

    monkeypatch.setattr(mo, "ephemeris_positions", lambda *a, **k: None)
    assert stack_on_moving_object(table, tmp_path, tmp_path / "stack2", name="Uranus",
                                  target_id="T01", settings=settings, log=lambda *_: None) == []


def _scene(moon=(40.0, 80.0)):
    """Star and object stack of a field with three stars and an object with a
    moon moving RATE_X * 4 px per hour along +x over -1 .. +1 h."""
    hours = np.linspace(-1.0, 1.0, 21)
    rate = 4 * RATE_X
    stars = _blob(30, 30, 500) + _blob(120, 90, 800) + _blob(100, 40, 600)
    on_stars = np.zeros((NY, NX))
    on_object = np.zeros((NY, NX))
    for h in hours:
        on_stars += _blob(60 + rate * h, 60, 3000) + _blob(moon[0] + rate * h, moon[1], 400)
        on_object += (_blob(30 - rate * h, 30, 500) + _blob(120 - rate * h, 90, 800)
                      + _blob(100 - rate * h, 40, 600))
    n = len(hours)
    rng = np.random.default_rng(1)
    star_stack = 10.0 + stars + on_stars / n + rng.normal(0, 1.0, (NY, NX))
    object_stack = 15.0 + on_object / n + _blob(60, 60, 3000) + _blob(*moon, 400) \
        + rng.normal(0, 1.0, (NY, NX))
    track = (60.0, 60.0, 60.0 + rate * hours[0], 60.0, 60.0 + rate * hours[-1], 60.0)
    return star_stack, object_stack, track


def _write_stack(path, data, track=None):
    ccd = CCDData(data.astype(np.float32), unit="electron/s", wcs=_grid_wcs(),
                  uncertainty=StdDevUncertainty(np.ones((NY, NX), dtype=np.float32)))
    ccd.meta.update({"FILTER": "V", "FWHMMED": 3.5})
    if track is not None:
        ccd.meta[mo.MOVING_OBJECT_KEY] = "Uranus"
        for key, value in zip(mo.TRACK_KEYS, track, strict=True):
            ccd.meta[key] = value + 1.0  # FITS pixels
    ccd.write(path, overwrite=True)
    return path


def test_composite_region_takes_object_and_moon_not_stars():
    star, obj, track = _scene()
    region, n_sources = mo.composite_region(star, obj, track, 3.5)
    assert n_sources == 2  # object and moon
    #   predicted 8 px off (offline ephemeris): the object is found nearby
    off = [v + (8.0 if i % 2 == 0 else -3.0) for i, v in enumerate(track)]
    assert np.array_equal(mo.composite_region(star, obj, off, 3.5)[0], region)
    #   the object, its trail in the star stack (x 44 .. 76) and the moon's
    assert region[60, 60] and region[60, 45] and region[60, 75] and region[80, 40]
    assert region[80, 25] and region[80, 55]
    #   the stars stay sharp from the star stack
    assert not region[30, 30] and not region[90, 120] and not region[40, 100]


def test_composite_stack(tmp_path):
    star, obj, track = _scene()
    star_path = _write_stack(tmp_path / "star.fit", star)
    object_path = _write_stack(tmp_path / "object.fit", obj, track)
    out = mo.composite_stack(star_path, object_path, tmp_path / "composite" / "c.fit")
    composite = CCDData.read(out)
    data = np.asarray(composite.data, dtype=float)
    header = composite.header
    assert header[mo.COMPOSITE_KEY] and header[mo.MOVING_OBJECT_KEY] == "Uranus"
    assert header["COMPOFF"] == pytest.approx(5.0, abs=0.5)  # sky of the object stack
    #   sharp object and moon, sky level of the star stack
    assert data[60, 60] == pytest.approx(10.0 + 3000.0, rel=0.01)
    assert data[80, 40] == pytest.approx(10.0 + 400.0, rel=0.03)
    #   no trail left: at the trail ends only sky
    assert abs(data[60, 46] - 10.0) < 5.0 and abs(data[60, 74] - 10.0) < 5.0
    #   the stars from the star stack (the one at (100, 40) in the feathered seam)
    for x, y in ((30, 30), (120, 90), (100, 40)):
        assert data[y, x] == pytest.approx(star[y, x], rel=0.01)
    assert composite.uncertainty is not None and composite.wcs.has_celestial


def test_composite_needs_the_track(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(mo.terminal_output, "print_to_terminal",
                        lambda text, **kw: messages.append(text))
    star, obj, _track = _scene()
    star_path = _write_stack(tmp_path / "star.fit", star)
    object_path = _write_stack(tmp_path / "object.fit", obj)
    assert mo.composite_stack(star_path, object_path, tmp_path / "c.fit") is None
    assert "stack again" in messages[0] and not (tmp_path / "c.fit").exists()


def test_archive_pipeline_writes_the_composite(tmp_path, monkeypatch):
    from ost_photometry.reduce.workflow.combine import (
        StackSettings,
        stack_aligned_frames,
        stack_on_moving_object,
    )

    w, names = _aligned_frames(tmp_path)
    monkeypatch.setattr(mo, "ephemeris_positions", _fake_ephemeris(w))
    table = Table({"file": names, "filter": ["V"] * 3, "camera": ["qhy600m"] * 3,
                   "rejected": [False] * 3, "aligned": [True] * 3, "stack_weight": [1.0] * 3,
                   "fwhm_px": [3.0] * 3, "exptime": [0.0] * 3})
    settings = StackSettings(stack_weighting="none")
    quiet = {"name": "Uranus", "target_id": "T01", "settings": settings, "log": lambda *_: None}
    stars = stack_aligned_frames(table, tmp_path, tmp_path / "stack", **quiet)
    rows = stack_on_moving_object(table, tmp_path, tmp_path / "stack", **quiet)
    assert [r["target_name"] for r in rows] == ["Uranus (on Uranus)",
                                                "Uranus (composite on Uranus)"]
    composite = Path(rows[1]["path"])
    assert composite.relative_to(tmp_path / "stack") == Path("composite") / Path(
        stars[0]["path"]).relative_to(tmp_path / "stack")
    data = np.asarray(CCDData.read(composite).data, dtype=float)
    assert data[60, 64] == pytest.approx(10.0 + 3000.0, rel=0.05)  # sharp object
    assert data[30, 30] == pytest.approx(10.0 + 500.0, rel=0.05)  # sharp star

    off = StackSettings(stack_weighting="none", moving_object_composite=False)
    rows = stack_on_moving_object(table, tmp_path, tmp_path / "stack2",
                                  **{**quiet, "settings": off})
    assert len(rows) == 1


def test_reduce_main_composites(tmp_path):
    from types import SimpleNamespace

    from ost_photometry.reduce.workflow.main import _aligned_grid_wcs, _composite_moving_object

    star, obj, track = _scene()
    _write_stack(tmp_path / "combined_filter_V.fit", star)
    (tmp_path / "on_object").mkdir()
    _write_stack(tmp_path / "on_object" / "combined_filter_V.fit", obj, track)
    _write_stack(tmp_path / "on_object" / "combined_filter_B.fit", obj, track)  # no star stack
    _composite_moving_object(tmp_path, SimpleNamespace(moving_object="Uranus"))
    assert [p.name for p in (tmp_path / "composite").iterdir()] == ["combined_filter_V.fit"]
    #   the grid WCS from an aligned frame that has one (no plate solving)
    assert _aligned_grid_wcs(tmp_path, ["combined_filter_V.fit"], None).has_celestial


def test_displaced_stars_and_edge_artefacts_are_not_comoving():
    """The frames of one filter need not be centred on the reference time:
    a fixed star is then displaced in that filter's object stack (compact,
    not only trailed). Edges of the object stack have fewer frames."""
    star, obj, track = _scene()
    #   the star at (100, 40) shows up 10 px further on (along the track) in
    #   the object stack, as a compact source
    obj = obj + _blob(110, 40, 600)
    star_only = star + _blob(130, 70, 0.0)
    #   an artefact at the lower edge of the object stack
    obj = obj + _blob(80, 2, 200)
    region, n_sources = mo.composite_region(star_only, obj, track, 3.5)
    assert n_sources == 2  # object and moon only
    assert not region[40, 110] and not region[2, 80]
