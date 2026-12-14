"""Colour images from per-filter stacks (ost_photometry.imaging)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.nddata import CCDData
from astropy.table import Table

from ost_photometry.imaging import (
    ColorSettings,
    canonical_filter,
    compose,
    resolve_palette,
    stacks_from_directory,
    stacks_from_summary,
    write_images,
)
from ost_photometry.imaging.background import (
    cosmetic_correction,
    fit_gradient,
    neutralize_background,
    remove_gradient,
    sky_level,
    source_mask,
)
from ost_photometry.imaging.banding import banding_strength, remove_banding, visible_banding
from ost_photometry.imaging.color_calibration import star_white_balance
from ost_photometry.imaging.composite import common_field
from ost_photometry.imaging.stretch import apply_stretch, stretch_parameters

SHAPE = (300, 400)


def _stars(rng, n=30, shape=SHAPE, sigma=1.6, separation=22.0):
    yy, xx = np.indices(shape)
    image = np.zeros(shape)
    positions = []
    for _ in range(20 * n):  # isolated stars, as many as fit (at most n)
        if len(positions) == n:
            break
        x, y = rng.uniform(15, shape[1] - 15), rng.uniform(15, shape[0] - 15)
        if all((x - a) ** 2 + (y - b) ** 2 > separation**2 for a, b in positions):
            positions.append((x, y))
    for x, y in positions:
        image += rng.uniform(200, 2000) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return image


def _frame(stars, factor, sky, rng, noise=1.0):
    return (sky + factor * stars + rng.normal(0, noise, stars.shape)).astype(np.float32)


def _write_stacks(tmp_path, filters, *, factors=None, skies=None, seed=1):
    rng = np.random.default_rng(seed)
    stars = _stars(rng)
    paths = {}
    for i, filt in enumerate(filters):
        factor = (factors or {}).get(filt, 1.0)
        sky = (skies or {}).get(filt, 10.0 + i)
        ccd = CCDData(_frame(stars, factor, sky, rng), unit="electron/s")
        ccd.meta.update({"FILTER": filt, "EXPTIME": 600.0, "FWHMMED": 3.8,
                         "SATLEVEL": 1e9, "OBJECT": "Test"})
        path = tmp_path / f"combined_filter_{filt.replace(' ', '_')}.fit"
        ccd.write(path)
        paths[filt] = str(path)
    return paths


def test_canonical_filters():
    assert canonical_filter("H alpha") == canonical_filter("Halpha") == "Ha"
    assert canonical_filter("O III") == "OIII" and canonical_filter("S II") == "SII"
    assert canonical_filter("Clear") == canonical_filter("C") == "L"
    assert canonical_filter("V") == "V" and canonical_filter("r") == "R"
    assert canonical_filter("Weird") == "Weird"


def test_resolve_palette():
    assert resolve_palette("auto", {"R", "V", "B"}).name == "rgb"
    assert resolve_palette("auto", {"R", "V", "B"}).mix["G"] == {"V": 1.0}
    assert resolve_palette("auto", {"R", "G", "B", "L"}).name == "lrgb"
    sho = resolve_palette("auto", {"SII", "Ha", "OIII"})
    assert sho.name == "sho" and not sho.linked_stretch and not sho.broadband
    assert resolve_palette("auto", {"Ha", "OIII"}).mix["B"] == {"OIII": 1.0}
    custom = resolve_palette("custom", {"Ha", "R", "V", "B"},
                             custom_mix={"R": {"H alpha": 0.8, "R": 0.2}, "G": {"V": 1},
                                         "B": {"B": 1}})
    assert custom.mix["R"] == {"Ha": 0.8, "R": 0.2} and custom.linked_stretch
    with pytest.raises(ValueError, match="No palette"):
        resolve_palette("auto", {"V"})
    with pytest.raises(ValueError, match="needs filter"):
        resolve_palette("sho", {"Ha", "OIII"})


def test_autostretch_maps_the_sky_to_the_target():
    rng = np.random.default_rng(0)
    data = 50.0 + rng.normal(0, 2.0, (300, 300))
    data[100:110, 100:110] += 5000.0
    params = stretch_parameters(data, method="auto", target_background=0.25)
    out = apply_stretch(data, params)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.median(out) == pytest.approx(0.25, abs=0.02)
    ramp = np.linspace(params["black"], params["white"], 50)
    assert np.all(np.diff(apply_stretch(ramp, params)) >= 0)
    for method in ("asinh", "linear"):
        stretched = apply_stretch(data, stretch_parameters(data, method=method))
        assert 0.0 <= stretched.min() and stretched.max() <= 1.0


def test_neutralize_background_and_gradient():
    rng = np.random.default_rng(2)
    stars = _stars(rng)
    yy, xx = np.indices(SHAPE)
    gradient = 0.05 * xx + 0.02 * yy
    red = _frame(stars, 1.0, 30.0, rng) + gradient.astype(np.float32)
    blue = _frame(stars, 1.0, 5.0, rng)
    out, levels = neutralize_background({"R": red, "B": blue})
    assert abs(sky_level(out["R"])[0]) < 0.5 and abs(sky_level(out["B"])[0]) < 0.5
    fixed, model = remove_gradient(red)
    left, right = fixed[:, 10:40], fixed[:, -40:-10]
    assert abs(sky_level(left)[0] - sky_level(right)[0]) < 1.0  # was ~13
    assert model.shape == SHAPE
    with pytest.raises(ValueError, match="method"):
        remove_gradient(red, method="spline")


def _flat_residual_scene(rng):
    """Sky with a bright band along the top border (flat residual), an
    extended object in the middle, stars and noise."""
    yy, xx = np.indices(SHAPE)
    band = 4.0 * np.exp(-((yy - SHAPE[0]) ** 2) / (2 * 60.0**2))
    nebula = 6.0 * np.exp(-((xx - 200) ** 2 + (yy - 150) ** 2) / (2 * 25.0**2))
    data = _frame(_stars(rng), 1.0, 100.0, rng) + (band + nebula).astype(np.float32)
    return data, band, nebula


def test_gradient_touching_the_border_is_sky_not_an_object():
    data, band, nebula = _flat_residual_scene(np.random.default_rng(5))
    top = (slice(SHAPE[0] - 30, SHAPE[0] - 5), slice(20, -20))
    centre = (slice(140, 160), slice(190, 210))
    # without the option the bright band is masked like an object
    assert source_mask(data)[top].mean() > 0.9
    mask = source_mask(data, border_background_fraction=0.01)
    assert mask[top].mean() < 0.2
    assert mask[centre].all()
    fixed, _model = remove_gradient(data, method="background2d", box=40)
    # before: the band was masked as an object and stayed (about 3.4)
    old, _ = remove_gradient(data, method="background2d", box=40, mask=source_mask(data))

    def step(img):
        return abs(sky_level(img[top])[0] - sky_level(img[100:200, 20:80])[0])

    assert step(old) > 2.5
    assert step(fixed) < 1.5
    sky_mid = sky_level(fixed[100:200, 20:80])[0]
    # the object keeps (most of) its light: it is masked, not modelled
    contrast = float(np.median(fixed[centre]) - sky_mid)
    assert contrast == pytest.approx(float(np.median(nebula[centre])), rel=0.25)


@pytest.mark.parametrize(("name", "expected"), [("none", 0), ("plane", 1), ("quadratic", 2)])
def test_polynomial_degree_is_chosen_by_cross_validation(name, expected):
    rng = np.random.default_rng(6)
    yy, xx = np.indices(SHAPE)
    gradient = {"none": 0.0 * xx, "plane": 0.01 * xx + 0.005 * yy,
                "quadratic": 3.0 * ((xx - 100) / 400) ** 2 + 2.0 * (yy / 300) ** 2}[name]
    data = _frame(_stars(rng), 1.0, 100.0, rng) + gradient.astype(np.float32)
    fit = fit_gradient(data, method="polynomial")
    assert fit.degree == expected
    if expected == 0:
        assert not fit.model.any() and fit.amplitude == 0.0  # nothing subtracted
    truth = gradient - np.median(gradient)
    assert np.std((data - fit.model) - (data - truth)) < 0.05


def _ring_scene(rng, amplitude=0.8):
    """Flat-field rings (daytime flats) on a sky with stars."""
    yy, xx = np.indices(SHAPE)
    radius = np.hypot(yy - 150, xx - 200) / 200
    rings = amplitude * np.cos(2 * np.pi * 1.2 * radius)
    return _frame(_stars(rng), 1.0, 100.0, rng) + rings.astype(np.float32), rings


def test_rbf_removes_flat_rings_a_polynomial_cannot():
    data, rings = _ring_scene(np.random.default_rng(7))
    inner = (slice(20, -20), slice(20, -20))

    def left(fit):
        residual = rings - fit.model
        return float(np.std((residual - np.median(residual))[inner])) / float(np.std(rings))

    rbf = fit_gradient(data)  # default: rbf, smoothing chosen
    assert rbf.method == "rbf" and rbf.smoothing is not None
    assert left(rbf) < 0.3
    assert left(fit_gradient(data, method="polynomial")) > 0.6
    with pytest.raises(ValueError, match="smoothing"):
        fit_gradient(data, smoothing=-1.0)
    with pytest.raises(ValueError, match="degree"):
        fit_gradient(data, method="polynomial", degree=1.5)


@pytest.mark.parametrize("method", ["rbf", "polynomial"])
def test_object_at_the_border_is_not_taken_for_sky(method):
    """A nebula reaching the border is masked in the second pass (after a
    stiff first fit) instead of being fitted away as sky structure."""
    rng = np.random.default_rng(8)
    yy, xx = np.indices(SHAPE)
    nebula = 3.0 * np.exp(-((xx - 330) ** 2 + (yy - 150) ** 2) / (2 * 60.0**2))
    data = _frame(_stars(rng), 1.0, 100.0, rng) + nebula.astype(np.float32)
    fit = fit_gradient(data, method=method)
    fixed = data - fit.model
    centre = (slice(140, 160), slice(320, 340))
    kept = float(np.median(fixed[centre])) - sky_level(fixed[20:80, 20:80])[0]
    assert kept == pytest.approx(float(np.median(nebula[centre])), rel=0.15)


def test_compose_removes_gradients_automatically(tmp_path, monkeypatch):
    from ost_photometry.imaging import composite

    stacks = _write_stacks(tmp_path, ["R", "V", "B"])
    yy, xx = np.indices(SHAPE)
    with fits.open(stacks["R"], mode="update") as hdul:
        hdul[0].data = hdul[0].data + (0.02 * xx).astype(np.float32)
        hdul.flush()
    result = compose(stacks)  # remove_gradient="auto" by default
    gradient = result.log["gradient"]
    assert gradient["R"]["removed"] and gradient["R"]["method"] == "rbf"
    assert gradient["R"]["amplitude"] > 3.0
    assert not gradient["V"]["removed"] and "hint" not in result.log  # no gradient: nothing
    # an object filling the field: left alone in auto mode, with a hint
    monkeypatch.setattr(composite, "AUTO_GRADIENT_SKY_FRACTION", 1.01)
    result = compose(stacks)
    assert not result.log["gradient"]["R"]["removed"]
    assert "gradient not removed in R" in result.log["hint"]
    assert compose(stacks, ColorSettings(remove_gradient=True)).log["gradient"]["R"]["removed"]
    assert "gradient" not in compose(stacks, ColorSettings(remove_gradient=False)).log
    with pytest.raises(ValueError, match="remove_gradient"):
        compose(stacks, ColorSettings(remove_gradient="yes"))


def test_cosmetic_correction_replaces_cold_pixels_only():
    rng = np.random.default_rng(3)
    data = _frame(_stars(rng), 1.0, 20.0, rng)
    data[50, 60] = -100.0
    fixed, n = cosmetic_correction(data)
    assert n >= 1 and fixed[50, 60] > 10.0
    assert np.count_nonzero(fixed != data) <= 5  # star flanks untouched


def test_star_white_balance_recovers_channel_ratios():
    rng = np.random.default_rng(4)
    stars = _stars(rng)
    channels = {"R": _frame(stars, 0.5, 0.0, rng), "G": _frame(stars, 1.0, 0.0, rng),
                "B": _frame(stars, 2.0, 0.0, rng)}
    factors, n = star_white_balance(channels, fwhm=3.8)
    assert n >= 15
    assert factors["G"] == 1.0
    assert factors["R"] == pytest.approx(2.0, rel=0.02)
    assert factors["B"] == pytest.approx(0.5, rel=0.02)


def test_common_field_trims_uncovered_edges():
    valid = np.ones((50, 80), dtype=bool)
    valid[:, -7:] = False
    valid[:3, :] = False
    rows, cols = common_field(valid)
    assert (rows.start, rows.stop, cols.start, cols.stop) == (3, 50, 0, 73)


@pytest.mark.parametrize(
    ("filters", "palette", "extra"),
    [
        (["R", "V", "B"], "auto", {"star_color_calibration": True}),
        (["R", "V", "B", "Clear"], "lrgb", {"remove_gradient": True}),
        (["H alpha", "O III"], "hoo", {}),
        (["S II", "H alpha", "O III"], "sho", {"green_noise_removal": "average_neutral"}),
        (["H alpha", "R", "V", "B"], "custom",
         {"custom_mix": {"R": {"Ha": 0.7, "R": 0.3}, "G": {"V": 1}, "B": {"B": 1}},
          "saturation": 1.3}),
    ],
)
def test_compose_end_to_end(tmp_path, filters, palette, extra):
    stacks = _write_stacks(tmp_path, filters, factors={"R": 0.6, "B": 1.6})
    result = compose(stacks, ColorSettings(palette=palette, **extra))
    assert result.rgb.shape == (*SHAPE, 3) and result.rgb.dtype == np.float32
    assert 0.0 <= result.rgb.min() and result.rgb.max() <= 1.0
    sky = np.median(result.rgb.reshape(-1, 3), axis=0)
    assert np.ptp(sky) < 0.03  # neutral sky (also after SCNR: re-neutralised)
    if extra.get("star_color_calibration"):
        assert result.log["calibration_stars"] >= 15
        stars = result.rgb[result.rgb.mean(axis=2) > 0.8]
        assert np.ptp(np.median(stars, axis=0)) < 0.05  # star colours balanced


def test_compose_rejects_different_grids_and_masks_are_filled(tmp_path):
    stacks = _write_stacks(tmp_path, ["R", "V", "B"])
    with fits.open(stacks["B"], mode="update") as hdul:
        mask = np.zeros(SHAPE, dtype=np.uint8)
        mask[40, 40] = 1
        hdul.append(fits.ImageHDU(mask, name="MASK"))
        hdul[0].data[40, 40] = -1e4
        hdul.flush()
    result = compose(stacks, ColorSettings(palette="rgb"))
    assert result.rgb[40, 40].min() > 0.05  # filled, not a black hole
    other = CCDData(np.zeros((10, 10), dtype=np.float32), unit="electron/s")
    other.meta["FILTER"] = "R"
    other.write(tmp_path / "small.fit")
    with pytest.raises(ValueError, match="one pixel grid"):
        compose({**stacks, "R": str(tmp_path / "small.fit")})


def test_write_images_and_orientation(tmp_path):
    import tifffile
    from PIL import Image

    stacks = _write_stacks(tmp_path, ["R", "V", "B"])
    result = compose(stacks)
    result.rgb[0, :, :] = 1.0  # FITS bottom row: white
    files = write_images(result, tmp_path / "out" / "test_rgb")
    assert sorted(p.suffix for p in files) == [".jpg", ".png", ".tif"]
    tiff = tifffile.imread(tmp_path / "out" / "test_rgb.tif")
    assert tiff.dtype == np.uint16 and tiff.shape == (*SHAPE, 3)
    assert tiff[-1].min() == 65535  # bottom of the file = FITS row 0
    png = np.asarray(Image.open(tmp_path / "out" / "test_rgb.png"))
    assert png.dtype == np.uint8 and png[-1].min() == 255
    with pytest.raises(ValueError, match="format"):
        write_images(result, tmp_path / "x", formats=["gif"])


def test_stack_discovery(tmp_path):
    stacks = _write_stacks(tmp_path, ["R", "V", "B"])
    found = stacks_from_directory(tmp_path)
    assert found == stacks
    summary = Table(rows=[
        ("M57", "qhy600m", "R", "a"), ("M57", "qhy600m", "V", "b"),
        ("M57", "qhy268", "R", "c"), ("M57", "combined", "R", "d"),
        ("M104", "qhy600m", "B", "e"), ("M104", "qhy268", "B", "f"),
    ], names=("target_name", "camera", "filter", "path"))
    sets = {(s.target, s.camera): s.stacks for s in stacks_from_summary(summary)}
    assert sets == {("M57", "combined"): {"R": "d"}, ("M104", "qhy600m"): {"B": "e"},
                    ("M104", "qhy268"): {"B": "f"}}
    only = stacks_from_summary(summary, camera="qhy600m")
    assert {s.target for s in only} == {"M57", "M104"}


def test_scnr_formulas_and_neutral_colours():
    from ost_photometry.imaging import SCNR_METHODS, remove_green_noise

    image = np.array([[[0.2, 0.8, 0.4],   # green excess
                       [0.5, 0.5, 0.5],   # grey
                       [0.6, 0.3, 0.2]]], dtype=np.float32)  # no excess
    out = remove_green_noise(image, preserve_lightness=False)
    assert out[0, 0, 1] == pytest.approx(0.3)  # min(G, (R+B)/2)
    np.testing.assert_allclose(out[0, 1:], image[0, 1:], atol=1e-6)
    np.testing.assert_allclose(out[..., [0, 2]], image[..., [0, 2]])
    out = remove_green_noise(image, method="maximum_neutral", preserve_lightness=False)
    assert out[0, 0, 1] == pytest.approx(0.4)  # min(G, max(R, B))
    out = remove_green_noise(image, method="maximum_mask", amount=0.5, preserve_lightness=False)
    m = 0.4
    assert out[0, 0, 1] == pytest.approx(0.8 * 0.5 * (1 - m) + 0.8 * m)
    out = remove_green_noise(image, method="additive_mask", amount=1.0, preserve_lightness=False)
    assert out[0, 0, 1] == pytest.approx(0.8 * 0.6)  # m = min(1, R + B) = 0.6
    # amount 0 leaves the image unchanged for every method
    for method in SCNR_METHODS:
        np.testing.assert_allclose(
            remove_green_noise(image, method=method, amount=0.0, preserve_lightness=False), image,
            atol=1e-6)
    with pytest.raises(ValueError, match="method"):
        remove_green_noise(image, method="hue")
    with pytest.raises(ValueError, match="amount"):
        remove_green_noise(image, amount=1.5)


def test_scnr_preserves_lightness():
    from skimage.color import rgb2lab

    from ost_photometry.imaging import remove_green_noise

    rng = np.random.default_rng(1)
    image = np.clip(rng.uniform(0.1, 0.6, (20, 20, 3)) + [0.0, 0.15, 0.0], 0, 1).astype(np.float32)
    plain = remove_green_noise(image, preserve_lightness=False)
    kept = remove_green_noise(image, preserve_lightness=True)
    l_in = rgb2lab(image)[..., 0]
    assert np.mean(rgb2lab(plain)[..., 0]) < np.mean(l_in) - 2  # darker without
    np.testing.assert_allclose(rgb2lab(kept)[..., 0], l_in, atol=1.5)
    # green still reduced relative to red and blue
    assert np.mean(kept[..., 1] - 0.5 * (kept[..., 0] + kept[..., 2])) < np.mean(
        image[..., 1] - 0.5 * (image[..., 0] + image[..., 2]))


def test_luminance_mix_parsing_and_any_palette():
    from ost_photometry.imaging.palettes import luminance_mix

    assert luminance_mix("Clear") == {"L": 1.0}
    assert luminance_mix({"Clear": 0.7, "H alpha": 0.3}) == {"L": 0.7, "Ha": 0.3}
    assert luminance_mix({"rgb": 0.5, "Clear": 0.5}) == {"RGB": 0.5, "L": 0.5}
    assert luminance_mix(None) is None
    with pytest.raises(ValueError, match="weights"):
        luminance_mix({"Clear": -1.0})
    assert resolve_palette("lrgb", {"R", "V", "B", "L"}).luminance == {"L": 1.0}
    sho = resolve_palette("sho", {"SII", "Ha", "OIII", "L"}, luminance={"Clear": 0.6, "Ha": 0.4})
    assert sho.luminance == {"L": 0.6, "Ha": 0.4} and "L" in sho.filters()
    with pytest.raises(ValueError, match="needs filter"):
        resolve_palette("sho", {"SII", "Ha", "OIII"}, luminance="Clear")


def test_luminance_components_are_noise_normalised():
    from ost_photometry.imaging.composite import _luminance

    rng = np.random.default_rng(4)
    signal = np.zeros(SHAPE, dtype=np.float32)
    signal[100:120, 100:120] = 1.0
    bright = (1000.0 + 200.0 * signal + rng.normal(0, 10.0, SHAPE)).astype(np.float32)
    faint = (5.0 + 2.0 * signal + rng.normal(0, 0.1, SHAPE)).astype(np.float32)
    lum = _luminance({"L": 0.5, "Ha": 0.5}, {"L": bright, "Ha": faint}, {})
    # both have S/N 20 in the square: equal weights, equal contributions
    assert np.median(lum[100:120, 100:120]) == pytest.approx(20.0, rel=0.1)
    only_l = _luminance({"L": 1.0}, {"L": bright}, {})
    assert np.median(only_l[100:120, 100:120]) == pytest.approx(20.0, rel=0.1)


def test_luminance_weight_blends_the_lightness(tmp_path):
    from skimage.color import rgb2lab

    stacks = _write_stacks(tmp_path, ["R", "V", "B", "Clear"], factors={"Clear": 3.0})
    plain = compose(stacks, ColorSettings(palette="rgb"))
    full = compose(stacks, ColorSettings(palette="rgb", luminance="Clear", luminance_weight=1.0))
    none = compose(stacks, ColorSettings(palette="rgb", luminance="Clear", luminance_weight=0.0))
    half = compose(stacks, ColorSettings(palette="rgb", luminance={"Clear": 0.5, "RGB": 0.5},
                                         luminance_weight=0.5))
    l_plain, l_none = rgb2lab(plain.rgb)[..., 0], rgb2lab(none.rgb)[..., 0]
    np.testing.assert_allclose(l_none, l_plain, atol=0.5)  # weight 0: colour lightness kept
    assert not np.allclose(rgb2lab(full.rgb)[..., 0], l_plain, atol=0.5)
    assert full.log["luminance_weight"] == 1.0 and half.log["luminance"] == {"L": 0.5, "RGB": 0.5}
    with pytest.raises(ValueError, match="luminance_weight"):
        compose(stacks, ColorSettings(palette="rgb", luminance="Clear", luminance_weight=2.0))


def _banded_scene(rng, *, amplitude=0.3, wide=False):
    """Stars, a nebula, a vertical gradient (noise 1) plus random row offsets
    (``amplitude`` x noise) and, with ``wide``, a strong band 6 rows high."""
    yy, xx = np.indices(SHAPE)
    nebula = 8.0 * np.exp(-((xx - 200) ** 2 + (yy - 150) ** 2) / (2 * 30.0**2))
    gradient = 0.01 * yy
    rows = rng.normal(0, amplitude, SHAPE[0])
    if wide:
        rows[100:106] += 3.0
    clean = _frame(_stars(rng), 1.0, 50.0, rng) + (nebula + gradient).astype(np.float32)
    return clean + rows[:, None].astype(np.float32), clean, rows


def test_remove_banding_keeps_objects_and_gradients():
    data, clean, rows = _banded_scene(np.random.default_rng(7), wide=True)
    assert banding_strength(data, "horizontal")["fine"] > 0.2
    assert banding_strength(data, "vertical")["fine"] < 0.03
    fixed, model = remove_banding(data, direction="horizontal")
    assert banding_strength(fixed, "horizontal")["fine"] < 0.03
    # the model is the row offsets (up to a constant and the noise of the
    # row medians, ~0.08 here), the strong band too
    offset = model[:, 0] - rows
    offset -= np.median(offset)
    assert np.std(offset) < 0.15 and np.corrcoef(model[:, 0], rows)[0, 1] > 0.95
    assert np.all(np.abs(offset[100:106]) < 0.3)
    assert np.all(model == model[:, :1])  # constant along each row
    residual = fixed - clean
    residual -= np.median(residual)
    # nebula, stars and gradient untouched (only the noise of the row medians)
    assert np.abs(np.median(residual[120:180, 170:230])) < 0.1
    assert np.abs(np.median(residual[:30]) - np.median(residual[-30:])) < 0.1
    assert np.std(residual) < 0.15


def test_remove_banding_vertical_and_both():
    data, _clean, _rows = _banded_scene(np.random.default_rng(8))
    turned = np.ascontiguousarray(np.rot90(data))  # stripes along the columns
    assert banding_strength(turned, "vertical")["fine"] > 0.2
    fixed, _model = remove_banding(turned, direction="vertical")
    assert banding_strength(fixed, "vertical")["fine"] < 0.03
    both = data + np.random.default_rng(9).normal(0, 0.3, SHAPE[1]).astype(np.float32)
    fixed, model = remove_banding(both, direction="both")
    assert banding_strength(fixed, "horizontal")["fine"] < 0.03
    assert banding_strength(fixed, "vertical")["fine"] < 0.03
    assert abs(float(np.mean(model))) < 0.05
    with pytest.raises(ValueError, match="direction"):
        remove_banding(data, direction="diagonal")


def test_compose_removes_banding_and_hints_at_it(tmp_path):
    stacks = _write_stacks(tmp_path, ["R", "V", "B"])
    rng = np.random.default_rng(10)
    for path in stacks.values():
        with fits.open(path, mode="update") as hdul:
            hdul[0].data += rng.normal(0, 0.3, SHAPE[0]).astype(np.float32)[:, None]
            hdul.flush()
    plain = compose(stacks, ColorSettings(palette="rgb"))
    assert plain.log["banding_strength"]["horizontal"]["fine"] > 0.2
    assert max(plain.log["banding_strength"]["vertical"].values()) < 0.04
    assert "remove_banding='horizontal'" in plain.log["hint"]
    fixed = compose(stacks, ColorSettings(palette="rgb", remove_banding="horizontal"))
    assert set(fixed.log["banding"]["removed"]) == {"R", "V", "B"}
    assert all(v == pytest.approx(0.3, rel=0.3) for v in fixed.log["banding"]["removed"].values())
    assert "horizontal" not in fixed.log["banding_strength"]
    assert "banding" not in fixed.log.get("hint", "")
    # in the stretched image: stripes gone (beyond the noise of the row medians)
    assert banding_strength(plain.rgb.mean(axis=2), "horizontal")["fine"] > 0.2
    assert banding_strength(fixed.rgb.mean(axis=2), "horizontal")["fine"] < 0.03


def test_remove_banding_takes_wide_bands_and_keeps_the_gradient():
    rng = np.random.default_rng(11)
    yy, xx = np.indices(SHAPE)
    gradient = (0.01 * xx + 2e-5 * (xx - 200.0) ** 2).astype(np.float32)
    wide = 1.2 * np.exp(-((xx - 250.0) ** 2) / (2 * 25.0**2))  # band ~60 columns wide
    clean = _frame(_stars(rng), 1.0, 50.0, rng) + gradient
    banded = clean + wide.astype(np.float32)
    strength = banding_strength(banded, "vertical")
    assert strength["broad"] > 0.2 and strength["fine"] < 0.03
    assert strength["coherence"] > 0.8 and visible_banding(strength) == ["broad"]
    fixed, model = remove_banding(banded, direction="vertical")
    assert banding_strength(fixed, "vertical")["broad"] < 0.05
    # per 20 columns (a single column carries the noise of its median, 0.07)
    residual = (fixed - clean).mean(axis=0).reshape(-1, 20).mean(axis=1)
    residual -= np.median(residual)
    assert np.abs(residual).max() < 0.08  # band (1.2) gone, parabola along x kept
    assert np.abs(np.median(model[:, 240:260]) - np.median(model[:, 20:60])) > 1.0


def test_banding_strength_counts_only_stripes_through_the_whole_line():
    rng = np.random.default_rng(12)
    clean = _frame(_stars(rng), 1.0, 50.0, rng)
    yy, xx = np.indices(SHAPE)
    blotch = (1.5 * np.exp(-((xx - 80.0) ** 2 + (yy - 150.0) ** 2) / (2 * 40.0**2)))
    one_sided = clean + blotch.astype(np.float32)  # left half only, not a stripe
    assert max(banding_strength(one_sided, "horizontal").values()) < 0.03
    striped = clean + rng.normal(0, 0.1, SHAPE[0]).astype(np.float32)[:, None]
    assert banding_strength(striped, "horizontal")["fine"] == pytest.approx(0.1, abs=0.03)
    assert banding_strength(clean, "horizontal")["fine"] < 0.03


def test_crop_drops_poorly_covered_edges(tmp_path):
    stacks = _write_stacks(tmp_path, ["R", "V", "B"])
    for path in stacks.values():
        with fits.open(path, mode="update") as hdul:
            uncert = np.full(SHAPE, 0.1, dtype=np.float32)
            uncert[:, -12:] = 0.5  # last columns: a few frames only
            uncert[:8] = 0.45
            uncert[150, 200] = 5.0  # bright star: not an edge
            hdul.append(fits.ImageHDU(uncert, name="UNCERT"))
            hdul.flush()
    result = compose(stacks, ColorSettings(palette="rgb"))
    assert result.log["crop"] == {"rows": [8, SHAPE[0]], "columns": [0, SHAPE[1] - 12]}
    assert result.rgb.shape == (SHAPE[0] - 8, SHAPE[1] - 12, 3)


def test_a_flat_ring_is_not_broad_banding():
    """The column projection of a ring (flat residual) is as large as a
    band, but changes along the columns: no hint to correct it in 1-D."""
    rng = np.random.default_rng(13)
    yy, xx = np.indices(SHAPE)
    radius = np.hypot(xx - 200.0, yy - 150.0)
    ring = -1.0 * np.exp(-((radius - 120.0) ** 2) / (2 * 15.0**2))
    data = _frame(_stars(rng), 1.0, 50.0, rng) + ring.astype(np.float32)
    strength = banding_strength(data, "vertical")
    assert strength["coherence"] < 0.5
    assert "broad" not in visible_banding(strength)
