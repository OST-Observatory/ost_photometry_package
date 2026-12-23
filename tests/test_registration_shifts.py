"""Registration on synthetic star fields: axes, signs, aa_true, shift outliers."""

from __future__ import annotations

import warnings
from pathlib import Path

import ccdproc as ccdp
import numpy as np
import pytest
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.wcs import WCS

from ost_photometry.reduce.registration.align import align_image_main
from ost_photometry.reduce.registration.shifts import (
    astro_align,
    calculate_xy_image_shifts_core,
)
from ost_photometry.reduce.registration.trim import trim_image
from ost_photometry.reduce.utilities import detect_outlier

NY, NX = 160, 220


def _stars(seed: int = 1, n: int = 45):
    rng = np.random.default_rng(seed)
    return rng.uniform(15, NY - 15, n), rng.uniform(15, NX - 15, n), rng.uniform(2e3, 3e4, n)


def _field(dy: float = 0.0, dx: float = 0.0, *, seed: int = 1, noise_seed: int = 0) -> np.ndarray:
    """Gaussian stars (σ = 1.8 px) whose content is moved by ``(dy, dx)``."""
    ys, xs, fluxes = _stars(seed)
    yy, xx = np.mgrid[0:NY, 0:NX]
    image = np.full((NY, NX), 100.0)
    for y, x, f in zip(ys + dy, xs + dx, fluxes, strict=True):
        image += f * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.8**2))
    return image + np.random.default_rng(noise_seed).normal(0.0, 3.0, image.shape)


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [290.0, 54.8]
    w.wcs.crpix = [NX / 2, NY / 2]
    w.wcs.cdelt = [-2e-4, 2e-4]
    return w


def _write(path: Path, data: np.ndarray, *, uncertainty: bool = True, wcs: WCS | None = None) -> str:
    ccd = CCDData(
        data,
        unit="adu",
        mask=np.zeros(data.shape, dtype=bool),
        uncertainty=StdDevUncertainty(np.full(data.shape, 3.0)) if uncertainty else None,
        meta={"filter": "V"},
        wcs=wcs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ccd.write(path, overwrite=True)
    return str(path)


def _centroid(image: np.ndarray, y: float, x: float, r: int = 4) -> tuple[float, float]:
    y0, x0 = int(round(y)), int(round(x))
    cut = image[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]
    cut = cut - np.nanmedian(image)
    yy, xx = np.mgrid[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]
    return float(np.nansum(yy * cut) / np.nansum(cut)), float(np.nansum(xx * cut) / np.nansum(cut))


@pytest.mark.parametrize("method", ["skimage", "own", "aa"])
@pytest.mark.parametrize("moved", [(7.0, -12.0), (-5.0, 9.0)])
def test_shift_is_python_axes_back_onto_the_reference(tmp_path, method, moved):
    """``image_shift`` is ``(dy, dx)`` (row, column) that moves the frame
    back onto the reference: content moved by +7 rows / -12 columns gives
    (-7, +12). ``own`` was 2 px off in both axes until 2026-12."""
    ref = _write(tmp_path / "ref.fit", _field())
    cur = _write(tmp_path / "cur.fit", _field(*moved, noise_seed=1))
    _id, shift, flip = calculate_xy_image_shifts_core(cur, ref, 1, correlation_method=method)
    assert not flip
    np.testing.assert_allclose(shift, (-moved[0], -moved[1]), atol=0.15)


def test_aa_keeps_sub_pixel_shifts(tmp_path):
    ref = _write(tmp_path / "ref.fit", _field())
    cur = _write(tmp_path / "cur.fit", _field(3.4, -5.7, noise_seed=1))
    _id, shift, _flip = calculate_xy_image_shifts_core(cur, ref, 1, correlation_method="aa")
    np.testing.assert_allclose(shift, (-3.4, 5.7), atol=0.1)


@pytest.mark.parametrize("method", ["skimage", "aa"])
def test_trimmed_frames_put_stars_on_the_same_pixels(tmp_path, method):
    moved = (6.0, -11.0) if method == "skimage" else (3.4, -5.7)
    ref = CCDData.read(_write(tmp_path / "ref.fit", _field()))
    cur = CCDData.read(_write(tmp_path / "cur.fit", _field(*moved, noise_seed=1)))
    shifts = np.array([[0.0, -moved[0]], [0.0, -moved[1]]])
    trimmed_ref = trim_image(ref, 0, shifts, correlation_method=method)
    trimmed_cur = trim_image(cur, 1, shifts, correlation_method=method)
    assert trimmed_ref.shape == trimmed_cur.shape
    a = np.asarray(trimmed_ref.data) - np.median(trimmed_ref.data)
    b = np.asarray(trimmed_cur.data) - np.median(trimmed_cur.data)
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.corrcoef(a[ok], b[ok])[0, 1] > 0.98


def test_aa_true_puts_the_frame_on_the_reference_grid():
    ref = CCDData(_field(), unit="adu", uncertainty=StdDevUncertainty(np.full((NY, NX), 3.0)),
                  mask=np.zeros((NY, NX), dtype=bool), wcs=_wcs(), meta={"filter": "V"})
    cur = CCDData(_field(3.4, -5.7, noise_seed=1), unit="adu",
                  uncertainty=StdDevUncertainty(np.full((NY, NX), 3.0)),
                  mask=np.zeros((NY, NX), dtype=bool), meta={"filter": "V"})
    aligned, transform = astro_align(ref, cur)
    # transform maps the frame onto the reference: (x, y) translation
    np.testing.assert_allclose(transform.translation, (5.7, -3.4), atol=0.05)
    assert aligned.shape == ref.shape
    ys, xs, fluxes = _stars()
    bright = np.argsort(fluxes)[::-1][:5]
    for k in bright:
        cy, cx = _centroid(np.asarray(aligned.data), ys[k], xs[k])
        ry, rx = _centroid(np.asarray(ref.data), ys[k], xs[k])
        assert abs(cy - ry) < 0.1 and abs(cx - rx) < 0.1
    # the reference WCS travels with the warped pixels
    assert aligned.wcs is not None
    np.testing.assert_allclose(aligned.wcs.wcs.crpix, ref.wcs.wcs.crpix)
    # content moved down and left: the bottom rows and left columns of the
    # reference grid are uncovered, masked and NaN (not zero sky)
    mask = np.asarray(aligned.mask)
    data = np.asarray(aligned.data)
    assert mask[-3:, :].all() and mask[:, :5].all()
    assert np.isnan(data[-3:, :]).all() and np.isnan(data[:, :5]).all()
    assert not mask[10:-10, 10:-10].any()
    assert aligned.uncertainty is not None


def test_aa_true_without_uncertainty(tmp_path):
    """Frames without an uncertainty array (other software) used to abort the
    whole alignment with an AttributeError."""
    ref = CCDData.read(_write(tmp_path / "ref.fit", _field()))
    cur = CCDData.read(_write(tmp_path / "cur.fit", _field(3.4, -5.7, noise_seed=1), uncertainty=False))
    assert cur.uncertainty is None
    aligned, _transform = astro_align(ref, cur)
    assert aligned.uncertainty is None
    assert np.isfinite(np.asarray(aligned.data)[50:100, 50:100]).all()


@pytest.mark.parametrize("method", ["skimage", "aa_true"])
def test_align_image_main_end_to_end(tmp_path, method):
    src = tmp_path / "in"
    src.mkdir()
    names = []
    for k, moved in enumerate([(0.0, 0.0), (4.0, -6.0), (-3.0, 5.0)]):
        names.append(_write(src / f"f{k}.fit", _field(*moved, noise_seed=k)))
    out = tmp_path / "out"
    out_tr = tmp_path / "tr"
    out.mkdir()
    out_tr.mkdir()
    collection = ccdp.ImageFileCollection(filenames=names)
    result = align_image_main(
        collection, out, out_tr, shift_method=method, n_cores_multiprocessing=1,
        rm_outliers=False,
    )
    assert result.n_total == 3
    assert result.n_aligned == 3
    frames = [CCDData.read(out / f"f{k}.fit") for k in range(3)]
    assert len({f.shape for f in frames}) == 1
    # brightest star of the aligned reference; the same pixel in every frame
    ref = np.nan_to_num(np.asarray(frames[0].data))
    py, px = np.unravel_index(np.argmax(ref), ref.shape)
    ry, rx = _centroid(ref, py, px)
    for frame in frames[1:]:
        cy, cx = _centroid(np.nan_to_num(np.asarray(frame.data)), py, px)
        assert abs(cy - ry) < 0.2 and abs(cx - rx) < 0.2


def _drift(n: int = 60) -> np.ndarray:
    return np.vstack([np.linspace(0.0, 20.0, n), np.linspace(0.0, -10.0, n)])


def test_shift_outlier_single_and_consecutive_frames():
    shifts = _drift()
    shifts[:, 30] += 40.0
    assert detect_outlier(shifts, filter_window=25, threshold=10).ravel().tolist() == [30]
    shifts[:, [31, 32]] += 40.0
    assert detect_outlier(shifts, filter_window=25, threshold=10).ravel().tolist() == [30, 31, 32]
    first = _drift()
    first[:, 0] += 40.0
    assert detect_outlier(first, filter_window=25, threshold=10).ravel().tolist() == [0]


@pytest.mark.parametrize("start", [45, 52])
def test_shift_outlier_ignores_a_repointing_step(start):
    """A jump that the following frames share (re-pointing, meridian flip
    without image flip) is not an outlier, even near the end of the series."""
    shifts = _drift()
    shifts[:, 30] += 40.0
    shifts[:, start:] += 100.0
    assert detect_outlier(shifts, filter_window=25, threshold=10).ravel().tolist() == [30]


def test_failed_shifts_do_not_flag_their_neighbours():
    """NaN shifts (failed determination) broke the running median of
    ``median_filter`` and flagged good frames next to them."""
    shifts = _drift()
    shifts[:, 30] += 40.0
    shifts[:, [10, 11, 12]] = np.nan
    assert detect_outlier(shifts, filter_window=25, threshold=10).ravel().tolist() == [30]
    shifts = _drift()
    shifts[:, 0:5] = np.nan
    shifts[:, 29] = np.nan
    shifts[:, 30] += 40.0
    assert detect_outlier(shifts, filter_window=25, threshold=10).ravel().tolist() == [30]


def test_shift_outlier_window_longer_than_the_series():
    shifts = _drift(6)
    shifts[:, 2] += 40.0
    assert detect_outlier(shifts, filter_window=25, threshold=10).ravel().tolist() == [2]
    assert detect_outlier(np.zeros((2, 0))).shape == (0, 1)


@pytest.mark.parametrize(
    "scale, rotation, shift",
    [(1.0, 0.0, (3.3, -2.7)), (0.5, 0.02, (10.2, 4.6)), (2.0, -0.01, (-7.4, 1.1))],
)
def test_warp_nearest_matches_skimage_order_0(scale, rotation, shift):
    """Same pixels as ``skimage.transform.warp(order=0)`` (which needs
    ~100 B per output pixel), apart from rounding ties."""
    from skimage.transform import SimilarityTransform, warp

    from ost_photometry.reduce.registration.shifts import warp_nearest

    rng = np.random.default_rng(5)
    mask = (rng.random((90, 120)) < 0.03).astype(float)
    transform = SimilarityTransform(scale=scale, rotation=rotation, translation=shift)
    shape = (int(90 * scale) + 7, int(120 * scale) + 5)
    expected = warp(mask, inverse_map=transform.inverse, output_shape=shape, order=0,
                    mode="constant", cval=0.0, preserve_range=True)
    got = warp_nearest(mask, transform.inverse.params, shape)
    assert got.shape == expected.shape
    assert np.mean(got != expected) < 2e-3
    #   every masked source pixel that lands inside still masks something
    assert got.sum() == pytest.approx(expected.sum(), rel=0.02)
