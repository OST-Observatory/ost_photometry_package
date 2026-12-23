"""Alignment backends: every method onto the reference grid, YAML, crop to
the common coverage, skipped frames, and the output directory survives."""

from __future__ import annotations

import warnings
from pathlib import Path

import ccdproc as ccdp
import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.wcs import WCS

from ost_photometry.reduce.registration import (
    align_image_main,
    align_images,
    common_coverage_box,
    translate_onto_grid,
)

NY, NX = 160, 220


def _stars(seed: int = 1, n: int = 45):
    rng = np.random.default_rng(seed)
    return rng.uniform(15, NY - 15, n), rng.uniform(15, NX - 15, n), rng.uniform(2e3, 3e4, n)


def _field(dy: float = 0.0, dx: float = 0.0, *, noise_seed: int = 0, stars: bool = True) -> np.ndarray:
    ys, xs, fluxes = _stars()
    yy, xx = np.mgrid[0:NY, 0:NX]
    image = np.full((NY, NX), 100.0)
    if stars:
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


def _date_obs(k: int) -> str:
    return f"2024-09-21T20:{k:02d}:00.000"


def _write(path: Path, data: np.ndarray, *, filter_: str = "V", wcs: WCS | None = None,
           date_obs: str = "2024-09-21T20:00:00.000") -> str:
    mask = np.zeros(data.shape, dtype=bool)
    mask[40, 60] = True  # one bad pixel
    ccd = CCDData(data, unit="adu", mask=mask, uncertainty=StdDevUncertainty(np.full(data.shape, 3.0)),
                  meta={"filter": filter_, "imagetyp": "Light Frame", "date-obs": date_obs}, wcs=wcs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ccd.write(path, overwrite=True)
    return str(path)


MOVES = [(0.0, 0.0), (4.0, -6.0), (-3.0, 5.0)]


def _frames(tmp_path: Path, moves=MOVES, *, wcs_on_reference: bool = True) -> list[str]:
    src = tmp_path / "in"
    src.mkdir()
    return [
        _write(src / f"f{k}.fit", _field(*m, noise_seed=k), wcs=_wcs() if (k == 0 and wcs_on_reference) else None,
               date_obs=_date_obs(k))
        for k, m in enumerate(moves)
    ]


def _align(tmp_path: Path, names: list[str], method: str, **kwargs):
    out, out_tr = tmp_path / "out", tmp_path / "tr"
    out.mkdir(exist_ok=True)
    out_tr.mkdir(exist_ok=True)
    result = align_image_main(
        ccdp.ImageFileCollection(filenames=names), out, out_tr, shift_method=method,
        n_cores_multiprocessing=1, rm_outliers=False, **kwargs,
    )
    return result, out, out_tr


def _centroid(image: np.ndarray, y: float, x: float, r: int = 4) -> tuple[float, float]:
    y0, x0 = int(round(y)), int(round(x))
    cut = image[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1] - np.nanmedian(image)
    yy, xx = np.mgrid[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]
    return float(np.nansum(yy * cut) / np.nansum(cut)), float(np.nansum(xx * cut) / np.nansum(cut))


@pytest.mark.parametrize("method", ["own", "skimage", "aa", "aa_true"])
def test_every_method_puts_frames_on_the_reference_grid(tmp_path, method):
    names = _frames(tmp_path)
    result, out, out_tr = _align(tmp_path, names, method)
    assert result.n_aligned == 3 and not result.skipped
    frames = [CCDData.read(out / f"f{k}.fit") for k in range(3)]
    assert all(f.shape == (NY, NX) for f in frames)
    ys, xs, fluxes = _stars()
    for k in np.argsort(fluxes)[::-1][:4]:
        ry, rx = _centroid(np.nan_to_num(np.asarray(frames[0].data)), ys[k], xs[k])
        for frame in frames[1:]:
            cy, cx = _centroid(np.nan_to_num(np.asarray(frame.data)), ys[k], xs[k])
            assert abs(cy - ry) < 0.15 and abs(cx - rx) < 0.15
    # frame 1 moved down by 4 rows and left by 6 columns: its top rows and
    # right columns are uncovered on the reference grid
    data1, mask1 = np.asarray(frames[1].data), np.asarray(frames[1].mask)
    if method != "aa_true":  # astroalign fits a similarity; edges by fraction
        assert np.isnan(data1[-4:, :]).all() and np.isnan(data1[:, :6]).all()
    assert mask1[-3:, :].all() and mask1[:, :5].all()
    assert np.isfinite(data1[20:-20, 20:-20]).all()
    # reference WCS on every aligned frame
    for frame in frames:
        assert frame.wcs is not None
        np.testing.assert_allclose(frame.wcs.wcs.crpix, [NX / 2, NY / 2])
    assert fits.getheader(out / "f1.fit")["ALIGNMTH"] == method
    # every frame keeps its own time, not the one of the reference WCS
    for k in range(3):
        header = fits.getheader(out / f"f{k}.fit")
        assert header["DATE-OBS"] == _date_obs(k)
        assert "MJD-OBS" not in header or header["MJD-OBS"] == pytest.approx(
            60574.0 + (20 * 60 + k) / 1440.0, abs=1e-7)
    entry = yaml.safe_load((out_tr / "f1.yaml").read_text())
    assert entry["method"] == method and entry["source"] == "f1.fit" and entry["reference"] == "f0.fit"
    # translation of frame 1 onto the reference: (+6, -4) px in (x, y)
    assert entry["dx_pix"] == pytest.approx(6.0, abs=0.1)
    assert entry["dy_pix"] == pytest.approx(-4.0, abs=0.1)
    matrix = np.asarray(entry["matrix"])
    np.testing.assert_allclose(matrix @ [10.0, 20.0, 1.0], [16.0, 16.0, 1.0], atol=0.15)


def test_optical_flow_keeps_the_reference_grid(tmp_path):
    names = _frames(tmp_path, [(0.0, 0.0), (1.0, -1.0)])
    result, out, out_tr = _align(tmp_path, names, "flow")
    assert result.n_aligned == 2
    assert CCDData.read(out / "f1.fit").shape == (NY, NX)
    assert yaml.safe_load((out_tr / "f1.yaml").read_text())["matrix"] is None


@pytest.mark.parametrize("method", ["aa", "aa_true"])
def test_a_frame_without_stars_is_skipped_the_rest_aligned(tmp_path, method):
    names = _frames(tmp_path)
    _write(Path(names[2]), _field(stars=False, noise_seed=9))
    result, out, _ = _align(tmp_path, names, method)
    assert result.n_aligned == 2
    assert [name for name, _note in result.skipped] == ["f2.fit"]
    assert not (out / "f2.fit").exists()


@pytest.mark.parametrize("method", ["skimage", "aa", "aa_true"])
def test_crop_to_common_coverage(tmp_path, method):
    names = _frames(tmp_path)
    result, out, _ = _align(tmp_path, names, method, crop_to_common_coverage=True)
    assert result.n_aligned == 3
    frames = [CCDData.read(out / f"f{k}.fit") for k in range(3)]
    shapes = {f.shape for f in frames}
    assert len(shapes) == 1
    ny, nx = shapes.pop()
    # moves of +4 / -3 rows and -6 / +5 columns: 7 rows, 11 columns lost
    assert NY - 9 <= ny <= NY - 7 and NX - 13 <= nx <= NX - 11
    for frame in frames:
        assert np.isfinite(np.asarray(frame.data)).all()
        assert "CROPCOV" in frame.meta
    y0 = int(fits.getheader(out / "f0.fit")["CROPCOV"].split(":")[0])
    x0 = int(fits.getheader(out / "f0.fit")["CROPCOV"].split(",")[1].split(":")[0])
    # the WCS follows the crop: the same sky position stays on the same star
    np.testing.assert_allclose(frames[0].wcs.wcs.crpix, [NX / 2 - x0, NY / 2 - y0])


def test_common_coverage_box_translation_and_rotation():
    a = np.ones((50, 60), dtype=bool)
    b = np.zeros_like(a)
    b[5:, :52] = True
    ys, xs = common_coverage_box([a, b])
    assert (ys.start, ys.stop, xs.start, xs.stop) == (5, 50, 0, 52)
    # a rotated frame: covered box must be fully covered
    yy, xx = np.mgrid[0:50, 0:60]
    rotated = (np.abs((yy - 25) * np.cos(0.2) - (xx - 30) * np.sin(0.2)) < 22) & (
        np.abs((yy - 25) * np.sin(0.2) + (xx - 30) * np.cos(0.2)) < 27
    )
    ys, xs = common_coverage_box([a, rotated])
    assert rotated[ys, xs].all()
    assert (ys.stop - ys.start) * (xs.stop - xs.start) > 0.5 * rotated.sum()
    assert common_coverage_box([a, np.zeros_like(a)]) is None


def test_integer_translation_copies_pixels_and_handles_other_shapes():
    rng = np.random.default_rng(3)
    data = rng.normal(100, 3, (30, 40))
    sigma = np.full(data.shape, 3.0)
    mask = np.zeros(data.shape, dtype=bool)
    mask[10, 10] = True
    ccd = CCDData(data, unit="adu", mask=mask, uncertainty=StdDevUncertainty(sigma))
    out = translate_onto_grid(ccd, 2.0, -3.0, (32, 38), integer=True)
    assert out.shape == (32, 38)
    np.testing.assert_array_equal(out.data[2:32, 0:37], data[0:30, 3:40])  # no resampling
    assert out.mask[12, 7] and not out.mask[13, 7]
    assert np.isnan(out.data[:2, :]).all() and out.mask[:2, :].all()
    assert np.isnan(out.data[:, 37:]).all()
    np.testing.assert_array_equal(out.uncertainty.array[2:32, 0:37], 3.0)


def test_sub_pixel_translation_masks_partly_covered_edges():
    data = np.full((30, 40), 50.0)
    ccd = CCDData(data, unit="adu", mask=np.zeros(data.shape, dtype=bool),
                  uncertainty=StdDevUncertainty(np.full(data.shape, 2.0)))
    out = translate_onto_grid(ccd, 1.5, 0.0, (30, 40), integer=False)
    assert np.isnan(out.data[:2, :]).all() and out.mask[:2, :].all()
    np.testing.assert_allclose(out.data[2:, :], 50.0)
    assert np.isfinite(out.uncertainty.array[2:, :]).all()


def test_aligning_stacks_in_the_output_directory_keeps_it(tmp_path):
    """The stacks of the filters are aligned inside the output directory;
    the old clean-up removed that directory with every result."""
    out = tmp_path / "output"
    out.mkdir()
    _write(out / "combined_filter_V.fit", _field(), filter_="V", wcs=_wcs())
    _write(out / "combined_filter_B.fit", _field(2.0, -3.0, noise_seed=1), filter_="B")
    (out / "keep_me.txt").write_text("results")
    align_images(out, out, ["Light Frame"], shift_method="aa_true", n_cores_multiprocessing=1,
                 rm_outliers=False, modify_file_name=True)
    assert (out / "keep_me.txt").exists()
    assert (out / "combined_trimmed_filter_V.fit").exists()
    assert (out / "combined_trimmed_filter_B.fit").exists()
    assert CCDData.read(out / "combined_trimmed_filter_B.fit").shape == (NY, NX)


def test_workers_for_memory_caps_by_available_memory(monkeypatch):
    from ost_photometry.core import parallel

    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 20e9)
    assert parallel.workers_for_memory(8, 7.3e9) == 1  # 0.6 * 20 GB / 7.3 GB
    assert parallel.workers_for_memory(8, 1e9) == 8
    assert parallel.workers_for_memory(4, 100e9) == 1
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: None)
    assert parallel.workers_for_memory(3, 1e12) == 3


def test_alignment_workers_follow_the_reference_grid(monkeypatch, tmp_path):
    """A 9576 x 6388 grid (QHY600 bin 1) needs ~7.6 GB per worker: with
    30 GB free, 0.6 * 30 / 7.6 -> 2 workers; a bin-2 grid allows 8."""
    from astropy.io import fits

    from ost_photometry.core import parallel
    from ost_photometry.reduce.registration import align

    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 30e9)
    for name, (nx, ny) in {"bin1": (9576, 6388), "bin2": (4788, 3194)}.items():
        header = fits.Header({"SIMPLE": True, "BITPIX": -32, "NAXIS": 2, "NAXIS1": nx, "NAXIS2": ny})
        header.tofile(tmp_path / f"{name}.fits")
    #   header only: the files hold no data, only NAXIS1 / NAXIS2
    assert align.alignment_workers(8, tmp_path / "bin1.fits") == 2
    assert align.alignment_workers(8, tmp_path / "bin2.fits") == 8
    assert align.alignment_workers(8, tmp_path / "missing.fits") == 8
