"""WCS-based image alignment (reproject onto a reference solution)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.wcs import WCS

pytest.importorskip("ccdproc")
pytest.importorskip("reproject")


def _tan_wcs(*, crpix: tuple[float, float], crval: tuple[float, float] = (10.0, 20.0)) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = list(crval)
    wcs.wcs.crpix = list(crpix)
    wcs.wcs.cdelt = [-0.0002, 0.0002]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.radesys = "ICRS"
    return wcs


def _gaussian_stamp(shape: tuple[int, int], peak_xy: tuple[float, float]) -> np.ndarray:
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x0, y0 = peak_xy
    return np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * 1.5**2))


def _write_ccd(path: Path, data: np.ndarray, wcs: WCS) -> None:
    ccd = CCDData(data.astype(np.float32), unit="adu", wcs=wcs)
    ccd.meta["DATE-OBS"] = "2024-01-01T00:00:00"
    ccd.meta["MJD-OBS"] = 60310.0
    ccd.meta["FILTER"] = "V"
    ccd.meta["IMAGETYP"] = "LIGHT"
    ccd.write(path, overwrite=True)


def test_pixel_offset_on_reference_crpix_shift():
    from ost_photometry.reduce.registration.wcs_align import pixel_offset_on_reference

    src = _tan_wcs(crpix=(32.0, 32.0))
    dst = _tan_wcs(crpix=(35.0, 34.0))
    dx, dy = pixel_offset_on_reference(src, (64, 64), dst)
    # Same CRVAL: source centre maps to dest CRPIX, offset is dest-src CRPIX.
    assert dx == pytest.approx(3.0, abs=0.05)
    assert dy == pytest.approx(2.0, abs=0.05)


def test_reproject_moves_peak_onto_reference_grid():
    from ost_photometry.reduce.registration.wcs_align import reproject_ccd_onto_wcs

    shape = (48, 48)
    src_peak = (20.0, 18.0)
    dst_crpix = (28.0, 26.0)
    src_wcs = _tan_wcs(crpix=src_peak)
    dst_wcs = _tan_wcs(crpix=dst_crpix)
    src = CCDData(_gaussian_stamp(shape, src_peak), unit="adu", wcs=src_wcs)

    out = reproject_ccd_onto_wcs(src, dst_wcs, shape)
    y_peak, x_peak = np.unravel_index(np.nanargmax(out.data), out.data.shape)
    assert x_peak == pytest.approx(dst_crpix[0], abs=1.5)
    assert y_peak == pytest.approx(dst_crpix[1], abs=1.5)
    assert out.wcs is not None
    assert out.wcs.wcs.crpix[0] == pytest.approx(dst_crpix[0])


def test_apply_wcs_align_writes_reference_copy_and_shifted_frame(tmp_path: Path):
    from ost_photometry.reduce.registration.wcs_align import apply_wcs_align

    shape = (48, 48)
    ref_peak = (24.0, 24.0)
    src_peak = (20.0, 18.0)
    ref_wcs = _tan_wcs(crpix=ref_peak)
    src_wcs = _tan_wcs(crpix=src_peak)
    ref_path = tmp_path / "ref.fit"
    src_path = tmp_path / "src.fit"
    _write_ccd(ref_path, _gaussian_stamp(shape, ref_peak), ref_wcs)
    _write_ccd(src_path, _gaussian_stamp(shape, src_peak), src_wcs)
    out_dir = tmp_path / "aligned"
    trans_dir = tmp_path / "trans"
    out_dir.mkdir()
    trans_dir.mkdir()

    apply_wcs_align(str(ref_path), str(ref_path), out_dir, trans_dir)
    apply_wcs_align(str(src_path), str(ref_path), out_dir, trans_dir)

    assert (out_dir / "ref.fit").is_file()
    assert (out_dir / "src.fit").is_file()
    aligned = CCDData.read(out_dir / "src.fit")
    y_peak, x_peak = np.unravel_index(np.nanargmax(aligned.data), aligned.data.shape)
    assert x_peak == pytest.approx(ref_peak[0], abs=1.5)
    assert y_peak == pytest.approx(ref_peak[1], abs=1.5)
    assert aligned.meta.get("ALIGNMTH") == "wcs"
    assert (trans_dir / "src.yaml").is_file()


def test_reprojected_uncertainty_keeps_aperture_variance_bin2_to_bin1():
    """σ_out = √(k·interp(σ²)): aperture sums keep their variance on a finer grid."""
    pytest.importorskip("reproject")
    from photutils.aperture import CircularAperture, aperture_photometry

    from ost_photometry.reduce.registration.wcs_align import reproject_ccd_onto_wcs

    rng = np.random.default_rng(7)
    sigma0 = 3.0
    n_src = 200
    src = CCDData(
        rng.normal(0.0, sigma0, (n_src, n_src)),
        unit="electron",
        uncertainty=StdDevUncertainty(np.full((n_src, n_src), sigma0)),
        meta={"SATLEVEL": 60000.0, "RDNOISE": 10.0},
    )
    src.wcs = _tan_wcs(crpix=(n_src / 2, n_src / 2))
    src.wcs.wcs.cdelt = [-2 / 3600, 2 / 3600]
    target = _tan_wcs(crpix=(n_src, n_src))
    target.wcs.cdelt = [-1 / 3600, 1 / 3600]
    out = reproject_ccd_onto_wcs(src, target, (2 * n_src, 2 * n_src))
    # pixel area ratio target/source = 1/4: data and σ scale accordingly
    assert out.meta["SATLEVEL"] == pytest.approx(15000.0)
    assert out.meta["RDNOISE"] == pytest.approx(5.0)
    xs, ys = np.meshgrid(np.arange(40, 2 * n_src - 40, 24), np.arange(40, 2 * n_src - 40, 24))
    pos = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    phot = aperture_photometry(out.data, CircularAperture(pos, 8.0), error=out.uncertainty.array)
    measured = np.std(np.asarray(phot["aperture_sum"]))
    predicted = np.median(np.asarray(phot["aperture_sum_err"]))
    assert measured / predicted == pytest.approx(1.0, abs=0.15)


def test_reprojected_frame_keeps_its_own_observation_time():
    """The target WCS (read from the reference header) carries the reference's
    DATE-OBS; the written frame must keep its own (light-curve epochs)."""
    from astropy.io import fits

    from ost_photometry.reduce.registration.wcs_align import reproject_ccd_onto_wcs

    def header(date_obs: str, crpix: float) -> fits.Header:
        h = _tan_wcs(crpix=(crpix, crpix)).to_header()
        h["DATE-OBS"] = date_obs
        return h

    reference = WCS(header("2024-09-21T20:10:01.572", 26.0))
    assert reference.wcs.dateobs  # astropy reads the time into the WCS
    own = header("2024-09-22T23:00:00.000", 24.0)
    ccd = CCDData(np.ones((48, 48), dtype=np.float32), unit="adu", meta=own, wcs=WCS(own))
    out = reproject_ccd_onto_wcs(ccd, reference, (48, 48))
    written = out.to_hdu()[0].header
    assert written["DATE-OBS"] == "2024-09-22T23:00:00.000"
    assert "MJD-OBS" not in written or written["MJD-OBS"] == pytest.approx(60575.958333, abs=1e-5)
    assert reference.wcs.dateobs == "2024-09-21T20:10:01.572"  # caller's WCS untouched


def test_reproject_in_strips_equals_one_call(monkeypatch):
    """Row strips of the output (bounded memory) give the same pixels as
    one ``reproject_interp`` call, also with SIP distortion."""
    from astropy.wcs import Sip
    from reproject import reproject_interp

    from ost_photometry.reduce.registration import wcs_align

    def tan(crval, cdelt, shape, sip=False):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"] if sip else ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = crval
        w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
        w.wcs.cdelt = [-cdelt, cdelt]
        if sip:
            a = np.zeros((3, 3))
            b = np.zeros((3, 3))
            a[2, 0], b[0, 2] = 2e-5, -1.5e-5
            w.sip = Sip(a, b, None, None, w.wcs.crpix)
        return w

    rng = np.random.default_rng(2)
    src_shape, dst_shape = (60, 80), (97, 131)
    values = rng.normal(100.0, 10.0, src_shape)
    src = tan([150.0, 20.0], 2e-4, src_shape, sip=True)
    dst = tan([150.001, 20.0005], 1.1e-4, dst_shape, sip=True)
    whole, _ = reproject_interp((values, src), dst, shape_out=dst_shape, order="bilinear")
    monkeypatch.setattr(wcs_align, "REPROJECT_STRIP_PIXELS", 131 * 17)  # 6 strips, last short
    strips = wcs_align.reproject_in_strips(values, src, dst, dst_shape)
    assert np.isfinite(whole).sum() > 1000
    np.testing.assert_array_equal(np.isnan(strips), np.isnan(whole))
    np.testing.assert_allclose(strips[np.isfinite(whole)], whole[np.isfinite(whole)], rtol=0, atol=1e-9)
