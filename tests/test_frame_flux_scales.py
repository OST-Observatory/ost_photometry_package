"""Frame flux factors of a stack (transparency) from the stars of the frames."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.nddata import CCDData, StdDevUncertainty

from ost_photometry.reduce.quality import frame_flux_scales

NY, NX = 220, 260
RNG = np.random.default_rng(7)
STARS = [(RNG.uniform(30, NX - 30), RNG.uniform(30, NY - 30), RNG.uniform(200, 3000))
         for _ in range(40)]


def _frame(path, exptime, transmission=1.0, shift=(0.0, 0.0), fakes=0, header=None):
    """Rate frame (e-/s): the same stars, sky noise of ``exptime``; ``fakes``
    cosmic-ray-like sources that only this frame has."""
    yy, xx = np.indices((NY, NX))
    data = np.full((NY, NX), 5.0)
    for x, y, flux in STARS:
        data += transmission * flux / (2 * np.pi * 1.6**2) * np.exp(
            -((xx - x - shift[0]) ** 2 + (yy - y - shift[1]) ** 2) / (2 * 1.6**2))
    for _ in range(fakes):
        x, y = RNG.uniform(30, NX - 30), RNG.uniform(30, NY - 30)
        data += 400.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.1**2))
    noise = np.sqrt(5.0 * exptime + 50.0) / exptime
    data += RNG.normal(0, noise, data.shape)
    ccd = CCDData(data.astype(np.float32), unit="electron/s",
                  uncertainty=StdDevUncertainty(np.full(data.shape, noise, dtype=np.float32)))
    ccd.meta.update({"EXPTIME": exptime, "FWHM": 3.8, "SATLEVEL": 1.0e6, **(header or {})})
    ccd.write(path, overwrite=True)
    return str(path)


def test_reference_is_a_long_exposure(tmp_path):
    """The short, sharpest frame has the largest weight but few real stars
    (cosmic rays): the stars come from the best long exposure (Uranus 2021:
    factors 10-18 for the 30 s frames against a 1.7 s reference)."""
    files = [_frame(tmp_path / "short.fit", 1.7, fakes=15),
             _frame(tmp_path / "long1.fit", 30.0),
             _frame(tmp_path / "long2.fit", 30.0, transmission=0.8),
             _frame(tmp_path / "long3.fit", 30.0)]
    scales = frame_flux_scales(files, np.array([3.0, 1.0, 1.0, 1.0]))
    assert scales.reference_index in (1, 3)
    t = scales.transmission
    assert t[2] == pytest.approx(0.8, rel=0.03) and t[0] == pytest.approx(1.0, rel=0.1)
    assert scales.scale[2] / scales.scale[1] == pytest.approx(1.25, rel=0.03)


def test_frames_shifted_onto_a_moving_object(tmp_path):
    """MOVDX / MOVDY: the stars sit elsewhere in every frame."""
    shifts = [(0.0, 0.0), (6.3, -2.1), (-7.8, 3.4), (12.2, 0.6)]
    files = [_frame(tmp_path / f"m{i}.fit", 30.0, transmission=0.9 if i == 2 else 1.0, shift=s,
                    header={"MOVDX": s[0], "MOVDY": s[1]})
             for i, s in enumerate(shifts)]
    scales = frame_flux_scales(files, np.ones(4))
    t = scales.transmission / scales.transmission[0]
    assert t == pytest.approx([1.0, 1.0, 0.9, 1.0], rel=0.03)
