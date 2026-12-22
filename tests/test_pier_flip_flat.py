"""Flat-field correction from the stars across a meridian flip."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from ost_photometry.analyze.pier_flip_flat import (
    fit_flip_flat,
    flip_flat_summary,
    flip_flat_table,
    odd_basis,
    odd_terms,
)

CENTRE = (1500.0, 1000.0)
NOISE = 0.003


def _true_eps(x, y):
    u, v = (x - CENTRE[0]) / 1000.0, (y - CENTRE[1]) / 1000.0
    odd = 0.004 * u + 0.020 * v + 0.003 * u**3 - 0.004 * u * v**2
    even = 0.010 * (u**2 + v**2)  # vignetting-like: maps onto itself
    return odd, even


def _field(n_stars=60, n_epochs=40, flip_at=15, seed=0, variable_id=None, n_nights=1):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(200, 2800, n_stars)
    y0 = rng.uniform(150, 1850, n_stars)
    mag0 = rng.uniform(11, 14, n_stars)
    rows = []
    for night in range(n_nights):
        common = rng.normal(0, 0.02, n_epochs) + np.linspace(0, 0.05, n_epochs)
        for e in range(n_epochs):
            side = 1.0 if e >= flip_at else 0.0
            drift = rng.normal(0, 3, 2)
            if side:
                x, y = 2 * CENTRE[0] - x0 + drift[0], 2 * CENTRE[1] - y0 + drift[1]
            else:
                x, y = x0 + drift[0], y0 + drift[1]
            odd, even = _true_eps(x, y)
            mag = mag0 + common[e] + odd + even + rng.normal(0, NOISE, n_stars) + 0.03 * side
            if variable_id is not None:
                mag[variable_id] += 0.1 * np.sin(e / 3.0)
            for k in range(n_stars):
                rows.append((k, f"{night}-{e}", 2460000 + night, mag[k], NOISE, x[k], y[k], side))
    return Table(rows=rows, names=("id", "epoch", "night", "mag", "mag_err", "x_sensor", "y_sensor",
                                   "pier_flip"))


def test_odd_terms():
    assert odd_terms(1) == [(1, 0), (0, 1)]
    assert odd_terms(3) == [(1, 0), (0, 1), (3, 0), (2, 1), (1, 2), (0, 3)]
    basis = odd_basis(np.array([1.0, -1.0]), np.array([2.0, -2.0]), 3)
    np.testing.assert_allclose(basis[0], -basis[1])  # odd under rotation


def test_recovers_the_odd_flat_error():
    model = fit_flip_flat(_field(), order=3, filter_="V")
    assert model.centre == pytest.approx(CENTRE, abs=3)
    np.testing.assert_allclose(model.coefficients, [0.004, 0.020, 0.003, 0.0, -0.004, 0.0], atol=6e-4)
    assert model.step_rms_before > 0.02
    assert model.step_rms_after < 0.003
    assert model.n_stars == 60 and not model.rejected_ids
    assert len(model.stars) == 60
    np.testing.assert_allclose(model.stars["predicted"], model.stars["step"], atol=0.006)
    assert "dε/dy +" in model.gradient_text() and "mmag per 1000 px" in model.gradient_text()


def test_linear_model_and_few_stars():
    model = fit_flip_flat(_field(), order=1)
    assert model.coefficients[1] == pytest.approx(0.020, abs=0.003)
    few = fit_flip_flat(_field(n_stars=12), order=3)
    assert few.order == 1  # cubic needs MIN_STARS_CUBIC stars
    assert fit_flip_flat(_field(n_stars=6), order=3) is None


def test_variable_star_is_left_out():
    model = fit_flip_flat(_field(variable_id=5), order=3)
    assert 5 in model.rejected_ids
    assert model.coefficients[1] == pytest.approx(0.020, abs=1e-3)
    assert "variable?" in flip_flat_summary(model)


def test_one_side_only():
    data = _field()
    assert fit_flip_flat(data[np.asarray(data["pier_flip"]) == 0]) is None


def test_table(tmp_path):
    model = fit_flip_flat(_field(), order=3, night=2460000, filter_="V")
    tbl = flip_flat_table([model])
    tbl.write(tmp_path / "pier_flip_flat.ecsv", format="ascii.ecsv")
    back = Table.read(tmp_path / "pier_flip_flat.ecsv")
    assert back["night"][0] == 2460000 and back["terms"][0].startswith("u1v0;u0v1")
    assert len(flip_flat_table([])) == 0


def test_sheet(tmp_path):
    from ost_photometry.analyze.plots.pier_flip_flat import plot_flip_flat

    model = fit_flip_flat(_field(variable_id=5), order=3, night=2460000, filter_="V")
    path = plot_flip_flat(model, str(tmp_path))
    assert path.exists() and path.name == "pier_flip_flat_V_2460000.pdf"


def _images(data):
    images = []
    for k, epoch in enumerate(np.unique(np.asarray(data["epoch"]))):
        sub = data[np.asarray(data["epoch"]) == epoch]
        mag = np.asarray(sub["mag"])
        phot = Table({
            "id": np.asarray(sub["id"]),
            "mags_fit": mag,
            "mags_unc": np.asarray(sub["mag_err"]),
            "flux_fit": 10 ** (-0.4 * mag),
            "flux_err": 0.01 * 10 ** (-0.4 * mag),
            "x_sensor": np.asarray(sub["x_sensor"]),
            "y_sensor": np.asarray(sub["y_sensor"]),
            "pier_flip": np.asarray(sub["pier_flip"]),
        })
        images.append(SimpleNamespace(photometry=phot, image_id=k, jd=float(sub["night"][0]) + 0.3))
    return images


def test_step_corrects_the_photometry(tmp_path, monkeypatch):
    from ost_photometry.analyze.pipeline.config import PipelineConfig
    from ost_photometry.analyze.pipeline.steps import pier_flip_flat as step_module

    monkeypatch.setattr(step_module, "start_plot_process", lambda *a, **k: None)
    data = _field(n_nights=2)
    images = _images(data)
    before = {i.image_id: i.photometry["mags_fit"].copy() for i in images}
    ooi = SimpleNamespace(correlated_id=3)
    context = SimpleNamespace(filter_list=["V"], image_series_dict={"V": SimpleNamespace(image_list=images)},
                              objects_of_interest=[ooi], output_dir=str(tmp_path))
    config = PipelineConfig()
    assert step_module.PierFlipFlatStep().skip(context, config)
    config.pier_flip_flat_correction = True
    step_module.PierFlipFlatStep().run(context, config)

    table = Table.read(tmp_path / "tables" / "pier_flip_flat.ecsv")
    assert len(table) == 2  # one model per night
    # the odd part is gone: star-wise flip steps (common mode removed) vanish
    corrected = step_module.series_rows(images, set())
    model = fit_flip_flat(corrected, order=3)
    assert model.step_rms_after < 0.003 and model.step_rms_before < 0.004
    image = images[20]
    phot = image.photometry
    delta = before[image.image_id] - np.asarray(phot["mags_fit"])
    np.testing.assert_allclose(delta, phot["flat_flip_correction"])
    np.testing.assert_allclose(-2.5 * np.log10(phot["flux_fit"]), phot["mags_fit"], atol=1e-9)
    # the object of interest stays out of the fit but is corrected
    assert abs(phot["flat_flip_correction"][3]) > 0


def test_step_without_flip(tmp_path, monkeypatch):
    from ost_photometry.analyze.pipeline.config import PipelineConfig
    from ost_photometry.analyze.pipeline.steps import pier_flip_flat as step_module

    data = _field()
    data = data[np.asarray(data["pier_flip"]) == 0]
    images = _images(data)
    context = SimpleNamespace(filter_list=["V"], image_series_dict={"V": SimpleNamespace(image_list=images)},
                              objects_of_interest=[], output_dir=str(tmp_path))
    config = PipelineConfig()
    config.pier_flip_flat_correction = True
    step_module.PierFlipFlatStep().run(context, config)
    assert not (tmp_path / "tables" / "pier_flip_flat.ecsv").exists()
    assert "flat_flip_correction" not in images[0].photometry.colnames
