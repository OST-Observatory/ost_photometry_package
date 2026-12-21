"""Simple shape benchmark: constant, sinusoid, trapezoid with χ²/ν and BIC."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from ost_photometry.analyze.post_processing.shape_models import (
    best_fit,
    fit_shapes,
    fit_trapezoid,
    shape_fits_table,
    shape_summary,
    trapezoid_profile,
)

T0 = 2460000.3
SIGMA = 0.003


def _table(t, signal, seed=0):
    rng = np.random.default_rng(seed)
    return Table({
        "id": np.full(t.size, 4),
        "filter": np.full(t.size, "V"),
        "jd": t,
        "bjd_tdb": t,
        "dmag": signal + rng.normal(0.0, SIGMA, t.size),
        "dmag_err": np.full(t.size, SIGMA),
        "flag_outlier": np.zeros(t.size, dtype=bool),
        "flag_epoch": np.zeros(t.size, dtype=bool),
    })


def _nights(nights=range(0, 12, 3), per_night=80):
    return np.concatenate([T0 + n - 0.1 + np.linspace(0.0, 0.3, per_night) for n in nights])


def _transit(t, period=2.5, duration=0.1, depth=0.02):
    phase = np.mod((t - T0) / period + 0.5, 1.0) - 0.5
    return depth * trapezoid_profile(phase, 0.0, duration / period, 0.4)


def test_trapezoid_profile():
    phase = np.array([-0.2, -0.05, -0.03, 0.0, 0.03, 0.05, 0.2])
    np.testing.assert_allclose(trapezoid_profile(phase, 0.0, 0.1, 0.0), [0, 1, 1, 1, 1, 1, 0])
    v = trapezoid_profile(phase, 0.0, 0.1, 1.0)
    assert v[3] == 1.0 and v[1] == pytest.approx(0.0) and v[2] == pytest.approx(0.4)
    assert trapezoid_profile(np.array([0.02]), 0.02, 0.1, 0.4)[0] == 1.0


def test_flat_star_prefers_the_constant():
    t = _nights()
    fits = fit_shapes(_table(t, np.zeros(t.size)), period=2.5, t0=T0)
    assert [f.model for f in fits] == ["constant", "sinusoid", "trapezoid"]
    best = best_fit(fits)
    assert best.model == "constant"
    assert best.chi2_reduced == pytest.approx(1.0, abs=0.2)
    assert best.p_value > 1e-3


def test_sinusoid_wins_for_a_pulsator():
    t = _nights(range(0, 20, 2))
    period = 0.61
    fits = fit_shapes(_table(t, 0.04 * np.cos(2 * np.pi * (t - T0) / period)), period=period, t0=T0)
    best = best_fit(fits)
    assert best.model == "sinusoid"
    assert best.params["semi_amplitude"] == pytest.approx(0.04, rel=0.05)
    constant = next(f for f in fits if f.model == "constant")
    assert constant.bic - best.bic > 100 and constant.p_value < 1e-10


def test_trapezoid_wins_for_a_transit():
    t = np.concatenate([T0 + k * 2.5 + np.linspace(-0.12, 0.12, 120) for k in range(3)])
    fits = fit_shapes(_table(t, _transit(t)), period=2.5, t0=T0)
    best = best_fit(fits)
    assert best.model == "trapezoid"
    assert best.params["depth"] == pytest.approx(0.02, rel=0.1)
    assert best.params["width_phase"] == pytest.approx(0.04, rel=0.15)
    assert abs(best.params["centre_phase"]) <= 0.002
    assert best.chi2_reduced == pytest.approx(1.0, abs=0.25)
    assert "depth 2" in shape_summary(fits)


def test_known_duration_narrows_the_grid():
    t = np.concatenate([T0 + k * 2.5 + np.linspace(-0.12, 0.12, 120) for k in range(3)])
    tbl = _table(t, _transit(t))
    fit = fit_shapes(tbl, period=2.5, t0=T0, duration=0.1)[-1]
    assert fit.params["width_phase"] == pytest.approx(0.04, rel=0.15)


def test_trapezoid_needs_points_outside():
    phase = np.linspace(-0.004, 0.004, 30)
    assert fit_trapezoid(phase, np.zeros(30), np.full(30, SIGMA), duration_phase=0.02) is None


def test_without_period_only_the_constant():
    t = _nights()
    fits = fit_shapes(_table(t, np.zeros(t.size)))
    assert [f.model for f in fits] == ["constant"]
    assert fit_shapes(_table(t[:5], np.zeros(5))) == []


def test_summary_and_table(tmp_path):
    t = _nights(range(0, 20, 2))
    fits = fit_shapes(_table(t, 0.04 * np.cos(2 * np.pi * (t - T0) / 0.61)), period=0.61, t0=T0)
    text = shape_summary(fits)
    assert "sinusoid χ²/ν" in text and "(best)" in text and "ΔBIC" in text
    best = best_fit(fits)
    tbl = shape_fits_table([(4, "star", "V", f, f is best) for f in fits])
    tbl.write(tmp_path / "shape_fits.ecsv", format="ascii.ecsv")
    back = Table.read(tmp_path / "shape_fits.ecsv")
    assert list(back["model"]) == ["constant", "sinusoid", "trapezoid"]
    assert list(back["best"]) == [False, True, False]
    assert len(shape_fits_table([])) == 0


def test_constant_variable_hint():
    t = _nights()
    rng = np.random.default_rng(1)
    fits = fit_shapes(_table(t, rng.normal(0.0, 0.02, t.size)))
    assert "χ² says variable" in shape_summary(fits)


@pytest.mark.parametrize("folded", [True, False])
def test_shape_sheet(tmp_path, folded):
    from ost_photometry.analyze.plots.lightcurve_shape import plot_shape_models

    t = np.concatenate([T0 + k * 2.5 + np.linspace(-0.12, 0.12, 120) for k in range(3)])
    tbl = _table(t, _transit(t))
    kwargs = {"period": 2.5, "t0": T0} if folded else {}
    fits = fit_shapes(tbl, **kwargs)
    path = plot_shape_models(tbl, str(tmp_path), source_id=4, filter_="V", name="planet", fits=fits,
                             **kwargs)
    assert path.exists() and path.name == "shape_models_planet_V.pdf"


def test_step_shape_models(tmp_path, monkeypatch):
    from ost_photometry.analyze.pipeline.config import PipelineConfig
    from ost_photometry.analyze.pipeline.steps import light_curve as step_module

    calls = []
    monkeypatch.setattr(step_module, "start_plot_process",
                        lambda target, args=(), kwargs=None: calls.append(kwargs))
    t = np.concatenate([T0 + k * 2.5 + np.linspace(-0.12, 0.12, 120) for k in range(3)])
    tbl = _table(t, _transit(t))
    step = step_module.LightCurveStep()
    rows = step._shape_models(tbl, PipelineConfig(), str(tmp_path), 4, "planet", "V",
                              repr(T0), 2.5, 0.1)
    assert [r[3].model for r in rows] == ["constant", "sinusoid", "trapezoid"]
    assert [r[4] for r in rows] == [False, False, True]
    assert calls[-1]["t0"] == pytest.approx(T0)
    rows = step._shape_models(tbl, PipelineConfig(), str(tmp_path), 4, "planet", "V", "?", None, None)
    assert [r[3].model for r in rows] == ["constant"] and calls[-1]["period"] is None
