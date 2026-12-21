"""Colour against phase and brightness (eclipse, pulsation, transit)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table, vstack

from ost_photometry.analyze.post_processing.color_phase import (
    color_filters,
    color_magnitude_slope,
    color_series,
    color_slope_summary,
)

T_START = 2460000.0
PERIOD = 0.55
SIGMA = 0.003


def _times(n_nights=12, per_night=40):
    rng = np.random.default_rng(5)
    nights = np.sort(rng.choice(np.arange(40), n_nights, replace=False))
    return np.concatenate([T_START + n + 0.5 + np.linspace(0.0, 0.3, per_night) for n in nights])


def _airmass(t):
    # varies within each night, unrelated to the 0.55 d phase
    return 1.1 + 0.8 * ((t - 0.5) % 1.0 - 0.15) ** 2 / 0.0225


def _rows(t, filter_, dmag, *, airmass, level=12.0, color_offset=0.0, seed=0, with_dmag=True):
    rng = np.random.default_rng(seed)
    n = t.size
    noisy = dmag + rng.normal(0.0, SIGMA, n)
    return Table({
        "id": np.full(n, 3),
        "object_name": np.full(n, "star"),
        "filter": np.full(n, filter_),
        "epoch_id": np.array([f"e{k}" for k in range(n)]),
        "jd": t,
        "bjd_tdb": t,
        "mag": level + color_offset + noisy,
        "mag_err": np.full(n, SIGMA),
        "dmag": noisy if with_dmag else np.full(n, np.nan),
        "dmag_err": np.full(n, SIGMA if with_dmag else np.nan),
        "airmass": airmass,
        "flag_outlier": np.zeros(n, dtype=bool),
        "flag_epoch": np.zeros(n, dtype=bool),
    })


def _table(signal_b, signal_v, t, *, color_drift=None, with_dmag=True):
    am = _airmass(t)
    b = signal_b + (0.0 if color_drift is None else color_drift)
    rows_b = _rows(t, "B", b, airmass=am, color_offset=0.6, seed=1, with_dmag=with_dmag)
    rows_v = _rows(t, "V", signal_v, airmass=am, seed=2, with_dmag=with_dmag)
    colour = rows_b.copy()
    colour.replace_column("filter", np.full(len(colour), "B-V"))
    colour["mag"] = np.asarray(rows_b["mag"]) - np.asarray(rows_v["mag"])
    colour["mag_err"] = np.hypot(rows_b["mag_err"], rows_v["mag_err"])
    colour["dmag"] = np.nan
    colour["dmag_err"] = np.nan
    return vstack([rows_b, rows_v, colour])


def _pulsation(t, amplitude=0.3):
    phase = ((t - T_START) / PERIOD) % 1.0
    return amplitude * (phase - 0.5) * 2.0  # saw tooth, fainter later in the cycle


def test_color_filters():
    assert color_filters("B-V") == ("B", "V")
    assert color_filters(" g - r ") == ("g", "r")
    assert color_filters("V") is None and color_filters("-V") is None


def test_pulsation_colour_follows_brightness():
    t = _times()
    v = _pulsation(t)
    lc = _table(1.4 * v, v, t)
    s = color_magnitude_slope(lc, 3, "B-V")
    assert s.kind == "differential"
    assert s.slope == pytest.approx(0.4, abs=0.02)
    assert s.significant
    series = color_series(lc, 3, "B-V")
    # level from the catalog colour rows
    assert np.median(series.color_values) == pytest.approx(0.6, abs=0.01)
    assert color_slope_summary(s).startswith("differential d(B-V)/dV = +0.")


def test_transit_has_no_colour_slope():
    t = _times()
    phase = ((t - T_START) / PERIOD + 0.5) % 1.0 - 0.5
    depth = np.where(np.abs(phase) < 0.06, 0.02, 0.0)
    s = color_magnitude_slope(_table(depth, depth, t), 3, "B-V")
    assert not s.significant
    assert abs(s.slope) < 3 * s.slope_err + 0.05


def test_noise_does_not_fake_a_slope():
    # equal depth in both bands: against V alone the V noise gives a slope
    # of about -sigma^2 / Var(V); the mean brightness has no such bias
    slopes = []
    for seed in range(8):
        t = _times()
        phase = ((t - T_START) / PERIOD + 0.5) % 1.0 - 0.5
        depth = np.where(np.abs(phase) < 0.06, 0.005, 0.0)
        lc = _table(depth, depth, t)
        rng = np.random.default_rng(seed)
        lc["dmag"] = np.asarray(lc["dmag"]) + rng.normal(0.0, SIGMA, len(lc))
        slopes.append(color_magnitude_slope(lc, 3, "B-V").slope)
    assert abs(np.mean(slopes)) < 0.05


def test_airmass_term_takes_up_colour_extinction():
    t = _times()
    v = _pulsation(t)
    drift = -0.03 * (_airmass(t) - 1.3)
    s = color_magnitude_slope(_table(1.4 * v, v, t, color_drift=drift), 3, "B-V")
    assert s.airmass_coef == pytest.approx(-0.03, abs=0.004)
    assert s.slope == pytest.approx(0.4, abs=0.02)
    assert "airmass term" in color_slope_summary(s)


def test_catalog_colour_without_differential_product():
    t = _times()
    v = _pulsation(t)
    lc = _table(1.4 * v, v, t, with_dmag=False)
    s = color_magnitude_slope(lc, 3, "B-V")
    assert s.kind == "catalog"
    assert s.slope == pytest.approx(0.4, abs=0.02)


def test_flagged_epochs_stay_out():
    t = _times()
    v = _pulsation(t)
    lc = _table(1.4 * v, v, t)
    b_rows = np.flatnonzero(np.asarray(lc["filter"]) == "B")
    lc["dmag"][b_rows[:10]] = 5.0
    lc["flag_outlier"][b_rows[:10]] = True
    series = color_series(lc, 3, "B-V")
    assert series.color_values.size == t.size - 10
    assert color_magnitude_slope(lc, 3, "B-V").slope == pytest.approx(0.4, abs=0.02)


def test_missing_data():
    t = _times()
    lc = _table(np.zeros(t.size), np.zeros(t.size), t)
    assert color_series(lc, 3, "B-R") is None
    assert color_series(lc, 99, "B-V") is None
    assert color_magnitude_slope(lc[:3], 3, "B-V") is None
    only_v = lc[np.asarray(lc["filter"]) == "V"]
    assert color_series(only_v, 3, "B-V") is None


def test_phase_window_and_bins():
    from ost_photometry.analyze.plots.lightcurve_color import (
        centred_phase,
        phase_bins,
        phase_window,
    )

    assert phase_window([np.array([-0.03, 0.04])]) == pytest.approx((-0.05, 0.06))
    assert phase_window([np.linspace(-0.45, 0.45, 10)]) == (-0.5, 0.5)
    assert phase_window([]) == (-0.5, 0.5)
    phase = centred_phase(np.array([T_START, T_START + 0.25 * PERIOD, T_START + 0.75 * PERIOD]),
                          T_START, PERIOD)
    assert phase == pytest.approx([0.0, 0.25, -0.25])
    cx, cy, _ce = phase_bins(np.linspace(-0.5, 0.49, 100), np.ones(100), (-0.5, 0.5), n_bins=10)
    assert cx.size == 10 and np.all(cy == 1.0)


def test_colour_sheet(tmp_path):
    from ost_photometry.analyze.plots.lightcurve_color import plot_color_phase

    t = _times()
    v = _pulsation(t)
    path = plot_color_phase(_table(1.4 * v, v, t), str(tmp_path), source_id=3, color="B-V",
                            name="RR x", transit_time=T_START, period=PERIOD)
    assert path.exists() and path.name == "lightcurve_color_phase_RR_x_B-V.pdf"
    assert plot_color_phase(_table(v, v, t), str(tmp_path), source_id=3, color="V", name="x",
                            transit_time=T_START, period=PERIOD) is None


def test_step_colour_sheet_needs_a_period(tmp_path, monkeypatch):
    from ost_photometry.analyze.pipeline.config import PipelineConfig
    from ost_photometry.analyze.pipeline.steps import light_curve as step_module

    calls = []
    monkeypatch.setattr(step_module, "start_plot_process",
                        lambda target, args=(), kwargs=None: calls.append(kwargs))
    t = _times()
    v = _pulsation(t)
    lc = _table(1.4 * v, v, t)
    config = PipelineConfig()
    config.light_curve_color = "B-V"
    step = step_module.LightCurveStep()
    step._color_phase(lc, config, str(tmp_path), 3, "star", "?", None, None)
    assert calls == []
    step._color_phase(lc, config, str(tmp_path), 3, "star", repr(T_START), PERIOD, "P = 0.55 d (measured)")
    assert calls[0]["color"] == "B-V" and calls[0]["period"] == PERIOD
