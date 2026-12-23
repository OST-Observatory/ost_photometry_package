"""Period search on the differential light curve (Lomb–Scargle, BLS)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from ost_photometry.analyze.post_processing.period_search import (
    largest_phase_gap,
    period_results_table,
    period_series,
    period_summary,
    red_noise_beta,
    search_period,
)

SIGMA = 0.004
T_START = 2460000.0


def _times(nights=range(0, 40, 2), per_night=100, length=0.35):
    return np.concatenate([T_START + n + 0.55 + np.linspace(0.0, length, per_night) for n in nights])


def _table(t, signal, seed=1, **extra):
    rng = np.random.default_rng(seed)
    cols = {
        "id": np.full(t.size, 7),
        "filter": np.full(t.size, "V"),
        "jd": t,
        "bjd_tdb": t,
        "dmag": signal + rng.normal(0.0, SIGMA, t.size),
        "dmag_err": np.full(t.size, SIGMA),
    }
    cols.update(extra)
    return Table(cols)


def _transit(t, period=2.875, t0=T_START + 0.75, duration=0.08, depth=0.02):
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    return np.where(np.abs(phase) < 0.5 * duration, depth, 0.0)


def test_lomb_scargle_recovers_a_sinusoid_and_its_minimum():
    t = _times(range(0, 16, 2))
    period = 0.37
    tbl = _table(t, 0.05 * np.sin(2 * np.pi * (t - T_START) / period))
    r = search_period(tbl, "lombscargle")
    assert r.significant and r.fap < 1e-10
    assert abs(r.period - period) < 5e-4
    assert r.period_err > 0
    assert r.amplitude == pytest.approx(0.05, rel=0.05)
    # t0 is the faintest point: sin = 1 at phase 0.25
    phase = ((r.t0 - T_START) / period) % 1.0
    assert phase == pytest.approx(0.25, abs=0.02)
    assert "2P" in r.note
    assert r.time_scale == "bjd_tdb"


def test_clean_multi_night_period_is_not_ambiguous():
    t = _times(range(0, 16, 2))
    tbl = _table(t, 0.05 * np.sin(2 * np.pi * (t - T_START) / 0.37))
    r = search_period(tbl, "lombscargle")
    assert r.usable and not r.ambiguous and r.alias_dchi2 > 100
    assert r.red_noise_beta < 1.5 and "correlated noise" not in r.note


def test_red_noise_factor():
    rng = np.random.default_rng(3)
    t = _times(range(4))
    assert red_noise_beta(t, rng.normal(0.0, 0.01, t.size)) == pytest.approx(1.0, abs=0.3)
    night = np.floor(t - T_START - 0.5)
    trends = np.array([0.03, -0.02, 0.025, -0.03])[night.astype(int)] * (t - night - T_START - 0.72) / 0.35
    assert red_noise_beta(t, rng.normal(0.0, 0.01, t.size) + trends) > 2.0


def test_trends_and_two_short_nights_give_an_ambiguous_period():
    """Two nights of 3 h with a trend each (Clear at high airmass): the FAP is
    tiny, but other peaks fit as well once the correlated noise counts."""
    rng = np.random.default_rng(5)
    t = _times(range(2), per_night=180, length=0.125)
    night = np.floor(t - T_START - 0.5).astype(int)
    trend = np.array([0.04, -0.05])[night] * (t - T_START - night - 0.6125) / 0.125
    signal = 0.01 * np.sin(2 * np.pi * (t - T_START) / 0.13) + trend + rng.normal(0, 0.003, t.size)
    tbl = _table(t, signal)
    r = search_period(tbl, "lombscargle")
    assert r.significant and r.fap < 1e-6
    assert r.red_noise_beta > 1.5 and "correlated noise" in r.note
    assert r.ambiguous and not r.usable and "ambiguous" in r.note
    assert "period ambiguous" in period_summary(r)
    assert "third night" in r.note


def test_largest_phase_gap():
    assert largest_phase_gap(np.linspace(0.0, 1.0, 101), 1.0) == pytest.approx(0.01)
    # one night per day at the same hour, P = 0.5 d: one phase stretch
    t = np.concatenate([n + np.linspace(0.0, 0.05, 20) for n in range(5)])
    assert largest_phase_gap(t, 0.5) == pytest.approx(0.9, abs=1e-9)
    assert np.isnan(largest_phase_gap(t, 0.0))


def test_same_hour_every_night_leaves_the_cycle_uncovered():
    """1 h per night, 6 nights, P = 0.5 d: every night sees the same phase
    (and so of every daily alias above 0.3 d)."""
    t = _times(range(6), per_night=40, length=1.0 / 24.0)
    tbl = _table(t, 0.05 * np.sin(2 * np.pi * (t - T_START) / 0.5))
    r = search_period(tbl, "lombscargle", min_period=0.3)
    assert r.significant
    assert r.phase_gap > 0.5 and r.sparse
    assert not r.usable
    assert "phase coverage" in r.note
    assert "no period" in period_summary(r) or "ambiguous" in period_summary(r)


def test_one_snapshot_per_night_covers_a_long_period():
    """1 h per night over 14 nights: 0.6 d observed, but the fold on
    P = 5.3 d is covered (coverage is not the observed time)."""
    t = _times(range(14), per_night=15, length=1.0 / 24.0)
    assert largest_phase_gap(t, 5.3) < 0.25


def test_two_nights_compare_the_daily_aliases():
    """Two consecutive nights: the daily aliases lie within ±1.5 / baseline
    of the peak and are compared explicitly; 2 h per night cannot tell
    them apart."""
    t = _times(range(2), per_night=120, length=2.0 / 24.0)
    offsets = np.where(t < T_START + 1.0, 0.0, 0.015)
    tbl = _table(t, 0.1 * np.sin(2 * np.pi * (t - T_START) / 0.13) + offsets, seed=4)
    r = search_period(tbl, "lombscargle")
    assert r.significant and r.n_nights == 2
    assert 1.5 / r.baseline > 1.0
    df = abs(1.0 / r.alias_period - 1.0 / r.period)
    assert round(df) in (1, 2) and abs(df - round(df)) < 0.25
    assert r.ambiguous and not r.usable


def test_bls_recovers_a_transit():
    t = _times()
    tbl = _table(t, _transit(t))
    r = search_period(tbl, "bls", min_period=1.0, max_period=8.0)
    assert r.significant and r.sde > 7
    assert abs(r.period - 2.875) < 3 * r.period_err + 2e-3
    assert r.amplitude == pytest.approx(0.02, rel=0.2)
    assert 0.05 <= r.duration <= 0.12
    offset = ((r.t0 - (T_START + 0.75) + 0.5 * 2.875) % 2.875) - 0.5 * 2.875
    assert abs(offset) < 0.02
    assert np.isnan(r.fap)


@pytest.mark.parametrize("method", ["lombscargle", "bls"])
def test_noise_is_not_significant(method):
    t = _times()
    r = search_period(_table(t, np.zeros(t.size), seed=3), method, min_period=1.0, max_period=4.0)
    assert not r.significant


def test_flagged_points_stay_out():
    t = _times(range(0, 16, 2))
    signal = 0.05 * np.sin(2 * np.pi * (t - T_START) / 0.37)
    bad = np.zeros(t.size, dtype=bool)
    bad[::7] = True
    tbl = _table(t, np.where(bad, 1.0, signal), flag_outlier=bad,
                 flag_epoch=np.zeros(t.size, dtype=bool))
    series = period_series(tbl)
    assert series[0].size == np.count_nonzero(~bad)
    assert abs(search_period(tbl, "lombscargle").period - 0.37) < 5e-4


def test_relative_flux_fallback_and_jd_without_bjd():
    t = _times(range(0, 16, 2))
    mag = 0.05 * np.sin(2 * np.pi * (t - T_START) / 0.37)
    tbl = Table({"jd": t, "bjd_tdb": np.full(t.size, np.nan), "flux": 10 ** (-0.4 * mag),
                 "flux_err": np.full(t.size, 0.004)})
    _t, y, _e, scale = period_series(tbl)
    assert scale == "jd"
    np.testing.assert_allclose(y, mag[np.argsort(t)], atol=1e-12)
    assert abs(search_period(tbl, "lombscargle").period - 0.37) < 5e-4


def test_too_few_points_and_bad_method():
    t = _times(range(1), per_night=8)
    tbl = _table(t, np.zeros(t.size))
    assert search_period(tbl, "lombscargle") is None
    with pytest.raises(ValueError):
        search_period(tbl, "fourier")


def test_bls_on_one_night_has_no_period_range():
    t = _times(range(1), per_night=200)
    assert search_period(_table(t, _transit(t)), "bls") is None


def test_long_period_note():
    t = _times(range(0, 6, 2))
    r = search_period(_table(t, 0.05 * np.sin(2 * np.pi * (t - T_START) / 3.5)), "lombscargle",
                      max_period=6.0)
    assert "half the baseline" in r.note
    assert r.significant and not r.usable
    assert "fewer than two cycles: no period" in period_summary(r)


def test_one_night_trend_is_not_a_period():
    t = _times(range(1), per_night=150, length=0.2)
    r = search_period(_table(t, _transit(t, t0=T_START + 0.65)), "lombscargle")
    assert r.significant and not r.usable
    assert "one night only" in r.note and "daily aliases" not in r.note


def test_capped_grid_is_noted(monkeypatch):
    from ost_photometry.analyze.post_processing import period_search

    monkeypatch.setattr(period_search, "MAX_FREQUENCIES", 500)
    t = _times()
    r = search_period(_table(t, _transit(t)), "bls")
    assert r.periods.size == 500 and "coarsened" in r.note


def test_results_table_round_trip(tmp_path):
    t = _times(range(0, 16, 2))
    r = search_period(_table(t, 0.05 * np.sin(2 * np.pi * (t - T_START) / 0.37)), "lombscargle")
    tbl = period_results_table([(7, "star", "V", r)])
    path = tmp_path / "period_search.ecsv"
    tbl.write(path, format="ascii.ecsv")
    back = Table.read(path)
    assert back["period"][0] == pytest.approx(r.period)
    assert bool(back["significant"][0]) and bool(back["usable"][0])
    assert len(period_results_table([])) == 0


def test_periodogram_sheet(tmp_path):
    from ost_photometry.analyze.plots.lightcurve_period import plot_periodogram

    t = _times()
    tbl = _table(t, _transit(t))
    results = [search_period(tbl, m, min_period=2.0, max_period=4.0) for m in ("lombscargle", "bls")]
    path = plot_periodogram(tbl, str(tmp_path), source_id=7, filter_="V", name="HAT-P-x",
                            results=results, ephemeris_period=2.875)
    assert path.exists() and path.name == "periodogram_HAT-P-x_V.pdf"


def test_step_measures_and_folds_objects_without_ephemeris(tmp_path, monkeypatch):
    from ost_photometry.analyze.pipeline.config import PipelineConfig
    from ost_photometry.analyze.pipeline.steps import light_curve as step_module

    calls = []
    monkeypatch.setattr(step_module, "start_plot_process",
                        lambda target, args=(), kwargs=None: calls.append((target, args, kwargs)))
    t = _times()
    tbl = _table(t, _transit(t))
    tbl["object_name"] = "planet"
    config = PipelineConfig()
    config.light_curve_period_search = "both"
    config.light_curve_period_min, config.light_curve_period_max = 2.0, 4.0
    obj = SimpleNamespace(name="planet", correlated_id=7, period="?", transit_time="?")
    context = SimpleNamespace(filter_list=["V"])
    measured = step_module.LightCurveStep()._period_search(tbl, context, config, str(tmp_path), [obj])
    period, t0, duration, label = measured["planet"]
    assert abs(period - 2.875) < 0.02 and duration is not None
    assert "measured, bls" in label
    assert (tmp_path / "tables" / "period_search.ecsv").exists()
    assert [c[2]["name"] for c in calls] == ["planet"]

    config.light_curve_period_fold = False
    assert step_module.LightCurveStep()._period_search(tbl, context, config, str(tmp_path), [obj]) == {}
