"""Observables (FWHM, sky, x, y) in ``light_curves.ecsv`` and the residual sheet."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time
from astropy.wcs import WCS

from ost_photometry.analyze.extraction import _attach_image_observables
from ost_photometry.analyze.pipeline.bridge import (
    _merge_epoch_on_id,
    _photometry_table_from_image,
)
from ost_photometry.analyze.plots.lightcurve_residuals import plot_residuals_vs_observables
from ost_photometry.analyze.post_processing.light_curve import (
    ECLIPSE_WINDOW_PHASE,
    build_light_curves_table,
    build_light_curves_table_from_flux,
    eclipse_half_width_phase,
    observables_from_photometry_tables,
)
from ost_photometry.analyze.post_processing.residual_observables import (
    observable_residuals,
    observable_trend,
    select_check_star,
)


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [290.0, 54.8]
    w.wcs.crpix = [50.0, 50.0]
    w.wcs.cdelt = [-1e-4, 1e-4]
    return w


def _image(ids, x, fwhm, sky):
    n = len(ids)
    phot = Table(
        {
            "id": np.asarray(ids),
            "x_fit": np.asarray(x, dtype=float),
            "y_fit": np.asarray(x, dtype=float) + 1.0,
            "mags_fit": np.full(n, -10.0),
            "mags_unc": np.full(n, 0.01),
            "flux_fit": np.full(n, 1e4),
            "flux_err": np.full(n, 1e2),
        }
    )
    image = SimpleNamespace(photometry=phot, fwhm=fwhm)
    _attach_image_observables(image, sky)
    return image


def test_extraction_writes_frame_fwhm_and_sky_on_every_row():
    image = _image([0, 1, 2], [10.0, 20.0, 30.0], fwhm=3.5, sky=np.float64(812.0))
    assert np.all(image.photometry["fwhm_image"] == 3.5)
    assert np.all(image.photometry["sky_background"] == 812.0)
    image = SimpleNamespace(photometry=Table({"id": [0]}), fwhm=None)
    _attach_image_observables(image, None)
    assert np.isnan(image.photometry["fwhm_image"][0])
    assert np.isnan(image.photometry["sky_background"][0])


def test_bridge_keeps_observables_of_every_filter_by_id():
    v = _photometry_table_from_image(_image([0, 1, 2], [10.0, 20.0, 30.0], 3.0, 100.0), "V", _wcs())
    # B lists the ids in another order and misses id 1.
    b = _photometry_table_from_image(_image([2, 0], [31.0, 11.0], 4.0, 200.0), "B", _wcs())
    merged = _merge_epoch_on_id({"V": v, "B": b}, "V", ["V", "B"], {"V": 1.1, "B": 1.2})
    np.testing.assert_allclose(merged["x_fit_V"], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(merged["x_fit_B"], [11.0, np.nan, 31.0])
    np.testing.assert_allclose(merged["y_fit_B"], [12.0, np.nan, 32.0])
    np.testing.assert_allclose(merged["fwhm_image_B"], [4.0, np.nan, 4.0])
    np.testing.assert_allclose(merged["sky_background_V"], [100.0, 100.0, 100.0])


def _epoch_table(n_ep: int = 6) -> Table:
    rows: dict[str, list] = {k: [] for k in (
        "id", "epoch_id", "ra", "dec", "observation_jd", "airmass_V", "airmass_B",
        "mag_cal_V", "err_cal_V", "mag_cal_B", "err_cal_B",
        "x_fit_V", "y_fit_V", "fwhm_image_V", "sky_background_V",
        "x_fit_B", "y_fit_B", "fwhm_image_B", "sky_background_B",
    )}
    for eid in range(n_ep):
        for sid in range(3):
            rows["id"].append(sid)
            rows["epoch_id"].append(f"epoch_{eid:03d}")
            rows["ra"].append(290.0)
            rows["dec"].append(54.8)
            rows["observation_jd"].append(2459000.4 + 0.02 * eid)
            rows["airmass_V"].append(1.1 + 0.05 * eid)
            rows["airmass_B"].append(1.12 + 0.05 * eid)
            for f, off in (("V", 0.0), ("B", 0.35)):
                rows[f"mag_cal_{f}"].append(12.0 + off + 0.1 * sid)
                rows[f"err_cal_{f}"].append(0.01)
                rows[f"x_fit_{f}"].append(100.0 * sid + eid + (0.5 if f == "B" else 0.0))
                rows[f"y_fit_{f}"].append(50.0 * sid + eid)
                rows[f"fwhm_image_{f}"].append(3.0 + 0.1 * eid + (1.0 if f == "B" else 0.0))
                rows[f"sky_background_{f}"].append(500.0 + 10.0 * eid)
    return Table(rows)


def test_light_curve_rows_carry_their_filters_observables():
    tbl = build_light_curves_table(_epoch_table(), ["V", "B"], color="B-V")
    filt = np.asarray(tbl["filter"]).astype(str)
    ids = np.asarray(tbl["id"]).astype(int)
    for col in ("fwhm", "sky", "x", "y"):
        assert col in tbl.colnames
    v1 = tbl[(filt == "V") & (ids == 1)]
    b1 = tbl[(filt == "B") & (ids == 1)]
    np.testing.assert_allclose(v1["x"], 100.0 + np.arange(6))
    np.testing.assert_allclose(b1["x"], 100.5 + np.arange(6))
    np.testing.assert_allclose(b1["fwhm"], 4.0 + 0.1 * np.arange(6))
    np.testing.assert_allclose(v1["sky"], 500.0 + 10.0 * np.arange(6))
    colour = tbl[filt == "B-V"]
    assert len(colour) > 0
    for col in ("fwhm", "sky", "x", "y"):
        assert np.all(np.isnan(np.asarray(colour[col], dtype=float)))


def test_old_tables_use_reference_xy_only_for_the_reference_filter():
    old = _epoch_table()
    old["x"] = old["x_fit_V"]
    old["y"] = old["y_fit_V"]
    for f in ("V", "B"):
        for name in ("x_fit", "y_fit", "fwhm_image", "sky_background"):
            old.remove_column(f"{name}_{f}")
    meta = {f"epoch_{k:03d}": {"reference_filter": "V"} for k in range(6)}
    tbl = build_light_curves_table(old, ["V", "B"], epoch_meta=meta)
    filt = np.asarray(tbl["filter"]).astype(str)
    assert np.all(np.isfinite(np.asarray(tbl["x"][filt == "V"], dtype=float)))
    assert np.all(np.isnan(np.asarray(tbl["x"][filt == "B"], dtype=float)))
    assert np.all(np.isnan(np.asarray(tbl["fwhm"], dtype=float)))


def test_flux_fallback_observables_follow_ids():
    t0 = Table({"id": [5, 7], "x_fit": [1.0, 2.0], "y_fit": [3.0, 4.0],
                "fwhm_image": [3.0, 3.0], "sky_background": [10.0, 10.0]})
    # id 7 twice: ambiguous, stays NaN; id 9 is not a light-curve column.
    t1 = Table({"id": [7, 7, 5, 9], "x_fit": [8.0, 8.5, 6.0, 0.0], "y_fit": [0.0, 0.0, 0.0, 0.0],
                "fwhm_image": [4.0] * 4, "sky_background": [20.0] * 4})
    obs = observables_from_photometry_tables([t0, None, t1], np.array([5, 7]))
    np.testing.assert_allclose(obs["x"], [[1.0, 2.0], [np.nan, np.nan], [6.0, np.nan]])
    np.testing.assert_allclose(obs["fwhm"][:, 0], [3.0, np.nan, 4.0])

    flux = np.ones((3, 2))
    tbl = build_light_curves_table_from_flux(
        flux, 0.01 * flux, Time(2459000.4 + 0.01 * np.arange(3), format="jd"), "Clear",
        source_ids=np.array([5, 7]), observables=obs,
    )
    row = tbl[(np.asarray(tbl["id"]) == 5)]
    np.testing.assert_allclose(row["sky"], [10.0, np.nan, 20.0])


def _differential_rows(n: int = 40, *, sky_slope: float = 2e-5, seed: int = 3) -> Table:
    rng = np.random.default_rng(seed)
    jd = 2459000.3 + np.linspace(0.0, 0.25, n)
    jd[n // 2 :] += 1.0  # second night
    sky = rng.uniform(300.0, 1500.0, n)
    fwhm = rng.uniform(2.5, 5.0, n)
    dmag = sky_slope * sky + rng.normal(0.0, 0.002, n)
    dmag[n // 2 :] += 0.05  # night offset must drop out
    tbl = Table(
        {
            "id": np.zeros(n, dtype=int),
            "filter": np.full(n, "V"),
            "jd": jd,
            "bjd_tdb": jd,
            "night_id": np.floor(jd - 0.5).astype(int),
            "airmass": np.linspace(1.1, 1.6, n),
            "fwhm": fwhm,
            "sky": sky,
            "x": rng.uniform(0, 100, n),
            "y": np.full(n, 50.0),
            "dmag": dmag,
            "dmag_err": np.full(n, 0.002),
            "flag_outlier": np.zeros(n, dtype=bool),
            "flag_epoch": np.zeros(n, dtype=bool),
        }
    )
    return tbl


def test_residuals_recover_injected_sky_trend_not_seeing():
    tbl = _differential_rows()
    tbl["dmag"][3] += 1.0
    tbl["flag_epoch"][3] = True
    res = observable_residuals(tbl)
    assert res.kind == "differential"
    assert not res.used[3]
    sky_trend = observable_trend(tbl["sky"], res.residual, res.used)
    assert sky_trend.slope_low < 2e-5 < sky_trend.slope_high
    assert sky_trend.p_value < 1e-6
    fwhm_trend = observable_trend(tbl["fwhm"], res.residual, res.used)
    assert fwhm_trend.slope_low < 0.0 < fwhm_trend.slope_high
    # constant observable: no trend
    assert observable_trend(tbl["y"], res.residual, res.used) is None


def test_transit_duration_narrows_the_eclipse_window():
    period = 2.8753172
    assert eclipse_half_width_phase(period) == ECLIPSE_WINDOW_PHASE
    assert eclipse_half_width_phase(period, "?") == ECLIPSE_WINDOW_PHASE
    # T14 = 1.85 h: half of it plus 15 min on each side.
    hw = eclipse_half_width_phase(period, 1.85 / 24.0) * period * 24.0
    assert abs(hw - (0.925 + 0.25)) < 1e-9
    # long eclipses: 10 % margin, never more than a quarter period
    assert abs(eclipse_half_width_phase(10.0, 1.0) - 0.06) < 1e-12
    assert eclipse_half_width_phase(1.0, 5.0) == 0.25


def test_transit_window_covering_the_night_leaves_a_note_and_a_duration_fixes_it():
    tbl = _differential_rows(sky_slope=0.0)
    t = np.asarray(tbl["bjd_tdb"])
    night1 = t < t[0] + 0.5
    t0 = float(np.median(t[night1]))
    # default window (±0.05 × 2.875 d = ±3.5 h) covers the 6 h night
    res = observable_residuals(tbl, {0: (2.8753172, t0)})
    assert not np.any(res.used[night1])
    assert np.all(np.isfinite(res.residual[night1]))
    # 1 h transit: only ±(0.5 h + 15 min) stays out
    res = observable_residuals(tbl, {0: (2.8753172, t0, 1.0 / 24.0)})
    hours = np.abs(t - t0) * 24.0
    assert not np.any(res.used & (hours < 0.75))
    assert np.all(res.used[night1 & (hours > 0.76)])

    one_night = tbl[night1]
    res = observable_residuals(one_night, {0: (2.8753172, t0)})
    assert not np.any(res.used)
    assert "transit_duration" in res.note


def test_observation_reads_transit_durations():
    from ost_photometry.analyze.observation import Observation

    obs = Observation(
        object_names=["a", "b"], ra_objects=["07:27:39.95", "07:27:40"],
        dec_objects=["+24:20:11.5", "+24:20:00"], ra_unit="hourangle", dec_unit="deg",
        periods=[2.875, 1.0], transit_times=["2459000.5", "?"], transit_durations=[1.85, "?"],
    )
    assert obs.objects_of_interest[0].transit_duration == 1.85
    assert obs.objects_of_interest[1].transit_duration is None



def test_observation_without_position_says_how_to_fix(monkeypatch):
    import pytest
    from astropy.coordinates import name_resolve

    from ost_photometry.analyze import observation as observation_module

    def fail(name):
        raise name_resolve.NameResolveError(f"Could not resolve {name!r} (Simbad: down)")

    monkeypatch.setattr(observation_module, "resolve_name", fail)
    with pytest.raises(ValueError, match="ra_object / dec_object"):
        observation_module.Observation(object_names=["Gaia DR3 1"])
    with pytest.raises(ValueError, match="resolve_names=True"):
        observation_module.Observation(object_names=["x"], resolve_names=False)


def _check_star_table() -> Table:
    rng = np.random.default_rng(5)
    n = 30
    rows = []
    # id: (mag_inst, scatter, is_ensemble)
    stars = {0: (-10.0, 0.01, False), 1: (-10.3, 0.002, True), 2: (-10.2, 0.004, False),
             3: (-9.8, 0.002, False), 4: (-12.0, 0.001, False), 5: (-10.1, 0.003, False)}
    for sid, (m, sc, ens) in stars.items():
        for k in range(n):
            d = rng.normal(0.0, sc)
            if sid == 3 and k < n // 2:
                d = np.nan  # quiet but covers only half of the epochs
            rows.append((sid, "V", m + d if np.isfinite(d) else m, d, 0.002, ens))
    tbl = Table(rows=rows, names=("id", "filter", "mag_inst", "dmag", "dmag_err", "is_ensemble"))
    tbl["flag_outlier"] = False
    return tbl


def test_check_star_is_quiet_similar_and_outside_the_ensemble():
    tbl = _check_star_table()
    # 1 is in the ensemble, 3 lacks coverage, 4 is 2 mag brighter: 5 beats 2
    assert select_check_star(tbl, "V", 0) == 5
    assert select_check_star(tbl, "V", 0, exclude={5}) == 2
    assert select_check_star(tbl, "B", 0) is None
    tbl.remove_column("dmag")
    assert select_check_star(tbl, "V", 0) is None


def test_eclipse_window_points_do_not_set_the_nightly_median():
    tbl = _differential_rows(sky_slope=0.0)
    period, t0 = 0.5, float(tbl["bjd_tdb"][5])
    res = observable_residuals(tbl, {0: (period, t0)})
    assert not res.used[5]
    assert np.count_nonzero(res.used) < len(tbl)


def test_no_differential_product_gives_no_residuals():
    tbl = _differential_rows()
    tbl.remove_columns(["dmag", "dmag_err"])
    tbl["quantity"] = "magnitude"
    tbl["flux"] = np.nan
    tbl["flux_err"] = np.nan
    assert observable_residuals(tbl) is None


def test_residual_sheet_is_written(tmp_path):
    tbl = _differential_rows()
    tbl["fwhm"][:] = np.nan  # a panel without data must not break the sheet
    paths = plot_residuals_vs_observables(
        tbl, str(tmp_path), filter_="V", ooi_ids=[(0, "HAT-P-20")], file_type="png",
    )
    assert len(paths) == 1
    assert paths[0].is_file()
    assert paths[0].name == "residuals_vs_observables_HAT-P-20_V.png"


def test_residual_sheet_with_check_star_and_covered_transit(tmp_path):
    ooi = _differential_rows()
    check = _differential_rows(sky_slope=0.0, seed=4)
    check["id"] = 1
    lc = vstack([ooi, check])
    lc["mag_inst"] = -10.0
    lc["is_ensemble"] = False
    t0 = float(np.median(np.asarray(ooi["bjd_tdb"])[:20]))
    paths = plot_residuals_vs_observables(
        lc, str(tmp_path), filter_="V", ooi_ids=[(0, "star")], file_type="png",
        ephemerides={0: (2.8753172, t0)},
    )
    assert len(paths) == 1 and paths[0].is_file()
