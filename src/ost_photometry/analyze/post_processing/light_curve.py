"""Light curve preparation from calibrated tables and time series."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, match_coordinates_sky
from astropy.table import Table, vstack
from astropy.time import Time
from astropy.timeseries import TimeSeries

from ... import terminal_output
from ...output_layout import tables_dir

LightCurveQuantity = Literal["magnitude", "flux"]
LightCurveCalibrationRows = Literal["auto", "transformed", "simple"]


def epoch_native_flux_err_columns(tbl: Table, filter_: str) -> tuple[str, str] | None:
    """``(flux_col, flux_err_col)`` for extracted flux in epoch-native tables."""
    for base_a, base_b in (
        (f"flux_inst_{filter_}", f"flux_err_inst_{filter_}"),
        (f"flux_{filter_}", f"flux_err_{filter_}"),
    ):
        if base_a in tbl.colnames and base_b in tbl.colnames:
            return base_a, base_b
    return None


def epoch_native_mag_err_columns(tbl: Table, filter_: str) -> tuple[str, str] | None:
    """
    Return ``(mag_column, err_column)`` for epoch-native rows.

    Prefers ``mag_cal_<filter>`` when present; otherwise ``mag_inst_<filter>``
    (instrumental-only tables from the pipeline).
    """
    mc, ec = f"mag_cal_{filter_}", f"err_cal_{filter_}"
    if mc in tbl.colnames and ec in tbl.colnames:
        return mc, ec
    mi, ei = f"mag_inst_{filter_}", f"err_inst_{filter_}"
    if mi in tbl.colnames and ei in tbl.colnames:
        return mi, ei
    return None


def epoch_native_instrumental_columns(
    tbl: Table,
    filter_: str,
) -> tuple[str, str, LightCurveQuantity] | None:
    """Instrumental ``(value, error, kind)`` columns for ``filter_``.

    Instrumental-only tables carry ``mag_inst_*``; calibrated tables keep the
    instrumental input of the calibration as ``mag_*`` / ``err_*``. Flux
    columns are the last resort. No zero point or catalog term is in these.
    """
    for mag_c, err_c in (
        (f"mag_inst_{filter_}", f"err_inst_{filter_}"),
        (f"mag_{filter_}", f"err_{filter_}"),
    ):
        if mag_c in tbl.colnames and err_c in tbl.colnames:
            return mag_c, err_c, "magnitude"
    flux_cols = epoch_native_flux_err_columns(tbl, filter_)
    if flux_cols is not None:
        return flux_cols[0], flux_cols[1], "flux"
    return None


def instrumental_mag_from_flux(flux, flux_err) -> tuple[np.ndarray, np.ndarray]:
    """``-2.5 log10(flux)`` and its error; NaN where ``flux <= 0``."""
    f = np.asarray(flux, dtype=float)
    fe = np.abs(np.asarray(flux_err, dtype=float))
    ok = np.isfinite(f) & (f > 0)
    mag = np.full(f.shape, np.nan)
    err = np.full(f.shape, np.nan)
    mag[ok] = -2.5 * np.log10(f[ok])
    err[ok] = 2.5 / np.log(10.0) * fe[ok] / f[ok]
    return mag, err


def point_and_common_errors(tbl: Table, name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """``(mag_err, mag_err_sys)`` of a light curve from the calibrated table.

    ``mag_err`` is what changes from point to point (``err_cal_rand`` ⊕
    ``err_cal_epoch``), ``mag_err_sys`` the offset common to all points that
    share the calibrators (``err_cal_common``). ``name`` is a filter or a
    colour index (``B-V``). ``None`` without the split columns.
    """
    cols = [f"err_cal_rand_{name}", f"err_cal_epoch_{name}", f"err_cal_common_{name}"]
    if any(c not in tbl.colnames for c in cols):
        return None
    rand, epoch, common = (np.abs(np.asarray(tbl[c].ravel(), dtype=float)) for c in cols)
    return np.hypot(rand, epoch), common


def epoch_has_catalog_calibrated_mags(tbl: Table, filter_: str) -> bool:
    """True if ``tbl`` has ``mag_cal_<filter>`` / ``err_cal_<filter>``."""
    mc, ec = f"mag_cal_{filter_}", f"err_cal_{filter_}"
    return mc in tbl.colnames and ec in tbl.colnames


def is_epoch_native_photometry_table(
    data: Table,
    filter_: str,
    *,
    quantity: LightCurveQuantity = "magnitude",
) -> bool:
    """True if ``data`` has per-epoch rows with mag or flux columns for ``filter_``."""
    if not isinstance(data, Table):
        return False
    if "epoch_id" not in data.colnames or "id" not in data.colnames:
        return False
    if quantity == "flux":
        return epoch_native_flux_err_columns(data, filter_) is not None
    return epoch_native_mag_err_columns(data, filter_) is not None


def _subset_drop_simple_when_transformed_same_jd(
    sub: Table,
    epoch_meta: dict | None,
    filter_: str,
) -> Table:
    """
    For one source, drop ``epoch_*_simple`` rows when another row has the same JD
    and a non-``_simple`` ``epoch_id`` (transformed calibration).

    Uses ``observation_jd`` / ``jd`` columns when present, else ``epoch_meta``.
    Keeps ``*_simple``-only tables (``apply_transformation=False``) unchanged.
    """
    if len(sub) == 0:
        return sub
    eid_col = np.asarray(sub["epoch_id"]).astype(str)
    n = len(sub)
    jds = _row_jds_from_table(sub, epoch_meta, filter_)
    drop = np.zeros(n, dtype=bool)
    simple_rows = [i for i in range(n) if str(eid_col[i]).endswith("_simple")]
    trans_rows = [i for i in range(n) if not str(eid_col[i]).endswith("_simple")]
    for i in simple_rows:
        if not np.isfinite(jds[i]):
            continue
        for j in trans_rows:
            if not np.isfinite(jds[j]):
                continue
            if np.isclose(jds[i], jds[j], rtol=0.0, atol=1e-9):
                drop[i] = True
                break
    if not np.any(drop):
        return sub
    return sub[~drop]


def _subset_for_calibration_row_mode(
    sub: Table,
    mode: LightCurveCalibrationRows,
    epoch_meta: dict | None,
    filter_: str,
) -> Table:
    """Select transformed-only, simple-only, or auto-deduplicated rows."""
    if len(sub) == 0:
        return sub
    eid = np.asarray(sub["epoch_id"]).astype(str)
    if mode == "auto":
        return _subset_drop_simple_when_transformed_same_jd(sub, epoch_meta, filter_)
    if mode == "transformed":
        keep = np.array([not str(s).endswith("_simple") for s in eid], dtype=bool)
        if not np.any(keep):
            return sub
        return sub[keep]
    if mode == "simple":
        keep = np.array([str(s).endswith("_simple") for s in eid], dtype=bool)
        if not np.any(keep):
            return sub
        return sub[keep]
    return sub


def epoch_native_flux_matrix_for_pipeline_normalization(
    tbl: Table,
    filter_: str,
    epoch_meta: dict | None,
    calibration_rows: LightCurveCalibrationRows,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a dense ``(n_epochs, n_sources)`` flux matrix from an epoch-native table.

    Rows are ordered by sorted unique JD; columns by sorted unique correlated ``id``.
    Missing ``(epoch, id)`` cells are ``0`` (ignored by
    :func:`~ost_photometry.analyze.post_processing.differential_light_curve.relative_flux_light_curves`).
    """
    cols = epoch_native_flux_err_columns(tbl, filter_)
    if cols is None:
        raise ValueError(
            f"epoch_native_flux_matrix_for_pipeline_normalization: no flux columns "
            f"for filter {filter_!r} (need flux_inst_* / flux_err_inst_* or flux_* / flux_err_*)."
        )
    val_col, err_col = cols
    uid = np.unique(np.asarray(tbl["id"]).astype(int))
    parts: list[Table] = []
    for sid in uid:
        m = np.asarray(tbl["id"]).astype(int) == int(sid)
        sub = _subset_for_calibration_row_mode(
            tbl[m], calibration_rows, epoch_meta, filter_
        )
        if len(sub) > 0:
            parts.append(sub)
    if not parts:
        raise ValueError(
            "epoch_native_flux_matrix_for_pipeline_normalization: no rows after "
            "calibration_rows filtering."
        )
    stacked = vstack(parts)
    nrows = len(stacked)
    jds = _row_jds_from_table(stacked, epoch_meta, filter_)
    if not np.any(np.isfinite(jds)):
        raise ValueError(
            "epoch_native_flux_matrix_for_pipeline_normalization: no finite JDs "
            "(need observation_jd / jd or epoch_meta)."
        )
    finite_j = jds[np.isfinite(jds)]
    unique_jds = np.sort(np.unique(finite_j))
    id_list = np.sort(uid)
    n_ep, n_src = len(unique_jds), len(id_list)
    flux_m = np.zeros((n_ep, n_src), dtype=float)
    err_m = np.zeros((n_ep, n_src), dtype=float)
    row_ids = np.asarray(stacked["id"]).astype(int)
    vals = np.asarray(stacked[val_col], dtype=float)
    errs = np.abs(np.asarray(stacked[err_col], dtype=float))
    atol = max(1e-9, np.finfo(float).eps * max(1.0, np.max(np.abs(unique_jds))))
    for i in range(nrows):
        jd = float(jds[i])
        if not np.isfinite(jd):
            continue
        ei = int(np.searchsorted(unique_jds, jd))
        if ei >= n_ep or not np.isclose(unique_jds[ei], jd, rtol=0.0, atol=atol):
            continue
        ci = int(np.searchsorted(id_list, row_ids[i]))
        if ci >= n_src or id_list[ci] != row_ids[i]:
            continue
        flux_m[ei, ci] = vals[i]
        err_m[ei, ci] = errs[i]
    return flux_m, err_m, unique_jds, id_list


def object_id_from_epoch_native_sky(
    tbl: Table,
    coord: SkyCoord,
    *,
    max_sep: u.Quantity = 5 * u.arcsec,
) -> int:
    """
    Resolve ``id`` by nearest sky position (median ``ra``/``dec`` per ``id`` in ``tbl``).

    Parameters
    ----------
    tbl
        Epoch-native table with ``id``, ``ra``, ``dec`` (degrees, ICRS-style).
    coord
        Target position (any frame; compared after transformation to ICRS).
    max_sep
        Match rejected if the nearest neighbour exceeds this on-sky separation.
    """
    if len(tbl) == 0:
        raise ValueError("object_id_from_epoch_native_sky: empty table")
    for col in ("id", "ra", "dec"):
        if col not in tbl.colnames:
            raise ValueError(
                f"object_id_from_epoch_native_sky: table missing column {col!r}"
            )
    ids_u = np.unique(np.asarray(tbl["id"]).astype(int))
    id_list: list[int] = []
    ra_list: list[float] = []
    dec_list: list[float] = []
    for sid in ids_u:
        m = np.asarray(tbl["id"]).astype(int) == int(sid)
        ra_m = float(np.nanmedian(np.asarray(tbl["ra"][m], dtype=float)))
        dec_m = float(np.nanmedian(np.asarray(tbl["dec"][m], dtype=float)))
        id_list.append(int(sid))
        ra_list.append(ra_m)
        dec_list.append(dec_m)
    cat = SkyCoord(
        ra=np.asarray(ra_list) * u.deg,
        dec=np.asarray(dec_list) * u.deg,
        frame="icrs",
    )
    c = coord.icrs
    if not c.isscalar:
        c = c[0]
    idx, sep2d, _d3d = match_coordinates_sky(c, cat)
    j = int(np.asarray(idx).ravel()[0])
    s = sep2d.ravel()[0]
    if s > max_sep:
        raise ValueError(
            f"No table source within {max_sep}: nearest separation is {s.to(u.arcsec)}"
        )
    terminal_output.print_to_terminal(
        f"Sky match: id={id_list[j]} (offset {s.to(u.arcsec).value:.3f} arcsec)",
        style_name="INFO",
    )
    return id_list[j]


def attach_observation_jd_column(
    tbl: Table,
    epoch_meta: dict,
    ref_filter: str,
) -> Table:
    """
    Add the observation times per row from ``epoch_meta`` and ``epoch_id``.

    ``observation_jd_<f>`` holds the mid-exposure JD of filter ``f`` (the
    frames of one epoch are taken at different times); ``observation_jd``
    is the epoch time of ``ref_filter``. Enables standalone light-curve
    plotting from ECSV without a full
    :class:`~ost_photometry.analyze.analyze.Observation`.
    """
    if len(tbl) == 0 or "epoch_id" not in tbl.colnames:
        return tbl
    out = tbl.copy()
    eids = np.asarray(out["epoch_id"]).astype(str)
    filters = set()
    for meta in (epoch_meta or {}).values():
        filters.update((meta.get("jd_by_filter") or meta.get("filter_jds") or {}).keys())
    for filter_ in sorted(filters):
        col = f"observation_jd_{filter_}"
        if col not in out.colnames:
            out[col] = np.asarray([_epoch_filter_jd(epoch_meta, eid, filter_) for eid in eids], dtype=float)
    if "observation_jd" not in out.colnames:
        jds = [_epoch_filter_jd(epoch_meta, eid, ref_filter) for eid in eids]
        out["observation_jd"] = np.asarray(jds, dtype=float)
    return out


def save_calibration_epoch_meta_json(meta: dict, path: str | Path) -> None:
    """Write ``calibration_epoch_meta``-style dict as JSON (for offline light curves)."""
    Path(path).write_text(
        json.dumps(_json_safe(meta), indent=2),
        encoding="utf-8",
    )


def write_epoch_meta_json(output_dir: str | Path, meta: dict | None) -> Path | None:
    """Write ``tables/epoch_meta.json`` when ``meta`` is non-empty."""
    if not meta:
        return None
    path = tables_dir(output_dir) / "epoch_meta.json"
    save_calibration_epoch_meta_json(meta, path)
    return path


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if obj is None or isinstance(obj, str | int | float | bool):
        return obj
    return str(obj)


def load_calibration_epoch_meta_json(path: str | Path) -> dict:
    """Load JSON written by :func:`save_calibration_epoch_meta_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _row_jds_from_table(
    sub: Table,
    epoch_meta: dict | None,
    filter_: str,
) -> np.ndarray:
    """Per-row JDs of ``filter_``.

    Order: the filter's own column ``observation_jd_<f>``, then
    ``jd_by_filter`` of ``epoch_meta``, then the epoch columns
    ``observation_jd`` / ``jd`` / ``time_jd`` (the reference filter's time:
    a non-reference filter is off by the time between its frame and the
    reference frame of the epoch).
    """
    own = f"observation_jd_{filter_}"
    if own in sub.colnames:
        arr = np.asarray(sub[own], dtype=float)
        if np.any(np.isfinite(arr)):
            return arr
    if epoch_meta and "epoch_id" in sub.colnames:
        arr = np.array([_epoch_filter_jd(epoch_meta, eid, filter_)
                        for eid in np.asarray(sub["epoch_id"]).astype(str)], dtype=float)
        if np.all(np.isfinite(arr)):
            return arr
    for col in ("observation_jd", "jd", "time_jd"):
        if col in sub.colnames:
            arr = np.asarray(sub[col], dtype=float)
            if np.any(np.isfinite(arr)):
                return arr
    eid_col = np.asarray(sub["epoch_id"]).astype(str)
    return np.array(
        [_epoch_filter_jd(epoch_meta, eid, filter_) for eid in eid_col],
        dtype=float,
    )


def _epoch_filter_jd(epoch_meta: dict | None, epoch_id: str, filter_: str) -> float:
    if not epoch_meta:
        return float("nan")
    meta = epoch_meta.get(epoch_id)
    if meta is None:
        meta = epoch_meta.get(str(epoch_id))
    if meta is None:
        return float("nan")
    jd_by_filter = meta.get("jd_by_filter") or meta.get("filter_jds") or {}
    jd = jd_by_filter.get(filter_)
    if jd is None:
        return float("nan")
    return float(jd)


def prepare_time_series_epoch_native(
    data: Table,
    filter_: str,
    source_id: int,
    epoch_meta: dict | None,
    *,
    quantity: LightCurveQuantity = "magnitude",
    calibration_rows: LightCurveCalibrationRows = "auto",
) -> tuple[np.ndarray, np.ndarray, Time]:
    """
    Build magnitude or flux arrays and observation times for one correlated source.

    Rows are filtered by ``id == source_id``, optionally restricted to transformed or
    simple ``epoch_id`` rows, sorted by JD. JDs come from ``observation_jd`` / ``jd``
    columns when present, otherwise from ``epoch_meta``.

    Returns
    -------
    values, errs, times
        Per-epoch magnitudes **or** flux (``quantity``), matching uncertainties, and JD times.
    """
    if quantity == "flux":
        cols = epoch_native_flux_err_columns(data, filter_)
    else:
        cols = epoch_native_mag_err_columns(data, filter_)
    if cols is None:
        return np.array([]), np.array([]), Time([], format="jd")
    val_col, err_col = cols
    ids = np.asarray(data["id"])
    mask = ids == int(source_id)
    sub = data[mask]
    if len(sub) == 0:
        return np.array([]), np.array([]), Time([], format="jd")

    sub = _subset_for_calibration_row_mode(sub, calibration_rows, epoch_meta, filter_)
    if len(sub) == 0:
        return np.array([]), np.array([]), Time([], format="jd")

    values = np.asarray(sub[val_col].ravel(), dtype=float)
    errs = np.abs(np.asarray(sub[err_col].ravel(), dtype=float))

    jds = _row_jds_from_table(sub, epoch_meta, filter_)
    valid = np.isfinite(jds)
    if not np.any(valid):
        terminal_output.print_to_terminal(
            f"No valid JDs (need ``observation_jd``/``jd`` column or "
            f"``calibration_epoch_meta``) for filter {filter_!r}, "
            f"source id {source_id}. Skipping light curve.",
            style_name="WARNING",
        )
        return np.array([]), np.array([]), Time([], format="jd")
    if not np.all(valid):
        values = values[valid]
        errs = errs[valid]
        jds = jds[valid]

    finite_val = np.isfinite(values) & np.isfinite(errs)
    if not np.any(finite_val):
        q = "flux" if quantity == "flux" else "magnitudes"
        terminal_output.print_to_terminal(
            f"No finite {q} for light curve: filter {filter_!r}, "
            f"source id {source_id}.",
            style_name="WARNING",
        )
        return np.array([]), np.array([]), Time([], format="jd")
    if not np.all(finite_val):
        n_drop = int(np.sum(~finite_val))
        terminal_output.print_to_terminal(
            f"Dropping {n_drop} row(s) with non-finite values for filter {filter_!r} "
            f"(source id {source_id}).",
            style_name="INFO",
        )
        values = values[finite_val]
        errs = errs[finite_val]
        jds = jds[finite_val]

    order = np.argsort(jds, kind="stable")
    jds = jds[order]
    values = values[order]
    errs = errs[order]
    return values, errs, Time(jds, format="jd")


def mk_time_series_flux(
    observation_times: Time,
    flux: np.ndarray,
    flux_errors: np.ndarray,
    filter_: str,
) -> TimeSeries:
    """Build a :class:`~astropy.timeseries.TimeSeries` for extracted flux."""
    fe = np.abs(np.asarray(flux_errors, dtype=float))
    col = f"flux_{filter_}"
    return TimeSeries(
        time=observation_times,
        data={
            col: np.asarray(flux, dtype=float) << u.one,
            f"{col}_err": fe << u.one,
        },
    )


def mk_time_series(
        observation_times: Time, magnitudes: np.ndarray,
        magnitude_errors: np.ndarray, filter_: str) -> TimeSeries:
    """
    Make a time series object

    Parameters
    ----------
    observation_times
        Observation times

    magnitudes
        Object magnitudes

    magnitude_errors
        Object uncertainties

    filter_
        Filter

    Returns
    -------
    ts
    """
    mag_errs = np.abs(np.asarray(magnitude_errors, dtype=float))
    ts = TimeSeries(
        time=observation_times,
        data={
            filter_: magnitudes << u.mag,
            filter_ + '_err': mag_errs << u.mag,
        }
    )
    return ts


LIGHT_CURVES_FILENAME = "light_curves.ecsv"
#: Per-filter differential columns (``differential_light_curve``); colour
#: rows leave them empty.
DIFFERENTIAL_FLOAT_COLUMNS = (
    "ens_offset",
    "ens_offset_err",
    "ens_scatter",
    "dmag",
    "dmag_err",
    "dflux",
    "dflux_err",
)
CALIBRATOR_STATS_FILENAME = "calibrator_lc_stats.ecsv"
JD_MINUS_OFFSET = 2450000.0


def _as_positive_period(period) -> float | None:
    if period is None or period == "?":
        return None
    try:
        val = float(period)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 0.0:
        return None
    return val


def night_id_from_jd(jd) -> np.ndarray:
    """Night index: ``floor(JD)``, the integer JD of the noon (UT) before the night.

    JD starts at noon UT, so evening and morning of one night share the same
    integer part for sites from about 60° W to 90° E (Europe, Africa, the
    Americas). ``floor(JD - 0.5)`` would change at midnight UT and split a
    European night in two. ``-1`` marks a missing JD.
    """
    arr = np.asarray(jd, dtype=float)
    out = np.full(arr.shape, -1, dtype=np.int64)
    ok = np.isfinite(arr)
    out[ok] = np.floor(arr[ok]).astype(np.int64)
    return out


def _with_night_ids(tbl: Table) -> Table:
    """Copy with ``night_id`` recomputed from ``jd``.

    Tables written before the night boundary moved to noon UT carry ids that
    split nights at midnight UT; the id is a pure function of ``jd``.
    """
    out = tbl.copy()
    out["night_id"] = night_id_from_jd(np.asarray(out["jd"], dtype=float))
    return out


def excess_rms(values, errors) -> float:
    """
    Scatter beyond photometric noise: ``sqrt(max(0, RMS^2 - mean(err^2)))``.

    The RMS (``ddof=1``, about the mean) and the mean error variance use the
    same points; ``mean(err²)`` is the expected variance for heteroscedastic
    errors (the median error underrates it). Returns 0 with fewer than two
    points.
    """
    y = np.asarray(values, dtype=float)
    e = np.abs(np.asarray(errors, dtype=float))
    if e.shape != y.shape:
        e = np.full(y.shape, float(np.nanmedian(e)) if e.size else np.nan)
    ok = np.isfinite(y)
    if int(np.count_nonzero(ok)) < 2:
        return 0.0
    var = float(np.var(y[ok], ddof=1))
    e_ok = e[ok & np.isfinite(e)]
    mean_e2 = float(np.mean(e_ok**2)) if e_ok.size else 0.0
    return float(np.sqrt(max(0.0, var - mean_e2)))


def _airmass_for_rows(
    sub: Table,
    epoch_meta: dict | None,
    filter_: str,
) -> np.ndarray:
    col_f = f"airmass_{filter_}"
    if col_f in sub.colnames:
        return np.asarray(sub[col_f], dtype=float)
    if "airmass" in sub.colnames:
        return np.asarray(sub["airmass"], dtype=float)
    n = len(sub)
    out = np.full(n, np.nan, dtype=float)
    if not epoch_meta or "epoch_id" not in sub.colnames:
        return out
    eids = np.asarray(sub["epoch_id"]).astype(str)
    for i, eid in enumerate(eids):
        meta = epoch_meta.get(eid)
        if meta is None:
            meta = epoch_meta.get(str(eid))
        if not meta:
            continue
        ams = meta.get("airmasses") or {}
        val = ams.get(filter_)
        if val is None:
            continue
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            out[i] = fv
    return out


#: Per-row observables for residual diagnostics (``light_curves.ecsv`` name
#: -> per-filter column of the epoch tables, written by the bridge).
OBSERVABLE_COLUMNS = {
    "fwhm": "fwhm_image",
    "sky": "sky_background",
    "x": "x_fit",
    "y": "y_fit",
    # position on the sensor (reduced, unaligned frame); NaN without the
    # alignment mapping in the frame header
    "x_sensor": "x_sensor",
    "y_sensor": "y_sensor",
    # 1: frame from the other pier side than the reference (meridian flip)
    "pier_flip": "pier_flip",
    # 1: not detected, measured at the known position (forced photometry)
    "forced": "forced",
}


def _observables_for_rows(
    sub: Table,
    epoch_meta: dict | None,
    filter_: str,
) -> dict[str, np.ndarray]:
    """Frame FWHM [px], sky per pixel and pixel position of each row.

    Values come from ``<name>_<filter>`` columns of the epoch tables. Tables
    written before those columns existed only carry ``x`` / ``y`` of the
    reference filter; they are used when ``filter_`` is that filter. Missing
    values are NaN.
    """
    n = len(sub)
    out: dict[str, np.ndarray] = {}
    for name, source in OBSERVABLE_COLUMNS.items():
        col = f"{source}_{filter_}"
        if col in sub.colnames:
            out[name] = np.asarray(getattr(sub[col], "value", sub[col]), dtype=float)
        else:
            out[name] = np.full(n, np.nan)
    if n and "x" in sub.colnames and "y" in sub.colnames and epoch_meta:
        missing = not np.any(np.isfinite(out["x"]))
        ref_filters = {
            str(m.get("reference_filter"))
            for m in epoch_meta.values()
            if isinstance(m, dict) and m.get("reference_filter") is not None
        }
        if missing and ref_filters == {str(filter_)}:
            out["x"] = np.asarray(sub["x"], dtype=float)
            out["y"] = np.asarray(sub["y"], dtype=float)
    return out


def observables_from_photometry_tables(
    tables: list[Table | None],
    source_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """Observables of ``(n_images, n_ids)`` from per-frame photometry tables.

    Rows are the frames (same order as ``tables``), columns the ``source_ids``
    (as from :meth:`ImageSeries.get_flux_array`). An id that occurs twice in
    one frame stays NaN there; missing columns give NaN.
    """
    ids_wanted = np.asarray(source_ids).astype(np.int64)
    col_of = {int(sid): k for k, sid in enumerate(ids_wanted)}
    n_img, n_obj = len(tables), len(ids_wanted)
    out = {name: np.full((n_img, n_obj), np.nan) for name in OBSERVABLE_COLUMNS}
    for i, tbl in enumerate(tables):
        if tbl is None or len(tbl) == 0 or "id" not in tbl.colnames:
            continue
        ids = np.asarray(tbl["id"]).astype(np.int64)
        uniq, counts = np.unique(ids, return_counts=True)
        dup = set(int(v) for v in uniq[counts > 1])
        rows = [(r, col_of[int(sid)]) for r, sid in enumerate(ids)
                if int(sid) in col_of and int(sid) not in dup]
        if not rows:
            continue
        r_idx, c_idx = (np.asarray(v, dtype=int) for v in zip(*rows, strict=True))
        for name, source in OBSERVABLE_COLUMNS.items():
            if source not in tbl.colnames:
                continue
            vals = np.asarray(getattr(tbl[source], "value", tbl[source]), dtype=float)
            out[name][i, c_idx] = vals[r_idx]
    return out


def _empty_light_curves_table() -> Table:
    return Table(
        {
            "id": np.array([], dtype=np.int64),
            "object_name": np.array([], dtype="U64"),
            "filter": np.array([], dtype="U32"),
            "epoch_id": np.array([], dtype="U64"),
            "jd": np.array([], dtype=float),
            "bjd_tdb": np.array([], dtype=float),
            "airmass": np.array([], dtype=float),
            "fwhm": np.array([], dtype=float),
            "sky": np.array([], dtype=float),
            "x": np.array([], dtype=float),
            "y": np.array([], dtype=float),
            "x_sensor": np.array([], dtype=float),
            "y_sensor": np.array([], dtype=float),
            "pier_flip": np.array([], dtype=float),
            "forced": np.array([], dtype=float),
            "night_id": np.array([], dtype=np.int64),
            "mag": np.array([], dtype=float),
            "mag_err": np.array([], dtype=float),
            "mag_err_sys": np.array([], dtype=float),
            "flux": np.array([], dtype=float),
            "flux_err": np.array([], dtype=float),
            "mag_inst": np.array([], dtype=float),
            "mag_inst_err": np.array([], dtype=float),
            "quantity": np.array([], dtype="U16"),
            "flag_outlier": np.array([], dtype=bool),
            "ra": np.array([], dtype=float),
            "dec": np.array([], dtype=float),
            "is_calibrator": np.array([], dtype=bool),
            "flag_saturated": np.array([], dtype=bool),
        }
    )


def _rows_from_epoch_native_source(
    data: Table,
    filter_: str,
    source_id: int,
    epoch_meta: dict | None,
    *,
    quantity: LightCurveQuantity,
    calibration_rows: LightCurveCalibrationRows,
    object_name: str = "",
    is_calibrator: bool = False,
) -> Table | None:
    if quantity == "flux":
        cols = epoch_native_flux_err_columns(data, filter_)
    else:
        cols = epoch_native_mag_err_columns(data, filter_)
    if cols is None:
        return None
    val_col, err_col = cols
    ids = np.asarray(data["id"]).astype(int)
    sub = data[ids == int(source_id)]
    if len(sub) == 0:
        return None
    sub = _subset_for_calibration_row_mode(sub, calibration_rows, epoch_meta, filter_)
    if len(sub) == 0:
        return None
    values = np.asarray(sub[val_col].ravel(), dtype=float)
    errs = np.abs(np.asarray(sub[err_col].ravel(), dtype=float))
    jds = _row_jds_from_table(sub, epoch_meta, filter_)
    airmass = _airmass_for_rows(sub, epoch_meta, filter_)
    observables = _observables_for_rows(sub, epoch_meta, filter_)
    if "epoch_id" in sub.colnames:
        eids = np.asarray(sub["epoch_id"]).astype(str)
    else:
        eids = np.array([""] * len(sub), dtype=str)
    if "ra" in sub.colnames:
        ra = np.asarray(sub["ra"], dtype=float)
    else:
        ra = np.full(len(sub), np.nan)
    if "dec" in sub.colnames:
        dec = np.asarray(sub["dec"], dtype=float)
    else:
        dec = np.full(len(sub), np.nan)
    n = len(sub)
    mag = np.full(n, np.nan)
    mag_err = np.full(n, np.nan)
    mag_err_sys = np.full(n, np.nan)
    flux = np.full(n, np.nan)
    flux_err = np.full(n, np.nan)
    if quantity == "flux":
        flux[:] = values
        flux_err[:] = errs
    else:
        mag[:] = values
        mag_err[:] = errs
        split = point_and_common_errors(sub, filter_)
        if split is not None:
            mag_err[:], mag_err_sys[:] = split
    inst_cols = epoch_native_instrumental_columns(sub, filter_)
    if inst_cols is None:
        mag_inst = np.full(n, np.nan)
        mag_inst_err = np.full(n, np.nan)
    else:
        inst_v = np.asarray(sub[inst_cols[0]].ravel(), dtype=float)
        inst_e = np.abs(np.asarray(sub[inst_cols[1]].ravel(), dtype=float))
        if inst_cols[2] == "flux":
            mag_inst, mag_inst_err = instrumental_mag_from_flux(inst_v, inst_e)
        else:
            mag_inst, mag_inst_err = inst_v, inst_e
    sat_col = f"saturated_{filter_}"
    if sat_col in sub.colnames:
        saturated = np.asarray(sub[sat_col], dtype=bool)
    else:
        saturated = np.zeros(n, dtype=bool)
    name = str(object_name or "")
    return Table(
        {
            "id": np.full(n, int(source_id), dtype=np.int64),
            "object_name": np.full(n, name, dtype="U64"),
            "filter": np.full(n, str(filter_), dtype="U32"),
            "epoch_id": eids.astype("U64"),
            "jd": jds,
            "bjd_tdb": np.full(n, np.nan),
            "airmass": airmass,
            **observables,
            "night_id": night_id_from_jd(jds),
            "mag": mag,
            "mag_err": mag_err,
            "mag_err_sys": mag_err_sys,
            "flux": flux,
            "flux_err": flux_err,
            "mag_inst": mag_inst,
            "mag_inst_err": mag_inst_err,
            "quantity": np.full(n, str(quantity), dtype="U16"),
            "flag_outlier": np.zeros(n, dtype=bool),
            "ra": ra,
            "dec": dec,
            "is_calibrator": np.full(n, bool(is_calibrator), dtype=bool),
            "flag_saturated": saturated,
        }
    )


def _time_sort_order(times: np.ndarray) -> np.ndarray:
    """Stable argsort; non-finite times keep relative order at the end."""
    t = np.asarray(times, dtype=float)
    if t.size == 0 or not np.any(np.isfinite(t)):
        return np.arange(t.size, dtype=int)
    keys = np.where(np.isfinite(t), t, np.inf)
    return np.argsort(keys, kind="stable")


def _clip_candidates(y: np.ndarray, sigma: float, err: np.ndarray | None = None) -> np.ndarray:
    """Robust clip vs the series median. Does not require isolation.

    With errors the residuals are normalised by ``√(err² + s²)`` (``s``: the
    series' own scatter beyond the errors, from the MAD), so a point with a
    large error is not flagged for its error alone; the clip uses the MAD of
    the normalised residuals. A MAD of 0 (constant or quantised series)
    flags nothing.
    """
    cand = np.zeros(len(y), dtype=bool)
    ok = np.isfinite(y)
    if err is not None:
        e = np.abs(np.asarray(err, dtype=float))
        if int(np.count_nonzero(ok & np.isfinite(e) & (e > 0))) >= 4:
            ok &= np.isfinite(e) & (e > 0)
        else:
            err = None
    if int(np.count_nonzero(ok)) < 4:
        return cand
    d = y[ok] - float(np.median(y[ok]))
    if err is not None:
        e_ok = e[ok]
        s2 = max(0.0, (1.4826 * float(np.median(np.abs(d)))) ** 2 - float(np.median(e_ok**2)))
        d = d / np.sqrt(e_ok**2 + s2)
    scale = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    if not np.isfinite(scale) or scale <= 0.0:
        return cand
    cand[ok] = np.abs(d - np.median(d)) > sigma * scale
    return cand


def _flag_candidate_runs(
    y: np.ndarray,
    candidate: np.ndarray,
    order: np.ndarray,
    *,
    bright_is_high: bool,
    max_faint_run: int = 2,
    center: float | None = None,
    flank: np.ndarray | None = None,
) -> np.ndarray:
    """Flag short faint runs and any bright-side run; keep longer faint dips.

    Isolation of length 1 was too weak: two consecutive cosmics still
    stretched the light-curve y-axis. Eclipses are coherent *faint* runs
    longer than ``max_faint_run`` (default 2). Bright spikes (flux up /
    mag down) are never a transit and are always flagged.

    ``flank`` (optional, same length as ``candidate``) marks weaker faint
    points: a faint run is grown into neighbouring flank points and
    non-finite epochs before its length is compared, so a deep eclipse
    whose core alone is short still counts with its ingress and egress.
    Only the candidates themselves are ever flagged.
    """
    out = np.zeros(len(candidate), dtype=bool)
    seq = np.asarray(candidate, dtype=bool)[order]
    y = np.asarray(y, dtype=float)
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return out
    if center is None or not np.isfinite(center):
        center = float(np.median(finite))
    i = 0
    n = int(seq.size)
    while i < n:
        if not seq[i]:
            i += 1
            continue
        j = i + 1
        while j < n and seq[j]:
            j += 1
        run_idx = np.asarray(order[i:j], dtype=int)
        run_y = y[run_idx]
        run_fin = run_y[np.isfinite(run_y)]
        if run_fin.size:
            run_med = float(np.median(run_fin))
            is_bright = (
                run_med > center if bright_is_high else run_med < center
            )
        else:
            is_bright = False
        length = j - i
        if not is_bright and flank is not None:
            length = _grown_run_length(y, flank, order, i, j)
        if is_bright or length <= int(max_faint_run):
            out[run_idx] = True
        i = j
    return out


def _grown_run_length(
    y: np.ndarray, flank: np.ndarray, order: np.ndarray, i: int, j: int
) -> int:
    """Finite epochs of the run ``order[i:j]`` grown on both sides into
    flank points and non-finite epochs (a NaN does not end a dip).

    One epoch between two flank points is bridged: on a noisy ingress a
    single point scatters back above the flank level.
    """
    ext = np.asarray(flank, dtype=bool)[order] | ~np.isfinite(y[order])
    n = int(ext.size)
    lo, hi = i, j
    while True:
        if lo > 0 and ext[lo - 1]:
            lo -= 1
        elif lo > 1 and ext[lo - 2]:
            lo -= 2
        else:
            break
    while True:
        if hi < n and ext[hi]:
            hi += 1
        elif hi + 1 < n and ext[hi + 1]:
            hi += 2
        else:
            break
    return int(np.count_nonzero(np.isfinite(y[order[lo:hi]])))


#: Half width (phase) of the transit / eclipse windows around phase 0 and
#: 0.5 of an object with a known ephemeris.
ECLIPSE_WINDOW_PHASE = 0.05

#: Faint runs shorter than this (minutes) are outliers (clouds, satellites);
#: longer ones may be an eclipse. At least ``max_faint_run`` epochs.
MAX_FAINT_RUN_MINUTES = 15.0

#: Clip level (same units as ``sigma``) of the faint flanks a faint run is
#: grown into before its length is compared: ingress and egress of an
#: eclipse whose deep core alone is shorter than the limit.
OUTLIER_FLANK_SIGMA = 2.0


def eclipse_window_mask(
    times_bjd: np.ndarray, period: float, t0_bjd: float, half_width: float = ECLIPSE_WINDOW_PHASE
) -> np.ndarray:
    """True within ``half_width`` (phase) of phase 0 (transit / primary
    eclipse) and 0.5 (secondary eclipse)."""
    t = np.asarray(times_bjd, dtype=float)
    if not (np.isfinite(period) and period > 0 and np.isfinite(t0_bjd)):
        return np.zeros(t.shape, dtype=bool)
    phase = np.mod((t - float(t0_bjd)) / float(period), 1.0)
    d0 = np.minimum(phase, 1.0 - phase)
    d5 = np.abs(phase - 0.5)
    return np.isfinite(t) & ((d0 <= half_width) | (d5 <= half_width))


#: Margin added on each side of a known transit / eclipse duration:
#: ingress and egress times, ephemeris drift.
ECLIPSE_WINDOW_MARGIN_MINUTES = 15.0


def eclipse_half_width_phase(period: float, duration_d: float | None = None) -> float:
    """Half width (phase) of the window around an eclipse.

    With a known total duration (``duration_d``, days; T14 of a transit)
    the window is half of it plus ``max(15 min, 10 % of the duration)``
    on each side. Without it, :data:`ECLIPSE_WINDOW_PHASE`.
    """
    try:
        duration = float(duration_d)
    except (TypeError, ValueError):
        duration = float("nan")
    if not (np.isfinite(duration) and duration > 0 and np.isfinite(period) and period > 0):
        return ECLIPSE_WINDOW_PHASE
    margin = max(ECLIPSE_WINDOW_MARGIN_MINUTES / 1440.0, 0.1 * duration)
    return min(0.5 * duration + margin, 0.25 * float(period)) / float(period)


def _row_eclipse_windows(tbl: Table, ephemerides: dict | None) -> np.ndarray:
    """Per row: inside a transit / eclipse window of its source's ephemeris.

    ``ephemerides`` maps ids to ``(period_d, t0_bjd_tdb)`` or
    ``(period_d, t0_bjd_tdb, duration_d)`` (see
    :func:`eclipse_half_width_phase`); times from ``bjd_tdb``.
    """
    n = len(tbl)
    inside = np.zeros(n, dtype=bool)
    if not ephemerides or n == 0 or "bjd_tdb" not in tbl.colnames:
        return inside
    ids = np.asarray(tbl["id"]).astype(int)
    bjd = np.asarray(tbl["bjd_tdb"], dtype=float)
    for sid, entry in ephemerides.items():
        period, t0 = float(entry[0]), float(entry[1])
        duration = entry[2] if len(entry) > 2 else None
        m = ids == int(sid)
        if np.any(m):
            inside[m] = eclipse_window_mask(
                bjd[m], period, t0, eclipse_half_width_phase(period, duration)
            )
    return inside


def flag_outliers_in_light_curves(
    tbl: Table,
    sigma: float | None = 5.0,
    *,
    max_faint_run: int = 2,
    max_faint_minutes: float = MAX_FAINT_RUN_MINUTES,
    ephemerides: dict | None = None,
) -> Table:
    """Per ``(id, filter)`` robust clip on mag or flux.

    Residuals are normalised by their errors (``mag_err`` / ``flux_err``)
    and the series' own scatter, see :func:`_clip_candidates`. A point is
    ``flag_outlier`` when it is such an outlier and either (1) its run of
    such points (within one night, grown into faint flank points beyond
    :data:`OUTLIER_FLANK_SIGMA` and across missing epochs) is short, at
    most ``max_faint_minutes`` and at least ``max_faint_run`` epochs at
    the series' cadence, or (2)
    the run is on the bright side of the series median. Coherent faint dips
    longer than that (eclipses) stay unflagged; so do faint points inside a
    transit / eclipse window of a known ephemeris (``ephemerides``
    ``{id: (period, t0 BJD_TDB)}``, see :func:`eclipse_window_mask`). Flags
    remain in the table. ``sigma=None`` disables clipping.
    """
    out = tbl.copy()
    n = len(out)
    flag = np.zeros(n, dtype=bool)
    if sigma is None or n == 0:
        out["flag_outlier"] = flag
        return out

    ids = np.asarray(out["id"]).astype(int)
    filts = np.asarray(out["filter"]).astype(str)
    qty = np.asarray(out["quantity"]).astype(str)
    mag = np.asarray(out["mag"], dtype=float)
    flux = np.asarray(out["flux"], dtype=float)
    mag_err = np.asarray(out["mag_err"], dtype=float) if "mag_err" in out.colnames else None
    flux_err = np.asarray(out["flux_err"], dtype=float) if "flux_err" in out.colnames else None
    if "jd" in out.colnames:
        times_all = np.asarray(out["jd"], dtype=float)
    elif "bjd_tdb" in out.colnames:
        times_all = np.asarray(out["bjd_tdb"], dtype=float)
    else:
        times_all = np.full(n, np.nan)
    sig = float(sigma)
    nights = (
        np.asarray(out["night_id"]).astype(np.int64)
        if "night_id" in out.colnames
        else night_id_from_jd(times_all)
    )
    in_window = _row_eclipse_windows(out, ephemerides)
    for sid in np.unique(ids):
        for filt in np.unique(filts[ids == sid]):
            m = (ids == sid) & (filts == filt)
            idx = np.flatnonzero(m)
            q = qty[m]
            use_flux = bool(np.any(q == "flux"))
            y = flux[m] if use_flux else mag[m]
            e_all = flux_err if use_flux else mag_err
            e_m = None if e_all is None else e_all[m]
            cand = _clip_candidates(y, sig, e_m)
            if not np.any(cand):
                continue
            center = float(np.nanmedian(y))
            faint_side = (y < center) if use_flux else (y > center)
            flank = _clip_candidates(y, min(sig, OUTLIER_FLANK_SIGMA), e_m) & faint_side
            t = times_all[m]
            steps = np.diff(np.sort(t[np.isfinite(t)]))
            steps = steps[steps > 0]
            cadence_min = float(np.median(steps)) * 1440.0 if steps.size else np.nan
            run_limit = int(max_faint_run)
            if np.isfinite(cadence_min) and cadence_min > 0:
                run_limit = max(run_limit, int(float(max_faint_minutes) // cadence_min))
            flagged = np.zeros(idx.size, dtype=bool)
            #   runs within one night: a dip at the end of one night and the
            #   start of the next is not one event
            for night in np.unique(nights[m]):
                k = nights[m] == night
                sub = np.flatnonzero(k)
                runs = _flag_candidate_runs(
                    y[sub], cand[sub], _time_sort_order(t[sub]),
                    bright_is_high=use_flux, max_faint_run=run_limit,
                    center=center, flank=flank[sub],
                )
                flagged[sub] = runs
            #   faint points in a known transit / eclipse window are kept
            flagged &= ~(in_window[m] & faint_side)
            flag[idx] = flagged
    out["flag_outlier"] = flag
    return out


def add_bjd_tdb_column(tbl: Table, location) -> Table:
    """Barycentric JD (TDB) from ``jd`` + source RA/Dec + observatory location."""
    out = tbl.copy()
    n = len(out)
    bjd = np.full(n, np.nan, dtype=float)
    if location is None or n == 0:
        out["bjd_tdb"] = bjd
        return out
    jd = np.asarray(out["jd"], dtype=float)
    ra = np.asarray(out["ra"], dtype=float)
    dec = np.asarray(out["dec"], dtype=float)
    ok = np.isfinite(jd) & np.isfinite(ra) & np.isfinite(dec)
    if not np.any(ok):
        out["bjd_tdb"] = bjd
        return out
    t = Time(jd[ok], format="jd", scale="utc")
    coord = SkyCoord(ra[ok] * u.deg, dec[ok] * u.deg, frame="icrs")
    ltt = t.light_travel_time(coord, kind="barycentric", location=location)
    bjd[ok] = (t.tdb + ltt).jd
    out["bjd_tdb"] = bjd
    return out


def add_color_index_rows(tbl: Table, color: str | None, phot: Table | None = None) -> Table:
    """Append colour rows (e.g. ``B-V``) matched on ``id`` and ``epoch_id``.

    A colour point is flagged when either component is: ``flag_outlier`` and
    ``flag_epoch`` (with its reasons) are OR-ed from the two filter rows, so
    call this after the differential product has set ``flag_epoch``.

    Errors come from the colour columns of the calibrated table ``phot``
    (``err_cal_rand_B-V`` …, joint solution): the two magnitudes are
    correlated through the colour terms. Without them (catalog colour,
    instrumental tables) the components are combined in quadrature.
    """
    if not color or color in ("?", "?-?", "-"):
        return tbl
    text = str(color).strip()
    if "-" not in text:
        return tbl
    f1, f2 = (p.strip() for p in text.split("-", 1))
    if not f1 or not f2:
        return tbl
    filts = np.asarray(tbl["filter"]).astype(str)
    has1 = np.any(filts == f1)
    has2 = np.any(filts == f2)
    if not has1 or not has2:
        terminal_output.print_to_terminal(
            f"Colour {text!r}: missing filter {f1!r} or {f2!r} in light-curve table.",
            style_name="WARNING",
        )
        return tbl
    ids = np.asarray(tbl["id"]).astype(int)
    eids = np.asarray(tbl["epoch_id"]).astype(str)
    mag = np.asarray(tbl["mag"], dtype=float)
    mag_err = np.asarray(tbl["mag_err"], dtype=float)
    mag_err_sys = (
        np.asarray(tbl["mag_err_sys"], dtype=float)
        if "mag_err_sys" in tbl.colnames
        else np.full(len(tbl), np.nan)
    )
    joint_errors: dict[tuple[int, str], tuple[float, float]] = {}
    if phot is not None and "id" in phot.colnames and "epoch_id" in phot.colnames:
        split = point_and_common_errors(phot, text)
        if split is not None:
            p_ids = np.asarray(phot["id"]).astype(int)
            p_eids = np.asarray(phot["epoch_id"]).astype(str)
            for k in np.flatnonzero(np.isfinite(split[0])):
                joint_errors[(int(p_ids[k]), str(p_eids[k]))] = (float(split[0][k]), float(split[1][k]))
    outlier = np.asarray(tbl["flag_outlier"], dtype=bool)
    has_epoch_flag = "flag_epoch" in tbl.colnames
    if has_epoch_flag:
        epoch_flag = np.asarray(tbl["flag_epoch"], dtype=bool)
        reasons = (
            np.asarray(tbl["flag_epoch_reason"]).astype(str)
            if "flag_epoch_reason" in tbl.colnames
            else np.full(len(tbl), "")
        )
    parts: list[Table] = []
    for sid in np.unique(ids):
        m1 = (ids == sid) & (filts == f1)
        m2 = (ids == sid) & (filts == f2)
        if not np.any(m1) or not np.any(m2):
            continue
        map2 = {eids[i]: i for i in np.flatnonzero(m2)}
        for i in np.flatnonzero(m1):
            j = map2.get(eids[i])
            if j is None:
                continue
            c = mag[i] - mag[j]
            e, e_sys = joint_errors.get(
                (int(sid), str(eids[i])),
                (np.hypot(mag_err[i], mag_err[j]), np.hypot(mag_err_sys[i], mag_err_sys[j])),
            )
            row = tbl[i : i + 1].copy()
            row["filter"] = text
            row["mag"] = c
            row["mag_err"] = e
            if "mag_err_sys" in row.colnames:
                row["mag_err_sys"] = e_sys
            row["flux"] = np.nan
            row["flux_err"] = np.nan
            for col in ("mag_inst", "mag_inst_err", *DIFFERENTIAL_FLOAT_COLUMNS, *OBSERVABLE_COLUMNS):
                if col in row.colnames:
                    row[col] = np.nan
            if "is_ensemble" in row.colnames:
                row["is_ensemble"] = False
            if "ens_n" in row.colnames:
                row["ens_n"] = 0
            if has_epoch_flag:
                row["flag_epoch"] = bool(epoch_flag[i] or epoch_flag[j])
                if "flag_epoch_reason" in row.colnames:
                    both = [r for r in (reasons[i], reasons[j]) if r]
                    row["flag_epoch_reason"] = ";".join(
                        dict.fromkeys(";".join(both).split(";"))
                    ) if both else ""
            row["quantity"] = "magnitude"
            row["flag_outlier"] = bool(outlier[i] or outlier[j])
            parts.append(row)
    if not parts:
        return tbl
    return vstack([tbl, *parts], metadata_conflicts="silent")


def build_light_curves_table(
    phot: Table,
    filter_list: list[str],
    *,
    epoch_meta: dict | None = None,
    quantity: LightCurveQuantity = "magnitude",
    calibration_rows: LightCurveCalibrationRows = "auto",
    object_names: dict[int, str] | None = None,
    calibrator_ids: set[int] | None = None,
    outlier_sigma: float | None = 5.0,
    observatory_location=None,
    color: str | None = None,
    ephemerides: dict | None = None,
) -> Table:
    """Long light-curve table: one row per source × filter × epoch.

    ``ephemerides`` (``{id: (period, t0 BJD_TDB)}``) keeps faint points in
    known transit / eclipse windows from being flagged as outliers.
    """
    names = object_names or {}
    cal = calibrator_ids or set()
    if phot is None or len(phot) == 0 or "id" not in phot.colnames:
        return _empty_light_curves_table()
    parts: list[Table] = []
    for sid in np.unique(np.asarray(phot["id"]).astype(int)):
        sid_i = int(sid)
        for filt in filter_list:
            if not is_epoch_native_photometry_table(phot, filt, quantity=quantity):
                continue
            rows = _rows_from_epoch_native_source(
                phot,
                filt,
                sid_i,
                epoch_meta,
                quantity=quantity,
                calibration_rows=calibration_rows,
                object_name=names.get(sid_i, ""),
                is_calibrator=sid_i in cal,
            )
            if rows is not None and len(rows) > 0:
                parts.append(rows)
    if not parts:
        return _empty_light_curves_table()
    tbl = vstack(parts, metadata_conflicts="silent")
    tbl = add_bjd_tdb_column(tbl, observatory_location)
    tbl = flag_outliers_in_light_curves(tbl, sigma=outlier_sigma, ephemerides=ephemerides)
    tbl = add_color_index_rows(tbl, color, phot)
    from .magnitude_systems import table_magnitude_system

    tbl.meta["ost_photometry.magnitude_system"] = table_magnitude_system(phot)
    return tbl


def build_light_curves_table_from_flux(
    flux: np.ndarray,
    flux_err: np.ndarray,
    observation_times: Time,
    filter_: str,
    *,
    source_ids: np.ndarray | None = None,
    object_names: dict[int, str] | None = None,
    calibrator_ids: set[int] | None = None,
    airmasses: np.ndarray | None = None,
    ra: np.ndarray | None = None,
    dec: np.ndarray | None = None,
    outlier_sigma: float | None = 5.0,
    observatory_location=None,
    ephemerides: dict | None = None,
    observables: dict[str, np.ndarray] | None = None,
) -> Table:
    """Long table from normalised ``(n_epochs, n_objects)`` relative fluxes.

    ``flux`` / ``flux_err`` come from
    :func:`~ost_photometry.analyze.post_processing.differential_light_curve.relative_flux_light_curves`;
    ``source_ids`` label the columns (the ids of the photometry tables).
    ``observables`` maps ``fwhm`` / ``sky`` / ``x`` / ``y`` / ``x_sensor`` /
    ``y_sensor`` / ``pier_flip`` to arrays of the
    same shape (see :func:`observables_from_photometry_tables`); missing
    ones are NaN.
    """
    med = np.asarray(flux, dtype=float)
    std = np.abs(np.asarray(flux_err, dtype=float))
    n_ep, n_obj = med.shape
    jds = np.asarray(observation_times.jd, dtype=float)
    if jds.size != n_ep:
        raise ValueError(
            f"observation_times length {jds.size} != n_epochs {n_ep} in flux array"
        )
    if source_ids is None:
        ids = np.arange(n_obj, dtype=np.int64)
    else:
        ids = np.asarray(source_ids).astype(np.int64)
        if ids.size != n_obj:
            raise ValueError("source_ids length must match flux object axis")
    names = object_names or {}
    cal = calibrator_ids or set()
    if airmasses is None:
        am = np.full(n_ep, np.nan)
    else:
        am = np.asarray(airmasses, dtype=float)
        if am.size != n_ep:
            am = np.full(n_ep, np.nan)
    nights = night_id_from_jd(jds)
    obs: dict[str, np.ndarray] = {}
    for name in OBSERVABLE_COLUMNS:
        arr = None if observables is None else observables.get(name)
        arr = None if arr is None else np.asarray(arr, dtype=float)
        obs[name] = arr if arr is not None and arr.shape == med.shape else np.full(med.shape, np.nan)
    rows: list[Table] = []
    inst_mag, inst_err = instrumental_mag_from_flux(med, std)
    for j in range(n_obj):
        sid = int(ids[j])
        ra_j = float(ra[j]) if ra is not None and j < len(ra) else np.nan
        dec_j = float(dec[j]) if dec is not None and j < len(dec) else np.nan
        rows.append(
            Table(
                {
                    "id": np.full(n_ep, sid, dtype=np.int64),
                    "object_name": np.full(n_ep, str(names.get(sid, "")), dtype="U64"),
                    "filter": np.full(n_ep, str(filter_), dtype="U32"),
                    "epoch_id": np.array([f"epoch_{k:03d}" for k in range(n_ep)], dtype="U64"),
                    "jd": jds,
                    "bjd_tdb": np.full(n_ep, np.nan),
                    "airmass": am,
                    **{name: obs[name][:, j] for name in OBSERVABLE_COLUMNS},
                    "night_id": nights,
                    "mag": np.full(n_ep, np.nan),
                    "mag_err": np.full(n_ep, np.nan),
                    "mag_err_sys": np.full(n_ep, np.nan),
                    "flux": med[:, j],
                    "flux_err": std[:, j],
                    "mag_inst": inst_mag[:, j],
                    "mag_inst_err": inst_err[:, j],
                    "quantity": np.full(n_ep, "flux", dtype="U16"),
                    "flag_outlier": np.zeros(n_ep, dtype=bool),
                    "ra": np.full(n_ep, ra_j),
                    "dec": np.full(n_ep, dec_j),
                    "is_calibrator": np.full(n_ep, sid in cal, dtype=bool),
                    "flag_saturated": np.zeros(n_ep, dtype=bool),
                }
            )
        )
    tbl = vstack(rows, metadata_conflicts="silent") if rows else _empty_light_curves_table()
    tbl = add_bjd_tdb_column(tbl, observatory_location)
    tbl = flag_outliers_in_light_curves(tbl, sigma=outlier_sigma, ephemerides=ephemerides)
    return tbl


def write_light_curves_table(tbl: Table, output_dir: str | Path) -> Path:
    """Write ``tables/light_curves.ecsv``."""
    path = tables_dir(output_dir) / LIGHT_CURVES_FILENAME
    tbl.write(str(path), format="ascii.ecsv", overwrite=True)
    return path


def position_scatter_arcsec(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
) -> tuple[float, float]:
    """``(rms, max)`` offset in arcsec of epoch positions from their median.

    On a correlated series one ``id`` is one star, so its per-epoch sky
    position should only jitter by the centroid error. A max offset of
    several arcsec means the track mixes different stars (identity error),
    which shows up as level jumps in the light curve.
    """
    ra = np.asarray(ra_deg, dtype=float)
    dec = np.asarray(dec_deg, dtype=float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    if int(np.count_nonzero(ok)) < 2:
        return np.nan, np.nan
    ra = ra[ok]
    dec = dec[ok]
    dec0 = float(np.median(dec))
    dra = (ra - np.median(ra)) * np.cos(np.deg2rad(dec0)) * 3600.0
    ddec = (dec - dec0) * 3600.0
    off = np.hypot(dra, ddec)
    return float(np.sqrt(np.mean(off**2))), float(np.max(off))


def calibrator_variability_stats(
    lc: Table,
    calibrator_ids: set[int] | list[int],
    filter_: str,
) -> Table:
    """Per-calibrator RMS / excess-RMS / χ²/ν in one filter (unflagged points).

    Also reports the sky-position scatter of the track (``pos_rms_arcsec``,
    ``pos_max_arcsec``) so identity errors can be told apart from real
    variability or calibration problems.
    """
    cal = {int(i) for i in calibrator_ids}
    if len(lc) == 0 or not cal:
        return Table(
            {
                "id": np.array([], dtype=np.int64),
                "filter": np.array([], dtype="U32"),
                "n": np.array([], dtype=np.int64),
                "med_mag": np.array([], dtype=float),
                "rms": np.array([], dtype=float),
                "excess_rms": np.array([], dtype=float),
                "chi2_nu": np.array([], dtype=float),
                "pos_rms_arcsec": np.array([], dtype=float),
                "pos_max_arcsec": np.array([], dtype=float),
            }
        )
    ids = np.asarray(lc["id"]).astype(int)
    filts = np.asarray(lc["filter"]).astype(str)
    flag = np.asarray(lc["flag_outlier"], dtype=bool)
    mag = np.asarray(lc["mag"], dtype=float)
    mag_err = np.asarray(lc["mag_err"], dtype=float)
    flux = np.asarray(lc["flux"], dtype=float)
    flux_err = np.asarray(lc["flux_err"], dtype=float)
    qty = np.asarray(lc["quantity"]).astype(str)
    has_pos = "ra" in lc.colnames and "dec" in lc.colnames
    ra_all = np.asarray(lc["ra"], dtype=float) if has_pos else None
    dec_all = np.asarray(lc["dec"], dtype=float) if has_pos else None
    rec_id: list[int] = []
    rec_n: list[int] = []
    rec_med: list[float] = []
    rec_rms: list[float] = []
    rec_exc: list[float] = []
    rec_chi: list[float] = []
    rec_pos_rms: list[float] = []
    rec_pos_max: list[float] = []
    for sid in sorted(cal):
        m = (ids == sid) & (filts == str(filter_)) & (~flag)
        if not np.any(m):
            continue
        if np.any(qty[m] == "flux"):
            y = flux[m]
            e = flux_err[m]
        else:
            y = mag[m]
            e = mag_err[m]
        ok = np.isfinite(y)
        y = y[ok]
        e = e[ok]
        n = int(y.size)
        if n < 2:
            continue
        med = float(np.median(y))
        rms = float(np.sqrt(np.mean((y - med) ** 2)))
        exc = excess_rms(y, e)
        e_pos = np.where(np.isfinite(e) & (e > 0), e, np.nan)
        if np.any(np.isfinite(e_pos)):
            chi = float(np.nansum(((y - med) / e_pos) ** 2) / max(n - 1, 1))
        else:
            chi = np.nan
        if has_pos:
            p_rms, p_max = position_scatter_arcsec(ra_all[m], dec_all[m])
        else:
            p_rms = p_max = np.nan
        rec_id.append(int(sid))
        rec_n.append(n)
        rec_med.append(med)
        rec_rms.append(rms)
        rec_exc.append(exc)
        rec_chi.append(chi)
        rec_pos_rms.append(p_rms)
        rec_pos_max.append(p_max)
    return Table(
        {
            "id": np.asarray(rec_id, dtype=np.int64),
            "filter": np.full(len(rec_id), str(filter_), dtype="U32"),
            "n": np.asarray(rec_n, dtype=np.int64),
            "med_mag": np.asarray(rec_med, dtype=float),
            "rms": np.asarray(rec_rms, dtype=float),
            "excess_rms": np.asarray(rec_exc, dtype=float),
            "chi2_nu": np.asarray(rec_chi, dtype=float),
            "pos_rms_arcsec": np.asarray(rec_pos_rms, dtype=float),
            "pos_max_arcsec": np.asarray(rec_pos_max, dtype=float),
        }
    )


def ids_excluding(
    ids: set[int] | list[int] | tuple[int, ...],
    exclude: set[int] | list[int] | tuple[int, ...] | None,
) -> set[int]:
    """``ids`` without any member of ``exclude`` (e.g. drop OOI from calibrators)."""
    skip = {int(i) for i in (exclude or ())}
    return {int(i) for i in ids if int(i) not in skip}


def top_variable_calibrator_ids(
    stats: Table,
    n: int = 3,
    exclude: set[int] | list[int] | tuple[int, ...] | None = None,
) -> list[int]:
    """``id``s with the largest ``excess_rms`` (stable order for ties)."""
    if stats is None or len(stats) == 0 or n <= 0:
        return []
    skip = {int(i) for i in (exclude or ())}
    exc = np.asarray(stats["excess_rms"], dtype=float)
    ids = np.asarray(stats["id"]).astype(int)
    order = np.argsort(-exc, kind="stable")
    out: list[int] = []
    for i in order:
        sid = int(ids[i])
        if sid in skip:
            continue
        out.append(sid)
        if len(out) >= int(n):
            break
    return out


def slice_light_curve(
    lc: Table,
    source_id: int,
    filter_: str,
) -> Table:
    ids = np.asarray(lc["id"]).astype(int)
    filts = np.asarray(lc["filter"]).astype(str)
    return lc[(ids == int(source_id)) & (filts == str(filter_))]


def resolve_light_curves_ecsv_path(path: str | Path) -> Path:
    """Return ``light_curves.ecsv`` from a file path or an output directory."""
    p = Path(path)
    if p.is_file():
        return p
    candidate = p / "tables" / "light_curves.ecsv"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"No light-curve table at {p} or {candidate}. "
        "Run ``2_obtain_flux.py`` with skip_light_curve=False first."
    )


def resolve_light_curve_source_id(
    tbl: Table,
    *,
    object_id: int | None = None,
    coord: SkyCoord | None = None,
    object_name: str | None = None,
) -> int:
    """Resolve ``id`` from explicit id, sky position, or ``object_name``."""
    if object_id is not None:
        return int(object_id)
    if coord is not None:
        return object_id_from_epoch_native_sky(tbl, coord)
    names = (
        np.asarray(tbl["object_name"]).astype(str)
        if "object_name" in tbl.colnames
        else None
    )
    want = (object_name or "").strip()
    if names is not None and want and want not in {"?", ""}:
        want_key = want.replace(" ", "_")
        for sid, nm in zip(
            np.asarray(tbl["id"]).astype(int),
            names,
            strict=False,
        ):
            if str(nm).strip() == want or str(nm).strip().replace(" ", "_") == want_key:
                return int(sid)
    raise ValueError(
        "Set object_id, sky coordinates, or object_name matching the table."
    )


def apply_nightly_zero_point(tbl: Table, *, ephemerides: dict | None = None) -> Table:
    """Subtract (mag) or divide (flux) the per-night median continuum.

    The median uses the points without ``flag_outlier`` / ``flag_epoch`` and,
    with a known ephemeris (``{id: (period, t0 BJD_TDB)}``), outside the
    transit / eclipse windows: a night covering an eclipse otherwise lifts
    the continuum by part of the depth.
    Its error, ``1.2533 · σ_robust / √n``, is common to all points of the
    night: it is written as ``night_norm_err`` (mag, or relative for flux)
    and, for magnitudes, replaces ``mag_err_sys`` (the common calibration
    offset cancels in the difference to the night median).
    """
    if len(tbl) == 0:
        return tbl
    out = _with_night_ids(tbl)
    nid = np.asarray(out["night_id"]).astype(np.int64)
    use_flux = "quantity" in out.colnames and np.any(np.asarray(out["quantity"]).astype(str) == "flux")
    y = np.asarray(out["flux" if use_flux else "mag"], dtype=float).copy()
    err_col = "flux_err" if use_flux else "mag_err"
    e = np.asarray(out[err_col], dtype=float).copy() if err_col in out.colnames else None
    good = np.isfinite(y)
    for col in ("flag_outlier", "flag_epoch"):
        if col in out.colnames:
            good &= ~np.asarray(out[col], dtype=bool)
    in_window = _row_eclipse_windows(out, ephemerides)
    if np.any(good & ~in_window):
        good &= ~in_window
    norm_err = np.full(len(out), np.nan)
    for night in np.unique(nid):
        m = nid == int(night)
        if int(night) < 0:
            continue
        vals = y[m & good]
        if vals.size == 0:
            continue
        med = float(np.median(vals))
        if not np.isfinite(med) or (use_flux and med == 0.0):
            continue
        spread = 1.4826 * float(np.median(np.abs(vals - med))) if vals.size >= 3 else np.nan
        med_err = 1.2533 * spread / np.sqrt(vals.size)
        if use_flux:
            y[m] = y[m] / med
            if e is not None:
                e[m] = e[m] / med
            norm_err[m] = med_err / abs(med)
        else:
            y[m] = y[m] - med
            norm_err[m] = med_err
    out["flux" if use_flux else "mag"] = y
    if e is not None:
        out[err_col] = e
    out["night_norm_err"] = norm_err
    if not use_flux and "mag_err_sys" in out.colnames:
        out["mag_err_sys"] = norm_err
    return out


def combine_light_curve_night_tables(
    paths: list[str | Path],
    filter_: str,
    *,
    object_id: int | None = None,
    coord: SkyCoord | None = None,
    object_name: str | None = None,
    common_id: int = 0,
) -> Table:
    """Load one or more ``light_curves.ecsv`` files and slice the same source.

    Each path may be the ECSV itself or a pipeline ``output_dir``. Source
    ``id`` is resolved per file (ids need not match across nights). Rows
    are stacked with ``night_id`` from JD.
    """
    if not paths:
        raise ValueError("combine_light_curve_night_tables: no paths given.")
    parts: list[Table] = []
    for i, raw in enumerate(paths):
        path = resolve_light_curves_ecsv_path(raw)
        tbl = Table.read(path)
        sid = resolve_light_curve_source_id(
            tbl,
            object_id=object_id,
            coord=coord,
            object_name=object_name,
        )
        sub = slice_light_curve(tbl, sid, filter_)
        if len(sub) == 0:
            terminal_output.print_to_terminal(
                f"No rows for id={sid}, filter={filter_!r} in {path}.",
                style_name="WARNING",
            )
            continue
        sub = sub.copy()
        sub["id"] = np.full(len(sub), int(common_id), dtype=np.int64)
        if "epoch_id" in sub.colnames:
            stem = path.parent.parent.name or path.stem
            sub["epoch_id"] = np.array(
                [f"{stem}:{i}:{eid}" for eid in np.asarray(sub["epoch_id"]).astype(str)],
                dtype=str,
            )
        parts.append(_with_night_ids(sub))
    if not parts:
        raise ValueError(
            f"No light-curve rows for filter={filter_!r} in the given night tables."
        )
    return vstack(parts, metadata_conflicts="silent")


def plot_nights_compare_from_table(
    lc: Table,
    source_id: int,
    filter_: str,
    output_dir: str,
    *,
    name_object: str | None = None,
    file_type: str = "pdf",
    subdirectory: str = "",
    transit_time: str | None = None,
    period: float | None = None,
    time_scale: str = "bjd_tdb",
    phase_cycles: int = 1,
    magnitude_system: str | None = None,
    align_nightly_zero: bool = False,
) -> None:
    """Overlay and panel plots comparing local nights for one source/filter."""
    from .. import plots
    from .magnitude_systems import table_magnitude_system

    sub = slice_light_curve(lc, source_id, filter_)
    if len(sub) == 0:
        terminal_output.print_to_terminal(
            f"No light-curve rows for id={source_id}, filter={filter_!r}.",
            style_name="WARNING",
        )
        return
    sub = _with_night_ids(sub)
    nid = np.asarray(sub["night_id"]).astype(np.int64)
    n_nights = int(np.unique(nid[nid >= 0]).size) if np.any(nid >= 0) else 0
    if n_nights < 2:
        terminal_output.print_to_terminal(
            "Only one night in the table; overlay plots still written.",
            style_name="WARNING",
        )
    if align_nightly_zero:
        ephem = None
        if period is not None and transit_time not in (None, "?"):
            from ..plots.lightcurves import transit_time_bjd_tdb

            try:
                ephem = {int(source_id): (float(period), transit_time_bjd_tdb(transit_time))}
            except (TypeError, ValueError):
                ephem = None
        sub = apply_nightly_zero_point(sub, ephemerides=ephem)
    name = name_object or str(sub["object_name"][0] or source_id)
    mag_sys = magnitude_system or table_magnitude_system(lc)
    ylabel = None
    if align_nightly_zero:
        qty = "flux" if "quantity" in sub.colnames and np.any(
            np.asarray(sub["quantity"]).astype(str) == "flux"
        ) else "magnitude"
        ylabel = (
            f"{filter_} [flux] (night median = 1)"
            if qty == "flux"
            else f"{filter_} Δmag (night median = 0)"
        )
    plots.light_curve_nights_jd_from_table(
        sub,
        output_dir,
        name_object=name,
        filter_=filter_,
        file_type=file_type,
        subdirectory=subdirectory,
        time_scale=time_scale,
        magnitude_system=mag_sys,
        ylabel=ylabel,
    )
    plots.light_curve_nights_panels_from_table(
        sub,
        output_dir,
        name_object=name,
        filter_=filter_,
        file_type=file_type,
        subdirectory=subdirectory,
        time_scale=time_scale,
        magnitude_system=mag_sys,
        ylabel=ylabel,
    )
    per = _as_positive_period(period)
    if per is not None and transit_time not in (None, "?"):
        plots.light_curve_nights_fold_from_table(
            sub,
            output_dir,
            transit_time=str(transit_time),
            period=float(per),
            name_object=name,
            filter_=filter_,
            file_type=file_type,
            subdirectory=subdirectory,
            time_scale=time_scale,
            phase_cycles=phase_cycles,
            magnitude_system=mag_sys,
            ylabel=ylabel,
        )


def build_check_star_qc_panels(
    lc: Table,
    filter_: str,
    ooi_ids: list[tuple[int, str]],
    calibrator_ids: list[int],
) -> list[tuple[str, Table]]:
    """
    Panel specs for the check-star QC figure.

    Objects of interest come first. Catalog calibrators that share an OOI
    ``id`` are omitted so the science target is not listed twice.
    """
    panels: list[tuple[str, Table]] = []
    seen: set[int] = set()
    for oid, name in ooi_ids:
        oid_i = int(oid)
        if oid_i in seen:
            continue
        sub = slice_light_curve(lc, oid_i, filter_)
        if len(sub) == 0:
            continue
        seen.add(oid_i)
        panels.append((f"object of interest {name} (id={oid_i})", sub))
    rank = 0
    for cid in calibrator_ids:
        cid_i = int(cid)
        if cid_i in seen:
            continue
        sub = slice_light_curve(lc, cid_i, filter_)
        if len(sub) == 0:
            continue
        seen.add(cid_i)
        rank += 1
        panels.append(
            (f"catalog calibrator id={cid_i} (#{rank} by excess RMS)", sub)
        )
    return panels


def plot_from_light_curves_table(
    lc: Table,
    source_id: int,
    filter_: str,
    output_dir: str,
    *,
    name_object: str | None = None,
    file_type: str = "pdf",
    subdirectory: str = "",
    transit_time: str | None = None,
    period: float | None = None,
    binning_factor: float | None = None,
    time_scale: str = "bjd_tdb",
    phase_cycles: int = 1,
    show_airmass: bool = True,
    magnitude_system: str | None = None,
    period_label: str | None = None,
) -> None:
    """JD (and folded, if period/t0) plots for one source from the long table.

    ``period_label`` replaces ``P = … d`` in the folded titles.

    With a differential product (finite ``dflux``) the same views are also
    written as ``lightcurve_diff_*`` (OOI / quiet comparison ensemble).
    """
    from .. import plots
    from .magnitude_systems import table_magnitude_system

    sub = slice_light_curve(lc, source_id, filter_)
    if len(sub) == 0:
        terminal_output.print_to_terminal(
            f"No light-curve rows for id={source_id}, filter={filter_!r}.",
            style_name="WARNING",
        )
        return
    name = name_object or str(sub["object_name"][0] or source_id)
    mag_sys = magnitude_system or table_magnitude_system(lc)
    products = ["default"]
    if plots.has_differential_product(sub):
        products.append("differential")
    per = period
    fold = (
        per is not None
        and per != "?"
        and float(per) > 0.0
        and transit_time is not None
        and transit_time != "?"
    )
    for product in products:
        plots.light_curve_jd_from_table(
            sub,
            output_dir,
            name_object=name,
            filter_=filter_,
            file_type=file_type,
            subdirectory=subdirectory,
            time_scale=time_scale,
            show_airmass=show_airmass,
            magnitude_system=mag_sys,
            product=product,
        )
        if fold:
            plots.light_curve_fold_from_table(
                sub,
                output_dir,
                transit_time=str(transit_time),
                period=float(per),
                name_object=name,
                filter_=filter_,
                file_type=file_type,
                subdirectory=subdirectory,
                binning_factor=binning_factor,
                time_scale=time_scale,
                phase_cycles=phase_cycles,
                magnitude_system=mag_sys,
                product=product,
                period_label=period_label,
            )


def prepare_plot_time_series(
        data: Table | tuple[np.ndarray, np.ndarray, np.ndarray],
        observation_times: Time | None,
        filter_: str, object_name: str, object_id: int, output_dir: str,
        binning_factor: float | None = None, transit_time: str | None = None,
        period: float | None = None, file_name_suffix: str = '',
        light_curve_save_format: str | None = None,
        subdirectory: str = '',
        file_type_plots: str = 'pdf', calibration_type: str = 'transformed',
        epoch_meta: dict | None = None,
        light_curve_quantity: LightCurveQuantity = "magnitude",
        light_curve_calibration_rows: LightCurveCalibrationRows = "auto",
        magnitude_system: str | None = None,
        time_scale: str = "bjd_tdb",
        phase_cycles: int = 1,
        show_airmass: bool = True,
        observatory_location=None,
        ) -> None:
    """Plot one object from an epoch-native table or relative fluxes (no per-star CSV).

    ``data`` is an epoch-native table or ``(rel_flux, rel_flux_err, ids)``
    with ``(n_epochs, n_objects)`` arrays and the column ids.
    """
    if object_id is None:
        terminal_output.print_to_terminal(
            f"ID of object {object_name} is None. Failed to create "
            f"light curve.",
            style_name='WARNING',
        )
        return

    _ = file_name_suffix
    _ = calibration_type
    _ = light_curve_save_format

    if isinstance(data, Table):
        lc = build_light_curves_table(
            data,
            [filter_],
            epoch_meta=epoch_meta,
            quantity=light_curve_quantity,
            calibration_rows=light_curve_calibration_rows,
            object_names={int(object_id): object_name},
            observatory_location=observatory_location,
        )
        plot_from_light_curves_table(
            lc,
            int(object_id),
            filter_,
            output_dir,
            name_object=object_name,
            file_type=file_type_plots,
            subdirectory=subdirectory,
            transit_time=transit_time,
            period=_as_positive_period(period),
            binning_factor=binning_factor,
            time_scale=time_scale,
            phase_cycles=phase_cycles,
            show_airmass=show_airmass,
            magnitude_system=magnitude_system,
        )
        return

    if isinstance(data, tuple):
        if observation_times is None:
            raise ValueError(
                "prepare_plot_time_series requires observation_times for relative fluxes"
            )
        rel, rel_err, ids = data
        lc = build_light_curves_table_from_flux(
            rel,
            rel_err,
            observation_times,
            filter_,
            source_ids=ids,
            object_names={int(object_id): object_name},
            observatory_location=observatory_location,
        )
        plot_from_light_curves_table(
            lc,
            int(object_id),
            filter_,
            output_dir,
            name_object=object_name,
            file_type=file_type_plots,
            subdirectory=subdirectory,
            transit_time=transit_time,
            period=_as_positive_period(period),
            binning_factor=binning_factor,
            time_scale=time_scale,
            phase_cycles=phase_cycles,
            show_airmass=show_airmass,
            magnitude_system=magnitude_system,
        )
        return

    raise TypeError(
        f"prepare_plot_time_series: unsupported data type {type(data)}"
    )


def plot_light_curve_from_epoch_native_ecsv(
    ecsv_path: str | Path,
    output_dir: str | Path,
    *,
    filter_: str,
    object_name: str,
    object_id: int | None = None,
    object_ra_deg: float | None = None,
    object_dec_deg: float | None = None,
    max_match_sep_arcsec: float = 5.0,
    quantity: LightCurveQuantity = "magnitude",
    calibration_rows: LightCurveCalibrationRows = "auto",
    epoch_meta: dict | None = None,
    epoch_meta_json: str | Path | None = None,
    binning_factor: float | None = None,
    transit_time: str | None = None,
    period: float | str | None = None,
    light_curve_save_format: str = "csv",
    file_type_plots: str = "pdf",
    subdirectory: str = "",
    pipeline_flux_normalization: bool = False,
) -> None:
    """
    Read an epoch-native ``calibrated_magnitudes_*.ecsv`` and run
    :func:`prepare_plot_time_series`.

    Provide either ``object_id`` or both ``object_ra_deg`` and ``object_dec_deg``
    (ICRS degrees); the latter uses :func:`object_id_from_epoch_native_sky`.

    JDs require an ``observation_jd`` or ``jd`` column in the table (written by
    recent pipeline calibration saves) or a ``calibration_epoch_meta`` dict /
    JSON file (same structure as :attr:`ost_photometry.analyze.pipeline.context.AnalysisContext.calibration_epoch_meta`).

    If ``pipeline_flux_normalization`` is True, replicate the pipeline flux
    fallback (relative flux against the field common mode, per-object median
    normalisation) using flux columns in the ECSV — same math as
    :func:`~ost_photometry.analyze.post_processing.differential_light_curve.relative_flux_light_curves`.
    Requires ``quantity="flux"`` and a rectangular epoch×source matrix fillable
    from the table (see :func:`epoch_native_flux_matrix_for_pipeline_normalization`).
    """
    from ...output_layout import results_dir, tables_dir
    from .differential_light_curve import relative_flux_light_curves
    from .io import read_epoch_native_magnitudes

    tbl = read_epoch_native_magnitudes(ecsv_path)
    meta = epoch_meta
    if meta is None and epoch_meta_json is not None:
        meta = load_calibration_epoch_meta_json(epoch_meta_json)
    has_jd_col = "observation_jd" in tbl.colnames or "jd" in tbl.colnames
    if meta is None and not has_jd_col:
        raise ValueError(
            "No JD column (observation_jd / jd) in ECSV and no epoch_meta / "
            "epoch_meta_json provided. Re-run calibration with a current "
            "ost_photometry version (adds observation_jd) or pass --epoch-meta-json "
            "exported via save_calibration_epoch_meta_json."
        )

    out = str(output_dir)
    results_dir(out, "lightcurves")
    tables_dir(out)

    has_sky = object_ra_deg is not None and object_dec_deg is not None
    if has_sky and object_id is not None:
        terminal_output.print_to_terminal(
            "Both object_id and sky coordinates given; using sky match (ignoring object_id).",
            style_name="WARNING",
        )
    if has_sky:
        c = SkyCoord(object_ra_deg * u.deg, object_dec_deg * u.deg, frame="icrs")
        resolved_id = object_id_from_epoch_native_sky(
            tbl,
            c,
            max_sep=max_match_sep_arcsec * u.arcsec,
        )
    elif object_id is not None:
        resolved_id = int(object_id)
    else:
        raise ValueError(
            "Provide object_id or both object_ra_deg and object_dec_deg (degrees, ICRS)."
        )

    per = period
    if per == "?" or per is None:
        per = None
    elif isinstance(per, str):
        try:
            per = float(per)
        except ValueError:
            per = None

    if pipeline_flux_normalization:
        if quantity != "flux":
            raise ValueError(
                'pipeline_flux_normalization requires quantity="flux" '
                "(instrumental / extracted flux columns in the ECSV)."
            )
        flux_m, err_m, jds_arr, id_list = (
            epoch_native_flux_matrix_for_pipeline_normalization(
                tbl,
                filter_,
                meta,
                calibration_rows,
            )
        )
        if not np.any(id_list.astype(int) == int(resolved_id)):
            raise ValueError(
                f"pipeline_flux_normalization: resolved id {resolved_id} not in "
                f"flux matrix column ids {id_list.tolist()}."
            )
        terminal_output.print_to_terminal(
            "Using the ECSV flux matrix: relative flux against the field common "
            "mode (same recipe as the LightCurveStep flux fallback).",
            style_name="INFO",
        )
        rel, rel_err, _info = relative_flux_light_curves(flux_m, err_m)
        obs_times = Time(jds_arr, format="jd")
        prepare_plot_time_series(
            (rel, rel_err, id_list.astype(np.int64)),
            obs_times,
            filter_,
            object_name,
            int(resolved_id),
            out,
            binning_factor=binning_factor,
            transit_time=transit_time,
            period=per,
            light_curve_save_format=light_curve_save_format,
            subdirectory=subdirectory,
            file_type_plots=file_type_plots,
            calibration_type="simple",
            epoch_meta={},
            light_curve_quantity="flux",
        )
        return

    prepare_plot_time_series(
        tbl,
        None,
        filter_,
        object_name,
        int(resolved_id),
        out,
        binning_factor=binning_factor,
        transit_time=transit_time,
        period=per,
        light_curve_save_format=light_curve_save_format,
        subdirectory=subdirectory,
        file_type_plots=file_type_plots,
        epoch_meta=meta if meta is not None else {},
        light_curve_quantity=quantity,
        light_curve_calibration_rows=calibration_rows,
    )
