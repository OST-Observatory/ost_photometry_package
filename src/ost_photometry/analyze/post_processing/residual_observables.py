"""Light-curve residuals against observables (airmass, seeing, sky, position).

The residual is the differential light curve of one source minus its
nightly median: night-to-night offsets drop out, trends within the nights
stay. A correlation with airmass points to extinction / colour terms, with
the FWHM to seeing or blends, with the sky to moon, twilight or clouds, and
with the pixel position to tracking or flat-field errors.

Points flagged as outliers, saturated or bad epochs, and points inside
known transit / eclipse windows, are shown but do not enter the trend. For
variables without an ephemeris the residual still contains their own
variation; a quiet check star of similar brightness (not in the comparison
ensemble) shows the same systematics without it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.table import Table

from .light_curve import _row_eclipse_windows, excess_rms

#: Observables of the diagnostic sheet: column -> axis label.
RESIDUAL_OBSERVABLES = {
    "airmass": "Airmass",
    "fwhm": "FWHM [px]",
    "sky": "Sky [counts / px]",
    "x": "x [px]",
    "y": "y [px]",
}

_MIN_TREND_POINTS = 5


@dataclass
class ObservableResiduals:
    """Residual of one source in one filter."""

    residual: np.ndarray
    error: np.ndarray
    #: Points that enter the nightly medians and the trends.
    used: np.ndarray
    #: ``differential`` (``dmag``) or ``relative_flux`` (flux fallback).
    kind: str
    #: Why no point enters the trends (e.g. the eclipse window covers the
    #: night); empty otherwise.
    note: str = ""


@dataclass
class ObservableTrend:
    """Theil–Sen slope with its 95 % interval and Spearman's rank correlation."""

    slope: float
    slope_low: float
    slope_high: float
    intercept: float
    rho: float
    p_value: float
    n: int


def _flag(sub: Table, name: str) -> np.ndarray:
    if name not in sub.colnames:
        return np.zeros(len(sub), dtype=bool)
    return np.asarray(sub[name], dtype=bool)


def _series(sub: Table) -> tuple[np.ndarray, np.ndarray, str] | None:
    if "dmag" in sub.colnames:
        y = np.asarray(sub["dmag"], dtype=float)
        if np.count_nonzero(np.isfinite(y)) >= 3:
            e = np.abs(np.asarray(sub["dmag_err"], dtype=float)) if "dmag_err" in sub.colnames else np.full(y.shape, np.nan)
            return y, e, "differential"
    if "quantity" in sub.colnames and "flux" in sub.colnames:
        qty = np.asarray(sub["quantity"]).astype(str)
        flux = np.asarray(sub["flux"], dtype=float)
        ok = (qty == "flux") & np.isfinite(flux) & (flux > 0)
        if np.count_nonzero(ok) >= 3:
            ferr = np.abs(np.asarray(sub["flux_err"], dtype=float))
            y = np.full(flux.shape, np.nan)
            e = np.full(flux.shape, np.nan)
            y[ok] = -2.5 * np.log10(flux[ok])
            e[ok] = 2.5 / np.log(10.0) * ferr[ok] / flux[ok]
            return y, e, "relative_flux"
    return None


def observable_residuals(sub: Table, ephemerides: dict | None = None) -> ObservableResiduals | None:
    """Residual of the differential light curve of one source and filter.

    ``sub`` holds the rows of that source and filter from
    ``light_curves.ecsv``. Uses ``dmag`` (catalog-free differential product)
    and falls back to the relative flux of the Clear fallback. Returns
    ``None`` without at least three such points.
    """
    series = _series(sub)
    if series is None:
        return None
    y, e, kind = series
    finite = np.isfinite(y)
    clean = finite.copy()
    for name in ("flag_outlier", "flag_saturated", "flag_epoch"):
        clean &= ~_flag(sub, name)
    in_window = _row_eclipse_windows(sub, ephemerides)
    used = clean & ~in_window

    if "night_id" in sub.colnames:
        night = np.asarray(sub["night_id"]).astype(np.int64)
    else:
        night = np.zeros(len(sub), dtype=np.int64)
    residual = np.full(y.shape, np.nan)
    for nid in np.unique(night):
        m = night == nid
        # Nights without usable points are still drawn (grey), centred on
        # their unflagged points.
        ref = y[m & used] if np.any(m & used) else y[m & (clean if np.any(m & clean) else finite)]
        if ref.size:
            residual[m] = y[m] - float(np.median(ref))
    used &= np.isfinite(residual)
    note = ""
    if not np.any(used) and np.any(clean & in_window):
        note = "eclipse window covers all points: set transit_duration"
    return ObservableResiduals(residual=residual, error=e, used=used, kind=kind, note=note)


def select_check_star(
    lc: Table,
    filter_: str,
    reference_id: int,
    *,
    exclude: set[int] | None = None,
    mag_window: float = 1.0,
    min_coverage: float = 0.8,
) -> int | None:
    """Quietest star near the brightness of ``reference_id`` outside the ensemble.

    Candidates in ``filter_`` have a median ``mag_inst`` within
    ``mag_window`` of the reference, finite ``dmag`` in at least
    ``min_coverage`` of the reference's epochs, are no ensemble member
    (``is_ensemble``: their ``dmag`` is measured against the ensemble, so
    an independent star is a fair control) and not in ``exclude``. The one
    with the smallest excess RMS of ``dmag`` wins; ``None`` without
    candidates or a differential product.
    """
    if "dmag" not in lc.colnames or "mag_inst" not in lc.colnames or len(lc) == 0:
        return None
    sub = lc[np.asarray(lc["filter"]).astype(str) == str(filter_)]
    ids = np.asarray(sub["id"]).astype(int)
    mag_inst = np.asarray(sub["mag_inst"], dtype=float)
    dmag = np.asarray(sub["dmag"], dtype=float)
    err = np.abs(np.asarray(sub["dmag_err"], dtype=float)) if "dmag_err" in sub.colnames else np.full(len(sub), np.nan)
    ensemble = _flag(sub, "is_ensemble")
    good = np.isfinite(dmag)
    for name in ("flag_outlier", "flag_saturated", "flag_epoch"):
        good &= ~_flag(sub, name)
    ref = ids == int(reference_id)
    if not np.any(ref) or not np.any(np.isfinite(mag_inst[ref])):
        return None
    ref_mag = float(np.nanmedian(mag_inst[ref]))
    n_ref = int(np.count_nonzero(ref))
    skip = {int(reference_id)} | {int(i) for i in (exclude or set())}
    best: tuple[float, int] | None = None
    for sid in np.unique(ids):
        if int(sid) in skip:
            continue
        m = ids == sid
        if np.any(ensemble[m]) or not np.any(np.isfinite(mag_inst[m])):
            continue
        if abs(float(np.nanmedian(mag_inst[m])) - ref_mag) > mag_window:
            continue
        if np.count_nonzero(good & m) < max(3, min_coverage * n_ref):
            continue
        score = excess_rms(dmag[good & m], err[good & m])
        if best is None or score < best[0]:
            best = (score, int(sid))
    return None if best is None else best[1]


def observable_trend(x, residual, used) -> ObservableTrend | None:
    """Robust linear trend of ``residual`` against ``x`` over ``used`` points.

    ``None`` with fewer than five finite points or a constant observable.
    """
    from scipy import stats

    x = np.asarray(x, dtype=float)
    r = np.asarray(residual, dtype=float)
    m = np.asarray(used, dtype=bool) & np.isfinite(x) & np.isfinite(r)
    n = int(np.count_nonzero(m))
    if n < _MIN_TREND_POINTS or np.ptp(x[m]) <= 0:
        return None
    slope, intercept, low, high = stats.theilslopes(r[m], x[m], alpha=0.95)
    rho, p_value = stats.spearmanr(x[m], r[m])
    return ObservableTrend(
        slope=float(slope),
        slope_low=float(low),
        slope_high=float(high),
        intercept=float(intercept),
        rho=float(rho),
        p_value=float(p_value),
        n=n,
    )


__all__ = [
    "RESIDUAL_OBSERVABLES",
    "ObservableResiduals",
    "ObservableTrend",
    "observable_residuals",
    "observable_trend",
    "select_check_star",
]
