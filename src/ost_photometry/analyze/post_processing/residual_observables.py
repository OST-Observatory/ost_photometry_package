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

#: Observables of the diagnostic sheet: column -> axis label. ``x`` / ``y``
#: are replaced by the sensor position when the table has it
#: (:func:`observable_columns`).
RESIDUAL_OBSERVABLES = {
    "airmass": "Airmass",
    "fwhm": "FWHM [px]",
    "sky": "Sky [counts / px]",
    "x": "x [px]",
    "y": "y [px]",
}

_SENSOR_COLUMNS = {"x": ("x_sensor", "x on sensor [px]"), "y": ("y_sensor", "y on sensor [px]")}

_MIN_TREND_POINTS = 5

#: Variance inflation factor above which a term cannot be told apart from
#: the others (common rule of thumb).
VIF_LIMIT = 10.0

#: Joint-fit term counts as significant below this p-value (same as the
#: single trends of the sheet).
JOINT_FIT_P = 0.01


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


def observable_columns(sub: Table) -> dict[str, str]:
    """Columns of the observable panels: column -> axis label.

    The position on the sensor (``x_sensor`` / ``y_sensor``, from the
    alignment mapping in the frame headers) replaces the position on the
    aligned grid, where a star hardly moves, when it is known for any row.
    """
    out: dict[str, str] = {}
    for col, label in RESIDUAL_OBSERVABLES.items():
        if col in _SENSOR_COLUMNS:
            sensor_col, sensor_label = _SENSOR_COLUMNS[col]
            if sensor_col in sub.colnames and np.any(np.isfinite(np.asarray(sub[sensor_col], dtype=float))):
                out[sensor_col] = sensor_label
                continue
        out[col] = label
    return out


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


@dataclass
class JointFitTerm:
    """One observable in the joint fit."""

    name: str
    label: str
    #: Coefficient in mag per unit of the observable.
    coefficient: float
    coefficient_err: float
    #: Coefficient in mag per standard deviation of the observable (the
    #: terms are comparable on this scale).
    coefficient_std: float
    coefficient_std_err: float
    t_value: float
    p_value: float
    #: Variance inflation factor: how well the other observables predict
    #: this one. Above :data:`VIF_LIMIT` the term is not separable.
    vif: float

    @property
    def step(self) -> bool:
        """Binary term (pier side): ``coefficient`` is the step in mag."""
        return self.name == "pier_flip"

    @property
    def separable(self) -> bool:
        return bool(np.isfinite(self.vif) and self.vif <= VIF_LIMIT)

    @property
    def significant(self) -> bool:
        return bool(np.isfinite(self.p_value) and self.p_value < JOINT_FIT_P)


@dataclass
class JointFit:
    """Weighted linear fit of the residual on all observables at once."""

    terms: list[JointFitTerm]
    n: int
    rms_before: float
    rms_after: float
    #: Reduced chi^2 of the weighted fit (1 when the errors explain the
    #: scatter); the coefficient errors are scaled by its root when > 1.
    chi2_reduced: float
    #: Observables left out (no data, constant).
    dropped: list[str]


def time_in_night_hours(sub: Table) -> np.ndarray:
    """Hours from the median time of each night (BJD_TDB, else JD).

    The nightly median is removed from the residual, so only the time
    within the night can carry a trend.
    """
    t = np.full(len(sub), np.nan)
    for col in ("bjd_tdb", "jd"):
        if col in sub.colnames:
            t = np.asarray(sub[col], dtype=float)
            if np.any(np.isfinite(t)):
                break
    night = (
        np.asarray(sub["night_id"]).astype(np.int64)
        if "night_id" in sub.colnames
        else np.zeros(len(sub), dtype=np.int64)
    )
    out = np.full(len(sub), np.nan)
    for nid in np.unique(night):
        m = (night == nid) & np.isfinite(t)
        if np.any(m):
            out[m] = 24.0 * (t[m] - float(np.median(t[m])))
    return out


def _add_pier_side(sub: Table, used: np.ndarray, columns: dict, values: dict) -> list[str]:
    """Pier side as a step term when the used points come from both sides.

    After a meridian flip a star sits on the mirrored sensor position, so
    the sensor position is a two-valued switch, not a linear observable.
    It enters as the step (0 = side of the reference frame, 1 = the other
    side): a flat-field error between the two sensor regions. The drift
    within a side is left out: tracking drift is nearly linear in time, and
    a per-side drift plus time would reproduce the step exactly. Returns
    the observables replaced by the step.
    """
    if "pier_flip" not in sub.colnames:
        return []
    flip = np.asarray(sub["pier_flip"], dtype=float)
    sides = set(np.unique(flip[used & np.isfinite(flip)]).tolist())
    if sides != {0.0, 1.0}:
        return []
    replaced = [c for c in ("x_sensor", "y_sensor") if c in columns]
    for col in replaced:
        del columns[col], values[col]
    time_label = columns.pop("time_in_night")
    time_values = values.pop("time_in_night")
    columns["pier_flip"] = "Pier side (step after flip)"
    values["pier_flip"] = flip
    columns["time_in_night"] = time_label
    values["time_in_night"] = time_values
    return replaced


def joint_fit(sub: Table, residuals: ObservableResiduals) -> JointFit | None:
    """Residual against all observables and the time in the night at once.

    Single slopes cannot tell correlated observables apart (in one night
    airmass, FWHM and sky all follow time). Weighted least squares
    (weights ``1 / error^2`` when every error is finite and positive) on
    standardised observables; coefficient errors from the covariance, scaled
    by ``sqrt(chi2_red)`` when the scatter exceeds the errors. The variance
    inflation factor of each term shows whether the data can separate it
    from the others. With frames from both sides of the pier the side is a
    step term in place of the sensor position (:func:`_add_pier_side`). Uses the same points as the single trends;
    observables without data or constant are dropped. ``None`` with fewer than three
    points more than coefficients.
    """
    from scipy import stats

    columns = dict(observable_columns(sub))
    columns["time_in_night"] = "Time in night [h]"
    values = {
        col: (time_in_night_hours(sub) if col == "time_in_night"
              else np.asarray(sub[col], dtype=float) if col in sub.colnames
              else np.full(len(sub), np.nan))
        for col in columns
    }
    r = np.asarray(residuals.residual, dtype=float)
    used = np.asarray(residuals.used, dtype=bool) & np.isfinite(r)
    replaced_by_step = _add_pier_side(sub, used, columns, values)
    dropped = list(replaced_by_step) + [c for c, v in values.items() if np.count_nonzero(used & np.isfinite(v)) < _MIN_TREND_POINTS]
    names = [c for c in columns if c not in dropped]
    rows = used.copy()
    for c in names:
        rows &= np.isfinite(values[c])
    constant = [c for c in names if np.count_nonzero(rows) and np.ptp(values[c][rows]) <= 0]
    dropped += constant
    names = [c for c in names if c not in constant]
    n, k = int(np.count_nonzero(rows)), len(names)
    if k == 0 or n < k + 1 + 3:
        return None

    x = np.column_stack([values[c][rows] for c in names])
    mean, std = x.mean(axis=0), x.std(axis=0, ddof=1)
    z = (x - mean) / std
    y = r[rows]
    err = np.asarray(residuals.error, dtype=float)[rows]
    w = 1.0 / err**2 if np.all(np.isfinite(err) & (err > 0)) else np.ones(n)
    design = np.column_stack([np.ones(n), z])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    fit_residual = y - design @ beta
    dof = n - (k + 1)
    chi2_red = float(np.sum(w * fit_residual**2) / dof)
    cov = np.linalg.pinv(design.T @ (design * w[:, None])) * max(chi2_red, 1.0)
    beta_err = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    #   VIF_j = 1 / (1 - R_j^2), R_j^2 of z_j regressed on the other terms;
    #   per term, so an exactly collinear pair does not spoil the others
    vif = np.ones(k)
    for j in range(k):
        others = np.column_stack([np.ones(n), np.delete(z, j, axis=1)])
        coef, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
        rest = z[:, j] - others @ coef
        r2 = 1.0 - float(np.sum(rest**2)) / float(np.sum((z[:, j] - z[:, j].mean()) ** 2))
        vif[j] = np.inf if r2 >= 1.0 - 1e-12 else 1.0 / (1.0 - r2)

    terms = []
    for j, c in enumerate(names):
        b, be = float(beta[j + 1]), float(beta_err[j + 1])
        t_value = b / be if be > 0 else float("inf")
        p_value = float(2.0 * stats.t.sf(abs(t_value), dof))
        terms.append(JointFitTerm(
            name=c, label=columns[c],
            coefficient=b / float(std[j]), coefficient_err=be / float(std[j]),
            coefficient_std=b, coefficient_std_err=be,
            t_value=float(t_value), p_value=p_value, vif=float(vif[j]),
        ))
    return JointFit(
        terms=terms, n=n,
        rms_before=float(np.std(y, ddof=1)),
        rms_after=float(np.sqrt(np.sum(fit_residual**2) / dof)),
        chi2_reduced=chi2_red, dropped=dropped,
    )


def joint_fit_table(fit: JointFit, *, source_id: int, role: str, filter_: str) -> Table:
    """Rows of one joint fit for ``residuals_joint_fit_*.ecsv``."""
    return Table({
        "role": [role] * len(fit.terms),
        "id": np.full(len(fit.terms), int(source_id), dtype=np.int64),
        "filter": [str(filter_)] * len(fit.terms),
        "observable": [t.name for t in fit.terms],
        "coef": [t.coefficient for t in fit.terms],
        "coef_err": [t.coefficient_err for t in fit.terms],
        "coef_mmag_per_sigma": [1e3 * t.coefficient_std for t in fit.terms],
        "coef_mmag_per_sigma_err": [1e3 * t.coefficient_std_err for t in fit.terms],
        "p_value": [t.p_value for t in fit.terms],
        "vif": [t.vif for t in fit.terms],
        "separable": [t.separable for t in fit.terms],
        "significant": [t.significant for t in fit.terms],
        "n": np.full(len(fit.terms), fit.n, dtype=np.int64),
        "rms_before_mmag": np.full(len(fit.terms), 1e3 * fit.rms_before),
        "rms_after_mmag": np.full(len(fit.terms), 1e3 * fit.rms_after),
        "chi2_reduced": np.full(len(fit.terms), fit.chi2_reduced),
    })


def joint_fit_summary(fit: JointFit) -> str:
    """One line: significant, separable terms and the RMS before / after."""
    found = [
        (f"pier-side step {1e3 * t.coefficient:+.1f}±{1e3 * t.coefficient_err:.1f} mmag" if t.step
         else f"{t.name} {1e3 * t.coefficient_std:+.1f}±{1e3 * t.coefficient_std_err:.1f}")
        for t in fit.terms if t.significant and t.separable
    ]
    tangled = [t.name for t in fit.terms if not t.separable]
    text = (f"joint fit (mmag per 1σ): {', '.join(found) if found else 'no significant term'}"
            f"; RMS {1e3 * fit.rms_before:.1f} -> {1e3 * fit.rms_after:.1f} mmag, n = {fit.n}")
    if tangled:
        text += f"; not separable (VIF > {VIF_LIMIT:g}): {', '.join(tangled)}"
    return text


__all__ = [
    "JOINT_FIT_P",
    "RESIDUAL_OBSERVABLES",
    "VIF_LIMIT",
    "JointFit",
    "JointFitTerm",
    "ObservableResiduals",
    "ObservableTrend",
    "joint_fit",
    "joint_fit_summary",
    "joint_fit_table",
    "observable_columns",
    "observable_residuals",
    "observable_trend",
    "select_check_star",
    "time_in_night_hours",
]
