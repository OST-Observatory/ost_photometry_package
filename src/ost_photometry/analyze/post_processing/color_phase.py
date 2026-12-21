"""Colour against brightness of one source: eclipse, pulsation or transit.

Colour of a colour index ``f1-f2`` (e.g. ``B-V``) per epoch, against the
brightness Δm of the second filter:

* **differential colour** (default): ``dmag_f1 − dmag_f2`` of the two
  differential light curves (each against its comparison ensemble), matched
  on ``epoch_id``; its level is shifted to the median of the
  catalog-transformed colour rows. The common mode (clouds, extinction)
  cancels in each band. On HAT-P-20 (one night, C7) the catalog colour gave
  a false colour slope through the transit (−0.22 ± 0.05), the
  differential one none (−0.07 ± 0.05);
* **catalog colour**: the ``f1-f2`` rows of ``light_curves.ecsv`` when the
  differential product is missing.

The brightness axis is the error-weighted mean of both bands,
m̄ = (σ₂² Δm₁ + σ₁² Δm₂) / (σ₁² + σ₂²): its noise is uncorrelated with the
noise of the colour Δm₁ − Δm₂. Against Δm₂ alone the noise of band 2
enters both axes with opposite signs and fakes a negative slope
(−σ₂² / Var(Δm₂)) on flat light curves. A weighted straight line
colour = a + s̄·m̄ (+ k·(X − X̃) when the airmass X varies) is converted to
the colour change per magnitude of dimming in band 2,
s = s̄ / (1 − w₁ s̄) with w₁ = σ₂² / (σ₁² + σ₂²) (since m̄ = m₂ + w₁ (m₁ − m₂)).
k takes up the
colour-dependent extinction between the object and the ensemble (they
differ in colour), a drift along the night that is not the star:

* pulsation (RR Lyrae, Cepheids): the star is hotter when brighter, the
  colour follows the brightness over the whole cycle: s clearly positive
  (B−V ≈ +0.3…0.5 per mag in V);
* eclipse: the colour changes only inside the minima (redder when the hotter
  star is covered, bluer in the other minimum); outside it stays constant;
* planetary transit: the planet is dark in every band; only limb darkening
  makes the depth slightly band dependent: s ≈ 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from scipy import stats

#: Slope counts as significant below this p-value.
SLOPE_P = 0.01

#: Airmass term only with at least this spread in airmass …
MIN_AIRMASS_SPREAD = 0.05
#: … and when Δm and airmass are not this strongly correlated.
MAX_AIRMASS_CORRELATION = 0.9


@dataclass
class ColorSeries:
    """Matched clean epochs of one source and colour index."""

    color: str
    filter_: str
    #: ``differential`` (dmag_f1 − dmag_f2) or ``catalog`` (colour rows).
    kind: str
    #: Rows of the second filter (times, airmass) in the order of ``color_values``.
    rows: Table
    color_values: np.ndarray
    color_errors: np.ndarray
    #: Error-weighted mean brightness of both bands, minus its median (mag).
    delta_mag: np.ndarray
    #: Weight of the first band in ``delta_mag`` (σ₂² / (σ₁² + σ₂²)).
    weight_first: np.ndarray
    airmass: np.ndarray


@dataclass
class ColorSlope:
    """Weighted fit colour = a + s̄ · m̄ (+ k · (X − X̃)).

    ``slope`` is d(colour)/d(m of the second filter), converted from
    ``slope_mean`` = s̄ (per magnitude of the weighted mean brightness, the
    axis of the plot, line ``intercept + slope_mean · m̄``).
    """

    color: str
    filter_: str
    kind: str
    slope: float
    slope_err: float
    slope_mean: float
    intercept: float
    #: Colour per unit airmass at fixed m of the second filter (NaN
    #: without airmass term) …
    airmass_coef: float
    airmass_coef_err: float
    #: … and at fixed mean brightness m̄ (the fit coefficient, for plots).
    airmass_coef_mean: float
    airmass_median: float
    n: int
    chi2_reduced: float
    p_value: float

    @property
    def significant(self) -> bool:
        return bool(np.isfinite(self.p_value) and self.p_value < SLOPE_P)


def color_filters(color: str) -> tuple[str, str] | None:
    """``"B-V"`` -> ``("B", "V")``; ``None`` for anything else."""
    text = str(color or "").strip()
    if "-" not in text:
        return None
    f1, f2 = (p.strip() for p in text.split("-", 1))
    return (f1, f2) if f1 and f2 else None


def clean_rows(sub: Table) -> np.ndarray:
    """Rows without outlier, saturation or bad-epoch flag."""
    ok = np.ones(len(sub), dtype=bool)
    for name in ("flag_outlier", "flag_saturated", "flag_epoch"):
        if name in sub.colnames:
            ok &= ~np.asarray(sub[name], dtype=bool)
    return ok


def _column(sub: Table, name: str) -> np.ndarray:
    if name in sub.colnames:
        return np.asarray(sub[name], dtype=float)
    return np.full(len(sub), np.nan)


def brightness_values(sub: Table) -> tuple[np.ndarray, np.ndarray, str]:
    """Brightness of the rows in ``sub`` minus its median (mag), error, kind.

    ``dmag`` when the differential product exists, else ``mag``.
    """
    dmag = _column(sub, "dmag")
    if np.any(np.isfinite(dmag)):
        y, e, kind = dmag, _column(sub, "dmag_err"), "dmag"
    else:
        y, e, kind = _column(sub, "mag"), _column(sub, "mag_err"), "mag"
    ok = clean_rows(sub) & np.isfinite(y)
    if np.any(ok):
        y = y - np.median(y[ok])
    return y, np.abs(e), kind


def color_series(lc: Table, source_id: int, color: str) -> ColorSeries | None:
    """Colour and mean brightness of both bands on matched clean epochs.

    ``None`` without the two filters, without the colour rows (catalog
    colour, when the differential product is missing) or without a common
    clean epoch.
    """
    filters = color_filters(color)
    if filters is None or len(lc) == 0 or "epoch_id" not in lc.colnames:
        return None
    text = str(color).strip()
    ids = np.asarray(lc["id"]).astype(int)
    filts = np.asarray(lc["filter"]).astype(str)
    own = ids == int(source_id)
    sub1, sub2, subc = (lc[own & (filts == f)] for f in (*filters, text))
    if len(sub1) == 0 or len(sub2) == 0:
        return None
    y1, e1, kind1 = brightness_values(sub1)
    y2, e2, kind2 = brightness_values(sub2)
    differential = kind1 == "dmag" and kind2 == "dmag"
    if not differential and len(subc) == 0:
        return None

    def epochs(sub, ok):
        return {str(e): k for k, e in enumerate(np.asarray(sub["epoch_id"]).astype(str)) if ok[k]}

    first = epochs(sub1, clean_rows(sub1) & np.isfinite(y1))
    if not differential:
        cvals, cerrs = _column(subc, "mag"), np.abs(_column(subc, "mag_err"))
        crows = epochs(subc, clean_rows(subc) & np.isfinite(cvals))
    ok2 = clean_rows(sub2) & np.isfinite(y2)
    eid2 = np.asarray(sub2["epoch_id"]).astype(str)
    keep, other, colour_rows = [], [], []
    for j in np.flatnonzero(ok2):
        k = first.get(eid2[j])
        if k is None:
            continue
        if not differential:
            m = crows.get(eid2[j])
            if m is None:
                continue
            colour_rows.append(m)
        keep.append(j)
        other.append(k)
    if not keep:
        return None
    keep, other = np.asarray(keep), np.asarray(other)
    a1, a2 = y1[other], y2[keep]
    s1, s2 = e1[other], e2[keep]
    if differential:
        c = a1 - a2
        ce = np.hypot(s1, s2)
        level = _column(subc, "mag")[clean_rows(subc)] if len(subc) else np.array([])
        level = level[np.isfinite(level)]
        c = c - np.median(c) + (float(np.median(level)) if level.size else 0.0)
    else:
        c = cvals[np.asarray(colour_rows)]
        ce = cerrs[np.asarray(colour_rows)]
    var1, var2 = s1**2, s2**2
    good = np.isfinite(var1) & np.isfinite(var2) & (var1 + var2 > 0)
    w1 = np.full(a1.shape, 0.5)
    w1[good] = var2[good] / (var1[good] + var2[good])
    mean = w1 * a1 + (1.0 - w1) * a2
    mean = mean - np.median(mean)
    rows = sub2[keep]
    return ColorSeries(
        color=text, filter_=filters[1], kind="differential" if differential else "catalog",
        rows=rows, color_values=np.asarray(c, dtype=float), color_errors=np.asarray(ce, dtype=float),
        delta_mag=mean, weight_first=w1, airmass=_column(rows, "airmass"),
    )


def color_magnitude_slope(lc: Table, source_id: int, color: str) -> ColorSlope | None:
    """Weighted slope of the colour against the mean brightness, converted
    to d(colour)/d(m of the second filter).

    With an airmass term when the airmass spreads by at least
    ``MIN_AIRMASS_SPREAD`` and does not follow Δm (|r| <
    ``MAX_AIRMASS_CORRELATION``). Errors are scaled by √χ²_red when the
    scatter exceeds the error bars. ``None`` with fewer than 5 epochs or no
    spread in Δm.
    """
    series = color_series(lc, source_id, color)
    if series is None:
        return None
    c, ce, x, am = series.color_values, series.color_errors, series.delta_mag, series.airmass
    if c.size < 5 or np.ptp(x) <= 0:
        return None
    if not np.all(np.isfinite(ce) & (ce > 0)):
        ce = np.full(c.shape, float(np.std(c)) or 1e-3)
    columns = [np.ones_like(x), x]
    am_ok = np.all(np.isfinite(am)) and np.ptp(am) >= MIN_AIRMASS_SPREAD
    if am_ok and abs(np.corrcoef(x, am)[0, 1]) < MAX_AIRMASS_CORRELATION and c.size >= 6:
        am_median = float(np.median(am))
        columns.append(am - am_median)
    else:
        am_median = float("nan")
    design = np.column_stack(columns)
    w = 1.0 / ce**2
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    coef = cov @ (design.T @ (w * c))
    resid = c - design @ coef
    dof = max(c.size - design.shape[1], 1)
    chi2_red = float(np.sum(w * resid**2) / dof)
    errors = np.sqrt(np.diag(cov) * max(chi2_red, 1.0))
    slope_mean, slope_mean_err = float(coef[1]), float(errors[1])
    p_value = (float(2.0 * stats.t.sf(abs(slope_mean / slope_mean_err), dof))
               if slope_mean_err > 0 else float("nan"))
    # m̄ = m2 + w1 (m1 − m2)  ->  d(colour)/d m2 = s̄ / (1 − w1 s̄)
    # and the airmass term at fixed m2: k / (1 − w1 s̄)
    w1 = float(np.median(series.weight_first))
    denominator = 1.0 - w1 * slope_mean
    with_am = design.shape[1] == 3
    if abs(denominator) > 1e-3:
        slope, slope_err = slope_mean / denominator, slope_mean_err / denominator**2
        am_coef = float(coef[2]) / denominator if with_am else float("nan")
        am_err = float(errors[2]) / abs(denominator) if with_am else float("nan")
    else:
        slope = slope_err = am_coef = am_err = float("nan")
    return ColorSlope(
        color=series.color, filter_=series.filter_, kind=series.kind, slope=float(slope),
        slope_err=float(slope_err), slope_mean=slope_mean, intercept=float(coef[0]),
        airmass_coef=am_coef, airmass_coef_err=am_err,
        airmass_coef_mean=float(coef[2]) if with_am else float("nan"),
        airmass_median=am_median, n=int(c.size), chi2_reduced=chi2_red, p_value=p_value,
    )


def color_slope_summary(s: ColorSlope) -> str:
    """One line for the terminal and the figure."""
    verdict = "significant" if s.significant else "not significant"
    text = (f"{s.kind} d({s.color})/d{s.filter_} = {s.slope:+.3f} ± {s.slope_err:.3f} mag/mag "
            f"(p = {s.p_value:.1e}, {verdict}; {s.n} epochs, χ²_red {s.chi2_reduced:.2f})")
    if np.isfinite(s.airmass_coef):
        text += (f"; airmass term {1e3 * s.airmass_coef:+.1f} ± {1e3 * s.airmass_coef_err:.1f} "
                 "mmag per airmass")
    return text


__all__ = [
    "MAX_AIRMASS_CORRELATION",
    "MIN_AIRMASS_SPREAD",
    "SLOPE_P",
    "ColorSeries",
    "ColorSlope",
    "brightness_values",
    "clean_rows",
    "color_filters",
    "color_magnitude_slope",
    "color_series",
    "color_slope_summary",
]
