"""Simple shape benchmark of a light curve: constant, sinusoid, trapezoid.

No MCMC: weighted least squares on the differential light curve (``dmag``;
relative flux for Clear), flagged points and bad epochs left out.

* **constant** — is the star variable at all? χ²/ν ≫ 1 and p ≈ 0: yes (or
  the errors are too small: compare with a quiet star);
* **sinusoid** with the period P (needs P and t₀): pulsating / rotating stars;
* **trapezoid minimum** at t₀ (needs P and t₀): transits and eclipses; free
  depth, total duration, ingress fraction and a small shift of the centre
  (±0.02 in phase), grid search over the non-linear ones.

The Bayesian information criterion BIC = χ² + k ln N compares models with
different numbers of parameters k: the lowest wins, ΔBIC > 10 is strong
evidence. χ²/ν of the best model near 1 means the model describes the data
down to the noise; well above 1 means structure is left (or the errors are
underestimated).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.table import Table
from scipy import stats

from .period_search import period_series

SHAPE_MODELS = ("constant", "sinusoid", "trapezoid")

#: Shifts of the trapezoid centre against t0 (phase).
CENTRE_SHIFTS = np.linspace(-0.02, 0.02, 21)
#: Ingress + egress as a fraction of the total duration (1 = V shape).
INGRESS_FRACTIONS = np.linspace(0.0, 1.0, 11)


@dataclass
class ShapeFit:
    """Weighted least-squares fit of one model."""

    model: str
    chi2: float
    dof: int
    n_params: int
    n_points: int
    params: dict = field(default_factory=dict)
    #: Model on ``phase_grid`` (centred phase, minimum at 0) or ``time_grid``.
    grid: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    curve: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)

    @property
    def chi2_reduced(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else float("nan")

    @property
    def p_value(self) -> float:
        return float(stats.chi2.sf(self.chi2, self.dof)) if self.dof > 0 else float("nan")

    @property
    def bic(self) -> float:
        return float(self.chi2 + self.n_params * np.log(max(self.n_points, 1)))


def centred_phase(t: np.ndarray, t0: float, period: float) -> np.ndarray:
    """Phase in [−0.5, 0.5), minimum / transit at 0."""
    return np.mod((np.asarray(t, dtype=float) - float(t0)) / float(period) + 0.5, 1.0) - 0.5


def _weighted_linear(design: np.ndarray, y: np.ndarray, w: np.ndarray):
    lhs = design.T @ (design * w[:, None])
    coef = np.linalg.solve(lhs, design.T @ (w * y))
    resid = y - design @ coef
    return coef, float(np.sum(w * resid**2))


def fit_constant(y: np.ndarray, e: np.ndarray) -> ShapeFit:
    w = 1.0 / e**2
    level = float(np.sum(w * y) / np.sum(w))
    chi2 = float(np.sum(w * (y - level) ** 2))
    return ShapeFit("constant", chi2, y.size - 1, 1, y.size, {"level": level},
                    np.array([-0.5, 0.5]), np.array([level, level]))


def fit_sinusoid(phase: np.ndarray, y: np.ndarray, e: np.ndarray) -> ShapeFit:
    w = 1.0 / e**2
    arg = 2.0 * np.pi * phase
    coef, chi2 = _weighted_linear(np.column_stack([np.ones_like(y), np.cos(arg), np.sin(arg)]), y, w)
    grid = np.linspace(-0.5, 0.5, 400)
    curve = coef[0] + coef[1] * np.cos(2 * np.pi * grid) + coef[2] * np.sin(2 * np.pi * grid)
    amplitude = float(np.hypot(coef[1], coef[2]))
    return ShapeFit("sinusoid", chi2, y.size - 3, 3, y.size,
                    {"level": float(coef[0]), "semi_amplitude": amplitude}, grid, curve)


def trapezoid_profile(phase: np.ndarray, centre: float, width: float, ingress: float) -> np.ndarray:
    """1 inside the flat bottom, 0 outside, linear in ingress / egress.

    ``width`` is the total duration (phase), ``ingress`` the fraction of it
    spent in ingress + egress (0: box, 1: V shape).
    """
    half = 0.5 * width
    edge = 0.5 * ingress * width
    d = np.abs(np.asarray(phase) - centre)
    if edge <= 0:
        return (d <= half).astype(float)
    return np.clip((half - d) / edge, 0.0, 1.0)


def fit_trapezoid(
    phase: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    *,
    duration_phase: float | None = None,
) -> ShapeFit | None:
    """Trapezoid minimum near phase 0 (grid in centre, width, ingress).

    ``duration_phase`` (known total duration / P) narrows the width grid to
    ±50 % around it. ``None`` without points inside any trial minimum.
    """
    w = 1.0 / e**2
    if duration_phase is not None and duration_phase > 0:
        widths = np.linspace(0.5, 1.5, 11) * float(duration_phase)
    else:
        widths = np.geomspace(0.01, 0.3, 25)
    widths = widths[widths < 0.9]
    ones = np.ones_like(y)
    best = None
    for centre in CENTRE_SHIFTS:
        for width in widths:
            for ingress in INGRESS_FRACTIONS:
                prof = trapezoid_profile(phase, centre, width, ingress)
                if np.count_nonzero(prof > 0) < 3 or np.all(prof > 0):
                    continue
                coef, chi2 = _weighted_linear(np.column_stack([ones, prof]), y, w)
                if coef[1] <= 0:  # a minimum: fainter, larger magnitude
                    continue
                if best is None or chi2 < best[0]:
                    best = (chi2, centre, width, ingress, coef)
    if best is None:
        return None
    chi2, centre, width, ingress, coef = best
    grid = np.linspace(-0.5, 0.5, 800)
    curve = coef[0] + coef[1] * trapezoid_profile(grid, centre, width, ingress)
    return ShapeFit(
        "trapezoid", float(chi2), y.size - 5, 5, y.size,
        {"level": float(coef[0]), "depth": float(coef[1]), "centre_phase": float(centre),
         "width_phase": float(width), "ingress_fraction": float(ingress)},
        grid, curve,
    )


def shape_series(sub: Table):
    """``(t, y, e)`` of the clean points (``dmag``; Clear: −2.5 log flux)."""
    series = period_series(sub)
    if series is None:
        return None
    t, y, e, _scale = series
    return t, y, e


def fit_shapes(
    sub: Table,
    *,
    period: float | None = None,
    t0: float | None = None,
    duration: float | None = None,
) -> list[ShapeFit]:
    """Constant, and with ``period`` / ``t0`` (BJD_TDB) sinusoid and
    trapezoid, on the light curve of one source and filter (``sub``).

    ``duration`` in days narrows the trapezoid width grid.
    """
    series = shape_series(sub)
    if series is None:
        return []
    t, y, e = series
    fits = [fit_constant(y, e)]
    if period is not None and t0 is not None and period > 0 and y.size > 6:
        phase = centred_phase(t, t0, period)
        fits.append(fit_sinusoid(phase, y, e))
        trapezoid = fit_trapezoid(phase, y, e,
                                  duration_phase=(duration / period) if duration else None)
        if trapezoid is not None:
            fits.append(trapezoid)
    return fits


def best_fit(fits: list[ShapeFit]) -> ShapeFit | None:
    """Model with the lowest BIC."""
    return min(fits, key=lambda f: f.bic) if fits else None


def shape_summary(fits: list[ShapeFit]) -> str:
    """One line: χ²/ν per model, ΔBIC against the best."""
    best = best_fit(fits)
    if best is None:
        return "no clean points"
    parts = []
    for f in fits:
        text = f"{f.model} χ²/ν {f.chi2_reduced:.2f}"
        text += " (best)" if f is best else f" (ΔBIC {f.bic - best.bic:+.0f})"
        parts.append(text)
    extra = ""
    if best.model == "trapezoid":
        extra = (f"; depth {1e3 * best.params['depth']:.1f} mmag, "
                 f"duration {best.params['width_phase']:.3f} in phase")
    elif best.model == "sinusoid":
        extra = f"; semi-amplitude {1e3 * best.params['semi_amplitude']:.1f} mmag"
    elif best.p_value < 1e-3:
        extra = "; constant is best of these, but χ² says variable: other shape or errors too small"
    return ", ".join(parts) + extra


def shape_fits_table(rows: list[tuple[int, str, str, ShapeFit, bool]]) -> Table:
    """``shape_fits.ecsv``: one row per source, filter and model."""
    names = ("id", "object_name", "filter", "model", "chi2", "dof", "chi2_reduced", "p_value",
             "bic", "n_params", "n_points", "best", "depth_mag", "semi_amplitude_mag",
             "width_phase", "centre_phase", "ingress_fraction")
    data = [
        (int(sid), str(name), str(filt), f.model, f.chi2, f.dof, f.chi2_reduced, f.p_value, f.bic,
         f.n_params, f.n_points, bool(is_best), f.params.get("depth", np.nan),
         f.params.get("semi_amplitude", np.nan), f.params.get("width_phase", np.nan),
         f.params.get("centre_phase", np.nan), f.params.get("ingress_fraction", np.nan))
        for sid, name, filt, f, is_best in rows
    ]
    dtypes = (np.int64, "U64", "U16", "U16", float, np.int64, float, float, float, np.int64,
              np.int64, bool, float, float, float, float, float)
    return Table(rows=data or None, names=names, dtype=dtypes)


__all__ = [
    "SHAPE_MODELS",
    "ShapeFit",
    "best_fit",
    "centred_phase",
    "fit_constant",
    "fit_shapes",
    "fit_sinusoid",
    "fit_trapezoid",
    "shape_fits_table",
    "shape_series",
    "shape_summary",
    "trapezoid_profile",
]
