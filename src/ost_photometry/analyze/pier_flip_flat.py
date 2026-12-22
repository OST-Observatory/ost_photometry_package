"""Flat-field correction from the stars across a meridian flip.

After a meridian flip the field is rotated by 180° on the sensor: every star
falls on another spot, so an error ε(x, y) of the flat field shows up as a
step ε(p₁) − ε(p₀) in its light curve. Only the part of ε that is odd under
the rotation about its centre causes steps (an even part, e.g. vignetting,
maps onto itself), and only that part can be measured from the flip.

Per night with frames on both sides, the instrumental magnitudes of all
well-measured stars are fitted as

    m_ie = a_i + c_e + ε(x_ie, y_ie)

with a constant a_i per star, a common offset c_e per frame (transparency,
extinction and the common step of the flip) and ε an odd polynomial in
(x − x_c, y − y_c) / 1000 px about the rotation centre (median midpoint of
each star's positions on the two sides): linear (order 1) or up to cubic
(order 3). The fit is weighted, alternates between the fixed effects and ε,
and drops stars whose residual scatter is far above the rest (variables) and
single points beyond ``clip_sigma``. The correction m − ε(x, y) is applied
to every frame of the night, both sides; a constant is not determined (it
goes into the zero point).

HAT-P-20 (C7, one night, December 2026): star-wise flip steps 29 mmag rms
(V), mostly +21 mmag per 1000 px in y — an odd flat error of ~2 % per
1000 px; the catalog zero point on 11–12 stars per frame moved by ~7 mmag.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.table import Table

#: Length unit of the polynomial (px).
SCALE_PX = 1000.0
#: Fewer stars: linear terms only (the cubic ones would extrapolate).
MIN_STARS_CUBIC = 25


def odd_terms(order: int) -> list[tuple[int, int]]:
    """Exponents (i, j) of u^i v^j with odd i + j up to ``order``."""
    return [(i, n - i) for n in range(1, int(order) + 1, 2) for i in range(n, -1, -1)]


def odd_basis(u: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    """Columns u^i v^j (odd i + j ≤ order) for scaled coordinates."""
    return np.column_stack([u**i * v**j for i, j in odd_terms(order)])


@dataclass
class FlipFlatModel:
    """Odd flat error of one night and filter."""

    night: int
    filter_: str
    order: int
    centre: tuple[float, float]
    #: Coefficients of :func:`odd_terms` in mag (per (1000 px)^(i+j)).
    coefficients: np.ndarray
    errors: np.ndarray
    n_stars: int
    n_points: int
    #: Star-wise step rms (common mode removed) before / after, mag.
    step_rms_before: float
    step_rms_after: float
    rejected_ids: list[int] = field(default_factory=list)
    #: Per star: ``id``, mean positions ``x0, y0`` / ``x1, y1`` on the two
    #: sides, ``step`` (side 1 − side 0, common mode removed) with
    #: ``step_err``, ``predicted`` (from ε, shifted by the median offset:
    #: steps are relative to the common mode), ``rejected``.
    stars: Table = field(default_factory=Table, repr=False)

    def epsilon(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """ε(x, y) in mag; NaN for NaN positions."""
        u = (np.asarray(x, dtype=float) - self.centre[0]) / SCALE_PX
        v = (np.asarray(y, dtype=float) - self.centre[1]) / SCALE_PX
        return odd_basis(u, v, self.order) @ self.coefficients

    def gradient_text(self) -> str:
        """Linear terms in mmag per 1000 px."""
        gx, gy = self.coefficients[0], self.coefficients[1]
        ex, ey = self.errors[0], self.errors[1]
        return (f"dε/dx {1e3 * gx:+.1f} ± {1e3 * ex:.1f}, dε/dy {1e3 * gy:+.1f} ± {1e3 * ey:.1f} "
                "mmag per 1000 px")


def _star_steps(ids, epochs, side, resid):
    """Per star: mean residual on side 1 minus side 0 (common mode removed)."""
    steps = []
    for sid in np.unique(ids):
        m = ids == sid
        a, b = resid[m & (side == 0)], resid[m & (side == 1)]
        if a.size >= 3 and b.size >= 3:
            steps.append(np.mean(b) - np.mean(a))
    return np.asarray(steps)


def _star_table(keep_star, ids, x, y, side, resid0, eps, rejected) -> Table:
    rows = []
    for sid in keep_star:
        m = ids == sid
        s0, s1 = m & (side == 0), m & (side == 1)
        a, b = resid0[s0], resid0[s1]
        err = float(np.hypot(np.std(a) / np.sqrt(a.size), np.std(b) / np.sqrt(b.size)))
        rows.append((int(sid), float(np.median(x[s0])), float(np.median(y[s0])),
                     float(np.median(x[s1])), float(np.median(y[s1])), float(np.mean(b) - np.mean(a)),
                     err, float(np.mean(eps[s1]) - np.mean(eps[s0])), int(sid) in rejected))
    tbl = Table(rows=rows or None, names=("id", "x0", "y0", "x1", "y1", "step", "step_err",
                                          "predicted", "rejected"),
                dtype=(np.int64, float, float, float, float, float, float, float, bool))
    if len(tbl):
        # the common mode per frame takes up the mean of ε over the stars:
        # steps are measured up to a constant
        good = ~np.asarray(tbl["rejected"], dtype=bool)
        if np.any(good):
            tbl["predicted"] -= np.median(np.asarray(tbl["predicted"] - tbl["step"])[good])
    return tbl


def fit_flip_flat(
    data: Table,
    *,
    order: int = 1,
    min_points_per_side: int = 5,
    max_error: float = 0.03,
    clip_sigma: float = 5.0,
    n_iterations: int = 6,
    night: int = -1,
    filter_: str = "",
) -> FlipFlatModel | None:
    """Fit the odd flat error of one night and filter.

    ``data``: one row per star and frame with ``id``, ``epoch``, ``mag``,
    ``mag_err``, ``x_sensor``, ``y_sensor``, ``pier_flip``. Stars need
    ``min_points_per_side`` points with errors below ``max_error`` (mag) on
    each side. ``None`` without both sides or with fewer than 8 such stars.
    """
    ids = np.asarray(data["id"]).astype(np.int64)
    epochs = np.asarray(data["epoch"]).astype(str)
    mag = np.asarray(data["mag"], dtype=float)
    err = np.abs(np.asarray(data["mag_err"], dtype=float))
    x = np.asarray(data["x_sensor"], dtype=float)
    y = np.asarray(data["y_sensor"], dtype=float)
    side = np.asarray(data["pier_flip"], dtype=float)
    ok = (np.isfinite(mag) & np.isfinite(err) & (err > 0) & (err < max_error)
          & np.isfinite(x) & np.isfinite(y) & np.isin(side, (0.0, 1.0)))
    if not (np.any(ok & (side == 0)) and np.any(ok & (side == 1))):
        return None
    keep_star = []
    for sid in np.unique(ids[ok]):
        m = ok & (ids == sid)
        if np.count_nonzero(m & (side == 0)) >= min_points_per_side and np.count_nonzero(
                m & (side == 1)) >= min_points_per_side:
            keep_star.append(sid)
    if len(keep_star) < 8:
        return None
    if order > 1 and len(keep_star) < MIN_STARS_CUBIC:
        order = 1
    ok &= np.isin(ids, keep_star)
    ids, epochs, mag, err, x, y, side = (a[ok] for a in (ids, epochs, mag, err, x, y, side))

    # rotation centre: midpoint of each star's mean positions on the two sides
    mids = []
    for sid in keep_star:
        m = ids == sid
        mids.append(((np.median(x[m & (side == 0)]) + np.median(x[m & (side == 1)])) / 2,
                     (np.median(y[m & (side == 0)]) + np.median(y[m & (side == 1)])) / 2))
    centre = (float(np.median([p[0] for p in mids])), float(np.median([p[1] for p in mids])))
    basis = odd_basis((x - centre[0]) / SCALE_PX, (y - centre[1]) / SCALE_PX, order)

    star_index = np.searchsorted(np.asarray(keep_star), ids)
    epoch_values, epoch_index = np.unique(epochs, return_inverse=True)
    # a floor: flat structure on scales below the polynomial is not in the errors
    w = 1.0 / (err**2 + 0.002**2)
    use = np.ones(ids.size, dtype=bool)
    coef = np.zeros(basis.shape[1])
    a = np.zeros(len(keep_star))
    c = np.zeros(epoch_values.size)
    rejected: set[int] = set()

    def fixed_effects(model):
        nonlocal a, c
        for _ in range(3):
            r = mag - model - c[epoch_index]
            a = np.bincount(star_index, weights=w * use * r, minlength=a.size) / np.maximum(
                np.bincount(star_index, weights=w * use, minlength=a.size), 1e-12)
            r = mag - model - a[star_index]
            c = np.bincount(epoch_index, weights=w * use * r, minlength=c.size) / np.maximum(
                np.bincount(epoch_index, weights=w * use, minlength=c.size), 1e-12)

    fixed_effects(np.zeros(ids.size))
    resid0 = mag - a[star_index] - c[epoch_index]
    cov = np.eye(basis.shape[1])
    for _ in range(n_iterations):
        model = basis @ coef
        fixed_effects(model)
        r = mag - a[star_index] - c[epoch_index]
        # within-star demeaning removes what a_i can absorb
        bw = use * w
        sums = np.vstack([np.bincount(star_index, weights=bw * basis[:, k], minlength=a.size)
                          for k in range(basis.shape[1])]).T
        norm = np.maximum(np.bincount(star_index, weights=bw, minlength=a.size), 1e-12)
        centred = basis - (sums / norm[:, None])[star_index]
        lhs = centred.T @ (centred * bw[:, None])
        coef = np.linalg.solve(lhs, centred.T @ (bw * r))
        resid = r - basis @ coef
        dof = max(int(np.count_nonzero(use)) - a.size - c.size - coef.size, 1)
        chi2_red = float(np.sum(bw * resid**2) / dof)
        cov = np.linalg.inv(lhs) * max(chi2_red, 1.0)
        # clip points and variable stars
        sigma = np.sqrt(1.0 / w) * np.sqrt(max(chi2_red, 1.0))
        use = np.abs(resid) < clip_sigma * sigma
        star_rms = np.array([np.sqrt(np.mean((resid[star_index == k] / sigma[star_index == k]) ** 2))
                             for k in range(a.size)])
        limit = np.median(star_rms) + clip_sigma * 1.4826 * np.median(np.abs(star_rms - np.median(star_rms)))
        bad = star_rms > limit
        rejected = {int(keep_star[k]) for k in np.flatnonzero(bad)}
        use &= ~bad[star_index]
    fixed_effects(basis @ coef)
    resid1 = mag - a[star_index] - c[epoch_index] - basis @ coef
    good = ~np.isin(ids, list(rejected))
    step_rms_before = float(np.std(_star_steps(ids[good], epochs[good], side[good], resid0[good])))
    step_rms_after = float(np.std(_star_steps(ids[good], epochs[good], side[good], resid1[good])))
    return FlipFlatModel(
        night=int(night), filter_=str(filter_), order=int(order), centre=centre,
        coefficients=coef, errors=np.sqrt(np.diag(cov)), n_stars=a.size - len(rejected),
        n_points=int(np.count_nonzero(use)), step_rms_before=step_rms_before,
        step_rms_after=step_rms_after, rejected_ids=sorted(rejected),
        stars=_star_table(keep_star, ids, x, y, side, resid0, basis @ coef, rejected),
    )


def flip_flat_summary(model: FlipFlatModel) -> str:
    """One line for the terminal."""
    text = (f"night {model.night}: {model.n_stars} stars, order {model.order}, "
            f"{model.gradient_text()}; star-wise flip steps {1e3 * model.step_rms_before:.1f} -> "
            f"{1e3 * model.step_rms_after:.1f} mmag rms")
    if model.rejected_ids:
        text += f"; left out (variable?): {', '.join(str(i) for i in model.rejected_ids[:8])}"
    return text


def flip_flat_table(models: list[FlipFlatModel]) -> Table:
    """``pier_flip_flat.ecsv``: one row per filter and night."""
    rows = []
    for m in models:
        terms = ";".join(f"u{i}v{j}" for i, j in odd_terms(m.order))
        rows.append((m.filter_, m.night, m.order, m.centre[0], m.centre[1], terms,
                     ";".join(f"{c:.6g}" for c in m.coefficients),
                     ";".join(f"{e:.3g}" for e in m.errors), m.n_stars, m.n_points,
                     m.step_rms_before, m.step_rms_after,
                     ";".join(str(i) for i in m.rejected_ids)))
    return Table(rows=rows or None,
                 names=("filter", "night", "order", "x_centre", "y_centre", "terms", "coefficients",
                        "errors", "n_stars", "n_points", "step_rms_before", "step_rms_after",
                        "rejected_ids"),
                 dtype=("U16", np.int64, np.int64, float, float, "U64", "U200", "U200", np.int64,
                        np.int64, float, float, "U200"))


__all__ = [
    "MIN_STARS_CUBIC",
    "SCALE_PX",
    "FlipFlatModel",
    "fit_flip_flat",
    "flip_flat_summary",
    "flip_flat_table",
    "odd_basis",
    "odd_terms",
]
