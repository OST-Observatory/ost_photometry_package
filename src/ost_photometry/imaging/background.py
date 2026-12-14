"""Sky level, background neutralisation and gradient removal."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from astropy.stats import SigmaClip, sigma_clipped_stats

#: Pixels used for the sky statistics (subsampled for speed).
_MAX_SAMPLES = 2_000_000


def _sample(data: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    good = np.isfinite(values)
    if mask is not None:
        good &= ~np.asarray(mask, dtype=bool)
    values = values[good]
    step = max(1, values.size // _MAX_SAMPLES)
    return values[::step]


def sky_level(data: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Sky median and robust standard deviation (sigma-clipped)."""
    values = _sample(data, mask)
    if values.size == 0:
        return 0.0, 1.0
    _mean, median, std = sigma_clipped_stats(values, sigma=3.0, maxiters=5)
    return float(median), float(std) if std > 0 else 1.0


def neutralize_background(
    channels: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Subtract each channel's sky level, so the sky is grey (zero) in all.

    Returns the channels and the subtracted levels.
    """
    out, levels = {}, {}
    for name, data in channels.items():
        level, _std = sky_level(data)
        out[name] = np.asarray(data, dtype=np.float32) - np.float32(level)
        levels[name] = level
    return out, levels


def source_mask(data: np.ndarray, *, nsigma: float = 1.5, npixels: int = 5,
                block: int = 4, dilate: int = 3,
                border_background_fraction: float | None = None) -> np.ndarray:
    """Pixels of stars and extended objects (to keep them out of the sky model).

    Detection runs on a ``block`` x ``block`` binned image, so faint halos of
    galaxies and nebulae (below the noise of single pixels) are found too.
    With ``border_background_fraction`` a detection that touches the frame
    border and covers more than that fraction of the frame is taken for sky
    structure (gradient, flat residual) and left unmasked.
    """
    from photutils.segmentation import detect_sources
    from scipy.ndimage import binary_dilation

    values = np.asarray(data, dtype=float)
    level, _std = sky_level(values)
    values = np.nan_to_num(values, nan=level) - level
    h, w = values.shape
    hb, wb = h // block, w // block
    binned = values[: hb * block, : wb * block].reshape(hb, block, wb, block).mean(axis=(1, 3))
    _level, std = sky_level(binned)
    segments = detect_sources(binned, nsigma * std, n_pixels=npixels)
    if segments is not None and border_background_fraction is not None:
        edge = np.unique(np.concatenate([segments.data[0], segments.data[-1],
                                         segments.data[:, 0], segments.data[:, -1]]))
        limit = float(border_background_fraction) * binned.size
        sky_like = [label for label, area in zip(segments.labels, segments.areas, strict=True)
                    if label in edge and area > limit]
        if sky_like:
            segments.remove_labels(sky_like)
            if len(segments.labels) == 0:
                segments = None
    small = np.zeros(binned.shape, dtype=bool) if segments is None else segments.data > 0
    if dilate > 0 and small.any():
        small = binary_dilation(small, iterations=int(dilate))
    if segments is not None:
        # Extended objects (galaxies, nebulae, bright stars) have halos far
        # below the detection limit: grow them by half their size.
        from scipy.ndimage import distance_transform_edt

        areas = np.asarray(segments.areas, dtype=float)
        for label, area in zip(segments.labels, areas, strict=True):
            if area < 100:
                continue
            grow = int(np.ceil(0.5 * np.sqrt(area)))
            ys, xs = np.nonzero(segments.data == label)
            r0, r1 = max(ys.min() - grow, 0), min(ys.max() + grow + 1, binned.shape[0])
            c0, c1 = max(xs.min() - grow, 0), min(xs.max() + grow + 1, binned.shape[1])
            region = segments.data[r0:r1, c0:c1] != label
            small[r0:r1, c0:c1] |= distance_transform_edt(region) <= grow
    mask = np.zeros((h, w), dtype=bool)
    mask[: hb * block, : wb * block] = np.repeat(np.repeat(small, block, axis=0), block, axis=1)
    return mask


def cosmetic_correction(data: np.ndarray, *, nsigma: float = 5.0) -> tuple[np.ndarray, int]:
    """Replace cold pixels (far below their 3x3 median and the sky) by that median.

    Dead or cold pixels at the same detector position in every frame survive
    an undithered stack and show as black dots once stretched. Bright
    outliers are left alone (undersampled star cores look alike).
    """
    from scipy.ndimage import median_filter

    values = np.asarray(data, dtype=np.float32)
    level, std = sky_level(values)
    local = median_filter(values, size=3, mode="nearest")
    # far below the neighbours AND below the sky: star flanks are above it
    cold = ((local - values) > nsigma * std) & (values < level - 3.0 * std)
    if cold.any():
        values = np.where(cold, local, values)
    return values, int(np.count_nonzero(cold))


#: Detections touching the border and larger than this fraction of the frame
#: are sky structure for :func:`remove_gradient`, not objects.
_BORDER_SKY_FRACTION = 0.01

#: Values of ``method`` in :func:`remove_gradient`.
GRADIENT_METHODS = ("polynomial", "rbf", "background2d")

#: Highest polynomial degree tried with ``degree="auto"``.
MAX_AUTO_DEGREE = 4

#: Smoothing values tried with ``smoothing="auto"`` (thin-plate spline on
#: coordinates from -1 to 1 along the longer side and tile levels in units of
#: their scatter around a plane), from stiff (almost a plane) to flexible.
RBF_SMOOTHINGS = tuple(float(v) for v in np.logspace(2, -4, 13))

#: Folds of the cross-validation over the sky tiles.
_CV_FOLDS = 5


@dataclass
class GradientFit:
    """Sky model of :func:`fit_gradient` and how it was chosen."""

    #: Model minus its median (full image), ``None``: no fit possible
    model: np.ndarray | None
    method: str
    #: Polynomial degree (0: no gradient found); ``None`` for the others
    degree: int | None = None
    #: Thin-plate-spline smoothing (``None``: constant or plane chosen / not rbf)
    smoothing: float | None = None
    #: Sky tiles used / all tiles of the grid (objects take the others)
    tiles_used: int = 0
    tiles_total: int = 0
    #: 1st to 99th percentile of the model in units of the sky noise per pixel
    amplitude: float = 0.0
    #: Why there is no model
    reason: str | None = None
    #: Fitted function (normalised coordinates, values in ``_unit``),
    #: coordinate scale, image shape and the subtracted median
    _predict: object = field(default=None, repr=False)
    _unit: float = field(default=1.0, repr=False)
    _scale: float = field(default=1.0, repr=False)
    _shape: tuple[int, int] = field(default=(0, 0), repr=False)
    _median: float = field(default=0.0, repr=False)

    def evaluate_grid(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Model (minus its median, as :attr:`model`) on the grid of pixel
        coordinates ``rows`` x ``cols`` of the fitted image (any real values,
        e.g. the pixel centres of an unbinned image in binned units).
        Polynomials are evaluated row by column without a point list."""
        rows = np.asarray(rows, dtype=float)
        cols = np.asarray(cols, dtype=float)
        if self.degree == 0 or self._predict is None:
            if self.degree == 0:
                return np.zeros((rows.size, cols.size), dtype=np.float32)
            raise ValueError(f"no model to evaluate ({self.method}, {self.reason})")
        h, w = self._shape
        yn = (rows - 0.5 * h) / self._scale
        xn = (cols - 0.5 * w) / self._scale
        if isinstance(self._predict, _Polynomial):
            values = self._predict.grid(yn, xn)
        else:
            yy, xx = np.meshgrid(yn, xn, indexing="ij")
            values = np.asarray(self._predict(np.column_stack([yy.ravel(), xx.ravel()])))
            values = values.reshape(rows.size, cols.size)
        return (values * self._unit - self._median).astype(np.float32)

    @property
    def sky_fraction(self) -> float:
        return self.tiles_used / self.tiles_total if self.tiles_total else 0.0

    def summary(self) -> dict[str, object]:
        out: dict[str, object] = {"method": self.method,
                                  "sky_tiles": f"{self.tiles_used}/{self.tiles_total}",
                                  "amplitude": round(self.amplitude, 3)}
        if self.degree is not None:
            out["degree"] = self.degree
        if self.smoothing is not None:
            out["smoothing"] = float(f"{self.smoothing:.3g}")
        if self.reason:
            out["reason"] = self.reason
        return out


def _tile_grid(shape: tuple[int, int], tiles: int) -> tuple[int, int]:
    h, w = shape
    return (max(2, int(round(tiles * h / max(h, w)))), max(2, int(round(tiles * w / max(h, w)))))


def _tile_samples(values: np.ndarray, mask: np.ndarray, tiles: int
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sigma-clipped sky medians of a ``tiles``-wide grid (well covered tiles only)."""
    h, w = values.shape
    ny, nx = _tile_grid(values.shape, tiles)
    ys, xs, levels = [], [], []
    for i in range(ny):
        for j in range(nx):
            r0, r1 = i * h // ny, (i + 1) * h // ny
            c0, c1 = j * w // nx, (j + 1) * w // nx
            tile, tile_mask = values[r0:r1, c0:c1], mask[r0:r1, c0:c1]
            good = np.isfinite(tile) & ~tile_mask
            if good.mean() < 0.5:
                continue
            _m, median, _s = sigma_clipped_stats(tile[good], sigma=2.5, maxiters=5)
            ys.append(0.5 * (r0 + r1))
            xs.append(0.5 * (c0 + c1))
            levels.append(median)
    return np.asarray(ys), np.asarray(xs), np.asarray(levels)


def _poly_terms(y: np.ndarray, x: np.ndarray, degree: int) -> np.ndarray:
    return np.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)],
                    axis=-1)


class _Polynomial:
    """2-D polynomial (coefficients in the order of :func:`_poly_terms`)."""

    def __init__(self, coeffs: np.ndarray, degree: int):
        self.coeffs, self.degree = coeffs, degree

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return _poly_terms(points[:, 0], points[:, 1], self.degree) @ self.coeffs

    def grid(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Values on the grid ``y`` x ``x`` (one image of memory)."""
        out = np.zeros((y.size, x.size))
        k = 0
        for i in range(self.degree + 1):
            for j in range(self.degree + 1 - i):
                out += np.multiply.outer(self.coeffs[k] * y**j, x**i)
                k += 1
        return out


def _poly_candidate(degree: int):
    """Least-squares polynomial of ``degree``: ``fit(points, values) -> predict``."""
    def fit(points: np.ndarray, values: np.ndarray):
        coeffs, *_ = np.linalg.lstsq(_poly_terms(points[:, 0], points[:, 1], degree), values,
                                     rcond=None)
        return _Polynomial(coeffs, degree)
    fit.n_params = (degree + 1) * (degree + 2) // 2
    return fit


def _rbf_candidate(smoothing: float):
    """Thin-plate spline with ``smoothing`` (values in units of their scatter)."""
    def fit(points: np.ndarray, values: np.ndarray):
        from scipy.interpolate import RBFInterpolator

        return RBFInterpolator(points, values, kernel="thin_plate_spline",
                               smoothing=smoothing, degree=1)
    fit.n_params = 3
    return fit


def _robust_fit(candidate, points: np.ndarray, values: np.ndarray, floor: float):
    """Fit, reject tiles more than 3 sigma off (objects, faint halos), refit."""
    use = np.ones(values.size, dtype=bool)
    predict = candidate(points, values)
    for _ in range(5):
        residual = values - predict(points)
        spread = 1.4826 * np.median(np.abs(residual[use] - np.median(residual[use])))
        new_use = np.abs(residual) <= 3.0 * max(spread, floor)
        if new_use.sum() < 2 * candidate.n_params or np.array_equal(new_use, use):
            break
        use = new_use
        predict = candidate(points[use], values[use])
    return predict, use


def _select(candidates: list, points: np.ndarray, values: np.ndarray, floor: float,
            clip: float) -> int:
    """Index of the simplest candidate within one standard error of the best
    cross-validated (clipped squared) error over the sky tiles."""
    folds = np.random.default_rng(0).permutation(values.size) % _CV_FOLDS
    losses = np.zeros((len(candidates), values.size))
    for k, candidate in enumerate(candidates):
        for fold in range(_CV_FOLDS):
            test = folds == fold
            if (~test).sum() < 2 * candidate.n_params:
                losses[k, test] = np.inf
                continue
            predict, _use = _robust_fit(candidate, points[~test], values[~test], floor)
            losses[k, test] = np.minimum((values[test] - predict(points[test])) ** 2, clip**2)
    mean = losses.mean(axis=1)
    best = int(np.argmin(mean))
    limit = mean[best] + losses[best].std() / np.sqrt(values.size)
    return int(np.flatnonzero(mean <= limit)[0])


def _evaluate(predict, shape: tuple[int, int], scale: float) -> np.ndarray:
    """``predict`` on a coarse grid, spline-interpolated to the full image."""
    from scipy.ndimage import zoom

    h, w = shape
    step = max(1, max(h, w) // 256)
    ny, nx = max(2, (h - 1) // step + 1), max(2, (w - 1) // step + 1)
    yy, xx = np.meshgrid(np.linspace(0, h - 1, ny), np.linspace(0, w - 1, nx), indexing="ij")
    points = np.column_stack([(yy.ravel() - 0.5 * h) / scale, (xx.ravel() - 0.5 * w) / scale])
    coarse = np.asarray(predict(points), dtype=np.float32).reshape(ny, nx)
    if (ny, nx) == (h, w):
        return coarse
    return zoom(coarse, (h / ny, w / nx), order=3, mode="nearest", grid_mode=False)


def _fit_tiles(values: np.ndarray, mask: np.ndarray, method: str, degree: int | str,
               smoothing: float | str, tiles: int,
               max_degree: int = MAX_AUTO_DEGREE) -> GradientFit:
    """Polynomial or thin-plate-spline fit to the sky tiles."""
    h, w = values.shape
    ny, nx = _tile_grid(values.shape, tiles)
    ys, xs, levels = _tile_samples(values, np.asarray(mask, dtype=bool), tiles)
    fit = GradientFit(None, method, tiles_used=int(levels.size), tiles_total=ny * nx)
    scale = 0.5 * float(max(h, w))
    points = np.column_stack([(ys - 0.5 * h) / scale, (xs - 0.5 * w) / scale])
    # scatter of the tile levels around a robust plane: unit of the values
    # and floor of the rejection (no rejection of tiles that fit perfectly)
    if levels.size >= 6:
        _plane, use = _robust_fit(_poly_candidate(1), points, levels, 0.0)
        residual = levels - _plane(points)
        unit = 1.4826 * float(np.median(np.abs(residual[use] - np.median(residual[use]))))
    else:
        unit = 0.0
    unit = unit if unit > 0 else float(np.std(levels)) if levels.size else 1.0
    unit = unit if unit > 0 else 1.0
    centre = float(np.median(levels)) if levels.size else 0.0
    scaled = (levels - centre) / unit

    if method == "polynomial":
        degrees = range(max_degree + 1) if degree == "auto" else [int(degree)]
        candidates = [_poly_candidate(d) for d in degrees]
        labels = [(d, None) for d in degrees]
    else:
        smooth = RBF_SMOOTHINGS if smoothing == "auto" else [float(smoothing)]
        candidates = [_poly_candidate(0), _poly_candidate(1)] if smoothing == "auto" else []
        labels = [(0, None), (1, None)] if smoothing == "auto" else []
        candidates += [_rbf_candidate(s) for s in smooth]
        labels += [(None, s) for s in smooth]
    usable = [k for k, c in enumerate(candidates) if levels.size >= 2 * c.n_params + 2]
    if not usable:
        fit.reason = f"too few sky tiles ({levels.size} of {ny * nx})"
        return fit
    candidates = [candidates[k] for k in usable]
    labels = [labels[k] for k in usable]
    choice = _select(candidates, points, scaled, 0.5, 4.0) if len(candidates) > 1 else 0
    predict, _use = _robust_fit(candidates[choice], points, scaled, 0.5)
    fit.degree, fit.smoothing = labels[choice]
    if fit.degree == 0:
        fit.model = np.zeros(values.shape, dtype=np.float32)
        return fit
    model = _evaluate(predict, values.shape, scale) * np.float32(unit)
    fit._predict, fit._unit, fit._scale, fit._shape = predict, unit, scale, (h, w)
    fit._median = float(np.median(model))
    fit.model = model - np.float32(fit._median)
    return fit


def _gradient_fit(values: np.ndarray, mask: np.ndarray, method: str, degree: int | str,
                  smoothing: float | str, tiles: int, box: int | None) -> GradientFit:
    if method == "background2d":
        from photutils.background import Background2D, MedianBackground

        box = int(box) if box else max(32, min(values.shape) // 8)
        background = Background2D(
            np.nan_to_num(values, nan=float(np.nanmedian(values))), box,
            mask=mask, filter_size=3, sigma_clip=SigmaClip(sigma=3.0),
            bkg_estimator=MedianBackground(), exclude_percentile=50.0,
        )
        model = background.background.astype(np.float32)
        n = int(np.prod(background.background_mesh.shape))
        return GradientFit(model - np.float32(np.median(model)), method,
                           tiles_used=n, tiles_total=n)
    return _fit_tiles(values, mask, method, degree, smoothing, tiles)


#: Highest polynomial degree of the first pass of :func:`fit_gradient`.
_FIRST_PASS_DEGREE = 2


def fit_gradient(
    data: np.ndarray,
    *,
    method: str = "rbf",
    degree: int | str = "auto",
    smoothing: float | str = "auto",
    tiles: int = 16,
    box: int | None = None,
    mask: np.ndarray | None = None,
) -> GradientFit:
    """Smooth sky model of ``data`` (see :func:`remove_gradient`)."""
    if method not in GRADIENT_METHODS:
        raise ValueError(f"method must be one of {GRADIENT_METHODS}, got {method!r}")
    if degree != "auto" and not (isinstance(degree, (int, np.integer)) and degree >= 0):
        raise ValueError(f"degree must be 'auto' or an integer >= 0, got {degree!r}")
    if smoothing != "auto" and not (isinstance(smoothing, (int, float)) and smoothing >= 0):
        raise ValueError(f"smoothing must be 'auto' or a number >= 0, got {smoothing!r}")
    values = np.asarray(data, dtype=float)
    if mask is None:
        # A strong gradient is itself "detected" as an extended object and
        # masked away (half the frame for a 5 % flat residual): a first fit
        # flattens the image, and the mask found on it keeps only stars and
        # objects. The first fit is stiff (polynomial up to degree 2): a
        # flexible model would remove an object that touches the border
        # (taken for sky there) and so hide it from the second mask, which
        # therefore masks everything that still stands out. background2d
        # follows objects anyway and keeps its own passes.
        mask = source_mask(values, border_background_fraction=_BORDER_SKY_FRACTION)
        if method == "background2d":
            first = _gradient_fit(values, mask, method, degree, smoothing, tiles, box)
            border_sky = _BORDER_SKY_FRACTION
        else:
            first = _fit_tiles(values, mask, "polynomial", "auto", "auto", tiles,
                               max_degree=_FIRST_PASS_DEGREE)
            border_sky = None
        if first.model is not None and first.degree != 0:
            mask = source_mask(values - first.model, border_background_fraction=border_sky)
    fit = _gradient_fit(values, mask, method, degree, smoothing, tiles, box)
    if fit.model is not None:
        _level, noise = sky_level(values - fit.model, mask)
        low, high = np.percentile(fit.model[:: 4, :: 4], [1, 99])
        fit.amplitude = float(high - low) / noise
    return fit


def remove_gradient(
    data: np.ndarray,
    *,
    method: str = "rbf",
    degree: int | str = "auto",
    smoothing: float | str = "auto",
    tiles: int = 16,
    box: int | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a smooth sky model, keeping the mean level.

    The sky is sampled on a ``tiles``-wide grid (sigma-clipped median of the
    unmasked pixels of every tile with at least half of them sky); tiles
    that deviate from the fit are rejected iteratively. The model complexity
    is chosen by cross-validation over the sky tiles: the simplest candidate
    whose error on left-out tiles is within one standard error of the best.
    A constant wins when there is no gradient; nothing is subtracted then.

    ``rbf`` (default): a thin-plate spline through the tiles (like Siril's
    RBF background extraction); ``smoothing="auto"`` chooses among a
    constant, a plane and splines from stiff to flexible. Follows the rings
    and blotches that daytime flats leave (OST, PN ARO 121: a ring of 6 sky
    sigma removed) as well as moon and light-pollution gradients.
    ``polynomial``: a 2-D polynomial; ``degree="auto"`` chooses among
    degree 0 ... :data:`MAX_AUTO_DEGREE`. Stiffer: smooth gradients only.
    ``background2d``: photutils ``Background2D`` with ``box`` (default an
    eighth of the shorter side); follows smaller structures, but extended
    objects partly end up in the model (dark halos).

    Stars and objects are masked (:func:`source_mask`, extended objects with
    their halos). Without a given ``mask`` a first, stiff fit (polynomial up
    to degree 2, detections at the border that cover more than 1 % of the
    frame taken for sky) flattens the image, the mask is found again on it
    (now with everything that stands out, also at the border) and the
    chosen model fitted: a strong gradient is not taken for an object, and
    an object at the border is not taken for sky. ``background2d`` uses
    itself for the first fit and keeps the border rule.

    Faint emission beyond the mask cannot be told from a gradient: a nebula
    or galaxy whose wings fill much of the field loses part of them (as with
    any automatic background extraction).

    Returns the corrected image and the subtracted model (minus its median);
    :func:`fit_gradient` returns the model with the chosen degree /
    smoothing and the number of sky tiles.
    """
    fit = fit_gradient(data, method=method, degree=degree, smoothing=smoothing, tiles=tiles,
                       box=box, mask=mask)
    values = np.asarray(data, dtype=np.float32)
    if fit.model is None:
        return values, np.zeros_like(values)
    return values - fit.model, fit.model


__all__ = ["GRADIENT_METHODS", "MAX_AUTO_DEGREE", "RBF_SMOOTHINGS", "GradientFit",
           "cosmetic_correction", "fit_gradient", "neutralize_background", "remove_gradient",
           "sky_level", "source_mask"]
