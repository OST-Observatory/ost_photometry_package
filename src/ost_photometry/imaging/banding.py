"""Removal of banding (stripes along the rows or columns of the detector).

CMOS and some CCD read-outs add an offset per row (or column) that varies
from frame to frame or stays fixed; in a stack it shows as faint
horizontal or vertical stripes once stretched. Siril's "Canon Banding
Reduction" subtracts the median of each row, with an ``amount`` and a
highlight protection ``sigma`` to be tuned by hand. Here only the direction
is given; the rest follows from the image:

1. the sky level of every row (``horizontal``) or column (``vertical``):
   median of its sky pixels, stars and objects masked (:func:`object_mask`)
   and outliers clipped at 3 sigma, after the sky profile of the other
   direction is subtracted (median polish: the mask takes different pixels
   from every line, which would turn a gradient along the lines into false
   stripes); lines (almost) covered by an object get the level of their
   neighbours,
2. a smooth polynomial of ``degree`` (robust fit) through this profile
   stays (the sky gradient, removed in 2-D by ``remove_gradient``); all
   deviations from it, narrow stripes as well as bands hundreds of lines
   wide (flat residuals along the columns), are the banding model,
3. the model is subtracted from every pixel of the line.

:func:`banding_strength` measures how strong and how uniform along the
lines the stripes are; :func:`visible_banding` decides whether a correction
is worth suggesting.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from .background import _BORDER_SKY_FRACTION, sky_level, source_mask

#: Values of ``direction`` in :func:`remove_banding`.
BANDING_DIRECTIONS = ("horizontal", "vertical", "both")

#: Lines per block in the median computation (limits the memory).
_CHUNK = 256

#: A line needs this fraction of sky pixels (at least 20) for its own level.
_MIN_SKY_FRACTION = 0.05

#: Pixels per line used for the first (unmasked) estimate and for
#: :func:`banding_strength` (every n-th pixel of longer lines).
_ROUGH_PIXELS = 2000

#: Lines: stripes narrower than about half of it are "fine", the rest of the
#: banding profile "broad" (:func:`banding_strength`).
_FINE_WIDTH = 25

#: Amplitudes (units of the pixel noise) of fine / broad banding through the
#: whole lines above which it is visible in a stretched image (broad bands
#: of different filters show as colour bands).
BANDING_HINT_LEVEL = {"fine": 0.04, "broad": 0.06}

#: Broad bands count only with at least this correlation between the parts
#: of the lines: the projection of 2-D structure (rings and blotches of
#: flats) onto the lines is as large but changes along them, and a 1-D
#: correction of it leaves stripes where the structure is not.
BROAD_BANDING_COHERENCE = 0.5


def _directions(direction: str) -> tuple[str, ...]:
    if direction not in BANDING_DIRECTIONS:
        raise ValueError(f"direction must be one of {BANDING_DIRECTIONS}, got {direction!r}")
    return ("horizontal", "vertical") if direction == "both" else (direction,)


def _row_medians(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median of the finite values of every row and their number.

    Vectorised (sorting puts NaN last); ``np.nanmedian`` loops over the rows
    in Python and is several times slower on images.
    """
    count = np.count_nonzero(np.isfinite(block), axis=1)
    ordered = np.sort(block, axis=1)
    lower = np.take_along_axis(ordered, np.maximum(count - 1, 0)[:, None] // 2, axis=1)[:, 0]
    upper = np.take_along_axis(ordered, (count // 2)[:, None], axis=1)[:, 0]
    return np.where(count > 0, 0.5 * (lower + upper), np.nan), count


def _line_levels(values: np.ndarray, mask: np.ndarray | None, step: int = 1,
                 across: np.ndarray | None = None) -> np.ndarray:
    """Sigma-clipped median of the unmasked pixels of every row (NaN: too
    few sky pixels); ``step`` > 1 uses every ``step``-th pixel only.
    ``across``: profile along the rows (one value per column) subtracted
    first."""
    n_lines, n_pixels = values.shape
    need = max(20, int(_MIN_SKY_FRACTION * n_pixels / step))
    levels = np.full(n_lines, np.nan)
    for start in range(0, n_lines, _CHUNK):
        block = np.array(values[start:start + _CHUNK, ::step], dtype=np.float32)
        if across is not None:
            block -= across[None, ::step]
        block[~np.isfinite(block)] = np.nan
        if mask is not None:
            block[mask[start:start + _CHUNK, ::step]] = np.nan
        for _ in range(2):
            median, _count = _row_medians(block)
            deviation = np.abs(block - median[:, None])
            spread, _count = _row_medians(deviation)
            with np.errstate(invalid="ignore"):
                clip = (deviation > 3.0 * 1.4826 * spread[:, None]) & (spread[:, None] > 0)
            if not clip.any():
                break
            block[clip] = np.nan
        median, count = _row_medians(block)
        levels[start:start + _CHUNK] = np.where(count >= need, median, np.nan)
    return levels


#: Sections of the profile for the trend fit.
_TREND_SECTIONS = 32


def _smooth_trend(levels: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial of ``degree`` through the medians of ``_TREND_SECTIONS``
    sections of the profile; sections deviating by more than 3 sigma (the
    sections of wide bands) are left out of the fit iteratively. The
    section medians are far less noisy than single lines, so bands stand out
    against the noise of the fit."""
    x = np.linspace(-1.0, 1.0, levels.size)
    n = min(_TREND_SECTIONS, levels.size)
    edges = np.linspace(0, levels.size, n + 1).astype(int)
    xs = np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:], strict=True)])
    ys = np.array([np.median(levels[a:b]) for a, b in zip(edges[:-1], edges[1:], strict=True)])
    use = np.ones(n, dtype=bool)
    for _ in range(10):
        coeffs = np.polynomial.polynomial.polyfit(xs[use], ys[use], degree)
        residual = ys - np.polynomial.polynomial.polyval(xs, coeffs)
        spread = 1.4826 * np.median(np.abs(residual[use] - np.median(residual[use])))
        new_use = np.abs(residual) <= 3.0 * max(spread, 1e-12)
        if new_use.sum() <= 2 * (degree + 1) or np.array_equal(new_use, use):
            break
        use = new_use
    return np.polynomial.polynomial.polyval(x, coeffs)


def _rough_step(values: np.ndarray) -> int:
    return max(1, values.shape[1] // _ROUGH_PIXELS)


def _filled(levels: np.ndarray) -> np.ndarray | None:
    """Lines without a level of their own get one interpolated from their
    neighbours; ``None`` with fewer than 10 measured lines."""
    good = np.isfinite(levels)
    if good.sum() < 10:
        return None
    lines = np.arange(levels.size)
    return np.interp(lines, lines[good], levels[good])


def _line_model(values: np.ndarray, mask: np.ndarray | None, degree: int,
                step: int = 1) -> np.ndarray:
    """Banding model per row: line levels minus their smooth trend."""
    return _line_model_measured(values, mask, degree, step)[0]


def _line_model_measured(values: np.ndarray, mask: np.ndarray | None, degree: int,
                         step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_line_model` and the lines with a level of their own (the
    others are interpolated from their neighbours).

    The sky profile across the lines (gradient, stripes of the other
    direction) is subtracted first: the mask takes different pixels from
    every line, which would otherwise turn that profile into false stripes.
    """
    # median polish: lines, across (without the lines' profile, which
    # holds the gradient along the lines), lines again (without across)
    nothing = (np.zeros(values.shape[0], dtype=np.float32),
               np.zeros(values.shape[0], dtype=bool))
    raw = _line_levels(values, mask, step)
    levels = _filled(raw)
    if levels is None:
        return nothing
    across = _filled(_line_levels(values.T, None if mask is None else mask.T,
                                  max(1, values.shape[0] // _ROUGH_PIXELS), levels))
    if across is not None:
        raw = _line_levels(values, mask, step, across)
        levels = _filled(raw)
        if levels is None:
            return nothing
    trend = _smooth_trend(levels, int(degree))
    return (levels - trend).astype(np.float32), np.isfinite(raw)


def line_noise(data: np.ndarray, direction: str = "horizontal") -> float:
    """Pixel noise of the sky: median over the lines of the robust scatter
    along each line (stripes and gradients across the lines do not enter)."""
    (line,) = _directions(direction)
    values = _oriented(np.asarray(data), line)
    rows = values[:: max(1, values.shape[0] // 200), :: _rough_step(values)]
    block = np.array(rows, dtype=np.float32)
    block[~np.isfinite(block)] = np.nan
    median, _count = _row_medians(block)
    spread, _count = _row_medians(np.abs(block - median[:, None]))
    noise = 1.4826 * float(np.nanmedian(spread)) if np.isfinite(spread).any() else 0.0
    return noise if noise > 0 else 1.0


def _oriented(values: np.ndarray, direction: str) -> np.ndarray:
    """Rows of the result are the lines of the bands (a view)."""
    return values if direction == "horizontal" else values.T


def object_mask(data: np.ndarray, degree: int = 2) -> np.ndarray:
    """Stars and objects (:func:`.background.source_mask`), found on the
    image after a first, unmasked banding correction in both directions:
    strong bands are detected as objects otherwise, touch the border and
    take the objects they connect with them out of the mask."""
    rough = np.array(data, dtype=np.float32)
    for line in ("horizontal", "vertical"):
        view = _oriented(rough, line)
        view -= _line_model(view, None, degree, _rough_step(view))[:, None]
    return source_mask(rough, border_background_fraction=_BORDER_SKY_FRACTION)


def remove_banding(
    data: np.ndarray,
    *,
    direction: str = "horizontal",
    degree: int = 2,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract horizontal and / or vertical stripes, keeping the mean level.

    ``direction``: ``"horizontal"`` (stripes along the rows, as displayed),
    ``"vertical"`` (along the columns) or ``"both"``. ``degree``: the
    polynomial along the profile that is kept as sky gradient (0: the
    profile's median only, as Siril); bands of any width are removed.
    ``mask``: pixels kept out of the sky levels (default:
    stars and objects, :func:`object_mask`). Returns the
    corrected image and the subtracted model (median about zero).
    """
    lines = _directions(direction)
    values = np.array(data, dtype=np.float32)
    total = np.zeros_like(values)
    mask = object_mask(values, degree) if mask is None else np.asarray(mask, dtype=bool)
    for line in lines:
        model = _line_model(_oriented(values, line), _oriented(mask, line), degree)
        _oriented(values, line)[...] -= model[:, None]
        _oriented(total, line)[...] += model[:, None]
    return values, total


#: Parts of every line compared in :func:`banding_strength`.
_STRENGTH_PARTS = 3


def _short_runs(flags: np.ndarray, shortest: int) -> np.ndarray:
    """``flags`` in runs of fewer than ``shortest`` lines are kept, longer
    runs dropped (``shortest`` = 1: all flags)."""
    if shortest <= 1 or not flags.any():
        return flags
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    out = np.zeros_like(flags)
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start < shortest:
            out[start:stop] = True
    return out


def banding_strength(data: np.ndarray, direction: str = "horizontal",
                     degree: int = 2, mask: np.ndarray | None = None) -> dict[str, float]:
    """Amplitudes of the stripes common to the whole lines, in units of the
    pixel noise (:func:`line_noise`): ``fine`` (narrower than about a dozen
    lines) and ``broad`` (the rest, up to the polynomial of ``degree``),
    and ``coherence``, the smallest correlation of the broad profiles of
    two parts (1: the same band along the whole line).

    The banding profiles of three parts of every line (left / middle /
    right for rows, bottom / middle / top for columns) are compared, per
    scale: the smallest covariance of two of them is the variance of the
    stripes running through the whole line. The noise of the line medians
    and structure in a part of the lines only (gradients, flat blotches,
    objects) do not correlate and drop out. ``mask``: stars and objects
    (default: :func:`object_mask`; an object across the lines would
    otherwise count as a band). Above :data:`BANDING_HINT_LEVEL` the
    stripes are visible in a stretched image.
    """
    from scipy.ndimage import median_filter

    (line,) = _directions(direction)
    if mask is None:
        mask = object_mask(data, degree)
    values = _oriented(np.asarray(data, dtype=np.float32), line)
    lines_mask = _oriented(np.asarray(mask, dtype=bool), line)
    noise = line_noise(values)
    edges = np.linspace(0, values.shape[1], _STRENGTH_PARTS + 1).astype(int)
    fine, broad, keep = [], [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        sub = values[:, a:b]
        profile, measured = _line_model_measured(sub, lines_mask[:, a:b], degree,
                                                 _rough_step(sub))
        size = min(_FINE_WIDTH, profile.size)
        # lines far off their neighbours (stacking edges, star residuals)
        # are bridged before the smoothing, so they stay out of "broad"
        rough = profile - median_filter(profile, size=size, mode="reflect")
        spread = 1.4826 * np.median(np.abs(rough - np.median(rough)))
        single = np.abs(rough - np.median(rough)) > 5.0 * max(spread, 1e-12)
        bridged = profile
        if single.any() and (~single).sum() >= 2:
            lines = np.arange(profile.size)
            bridged = np.interp(lines, lines[~single], profile[~single])
        smooth = median_filter(bridged, size=size, mode="reflect")
        fine.append(profile - smooth)
        broad.append(smooth)
        # lines of this part with a level of their own (not covered by an
        # object), without single deviating lines (residual of a bright
        # star, a stacking edge)
        if measured.sum() >= 10:
            for part, shortest in ((fine[-1], 1), (broad[-1], _FINE_WIDTH)):
                deviation = np.abs(part - np.median(part[measured]))
                spread = 1.4826 * np.median(deviation[measured])
                measured &= ~_short_runs(deviation > 5.0 * max(spread, 1e-12), shortest)
        keep.append(measured)
    out = {}
    for name, profiles in (("fine", fine), ("broad", broad)):
        covariances, correlations = [], []
        for i in range(len(profiles)):
            for j in range(i + 1, len(profiles)):
                use = keep[i] & keep[j]
                if use.sum() < max(10, 0.1 * use.size):
                    continue
                first = profiles[i][use] - profiles[i][use].mean()
                second = profiles[j][use] - profiles[j][use].mean()
                covariances.append(float(np.mean(first * second)))
                scale = float(np.sqrt(np.mean(first**2) * np.mean(second**2)))
                correlations.append(covariances[-1] / scale if scale > 0 else 0.0)
        out[name] = (float(np.sqrt(max(min(covariances), 0.0)) / noise)
                     if covariances else 0.0)
        if name == "broad":
            out["coherence"] = max(min(correlations), 0.0) if correlations else 0.0
    return out


def visible_banding(strength: dict[str, float]) -> list[str]:
    """Scales (``fine``, ``broad``) of a :func:`banding_strength` result
    that are visible and safe to correct."""
    found = []
    if strength["fine"] > BANDING_HINT_LEVEL["fine"]:
        found.append("fine")
    if (strength["broad"] > BANDING_HINT_LEVEL["broad"]
            and strength["coherence"] >= BROAD_BANDING_COHERENCE):
        found.append("broad")
    return found


def banding_strengths(images: Mapping[str, np.ndarray], directions: Iterable[str],
                      degree: int = 2) -> dict[str, dict[str, float]]:
    """:func:`banding_strength` per direction of the image (stack of one
    target, all on one grid) with the most visible banding; one source
    mask from all of them (their sum, each in units of its sky noise)."""
    directions = tuple(directions)
    if not directions or not images:
        return {}
    combined = None
    for values in images.values():
        level, noise = sky_level(values)
        part = (np.asarray(values, dtype=np.float32) - np.float32(level)) / np.float32(noise)
        combined = part if combined is None else combined + part
    mask = object_mask(combined, degree)
    del combined
    out = {}
    for line in directions:
        each = [banding_strength(v, line, degree, mask) for v in images.values()]
        # the filter with the most visible banding, else the strongest
        out[line] = max(each, key=lambda e: (len(visible_banding(e)), e["fine"] + e["broad"]))
    return out


__all__ = ["BANDING_DIRECTIONS", "BANDING_HINT_LEVEL", "BROAD_BANDING_COHERENCE",
           "banding_strength", "banding_strengths", "line_noise", "object_mask",
           "remove_banding", "visible_banding"]
