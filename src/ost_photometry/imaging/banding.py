"""Removal of banding (stripes along the rows or columns of the detector).

CMOS and some CCD read-outs add an offset per row (or column) that varies
from frame to frame or stays fixed; in a stack it shows as faint
horizontal or vertical stripes once stretched. Siril's "Canon Banding
Reduction" subtracts the median of each row, with an ``amount`` and a
highlight protection ``sigma`` to be tuned by hand. Here only the direction
is given; the rest follows from the image:

1. the sky level of every row (``horizontal``) or column (``vertical``):
   median of its sky pixels, stars and objects masked
   (:func:`.background.source_mask`) and outliers clipped at 3 sigma; lines
   (almost) covered by an object get the level of their neighbours,
2. the large-scale part of this profile (running median over ``scale``
   lines: gradients, the halos of large objects) stays, only the
   line-to-line deviations from it are the banding model,
3. the model is subtracted from every pixel of the line.

The source mask is found on the image corrected by a first, unmasked
estimate of the banding, so that strong bands are not taken for objects.
"""

from __future__ import annotations

import numpy as np

from .background import _BORDER_SKY_FRACTION, source_mask

#: Values of ``direction`` in :func:`remove_banding`.
BANDING_DIRECTIONS = ("horizontal", "vertical", "both")

#: Lines per block in the median computation (limits the memory).
_CHUNK = 256

#: A line needs this fraction of sky pixels (at least 20) for its own level.
_MIN_SKY_FRACTION = 0.05

#: Pixels per line used for the first (unmasked) estimate and for
#: :func:`banding_strength` (every n-th pixel of longer lines).
_ROUGH_PIXELS = 2000

#: Robust line-to-line scatter of the sky (in units of the pixel noise) above
#: which :func:`banding_strength` reports visible banding.
BANDING_HINT_LEVEL = 0.05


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


def _line_levels(values: np.ndarray, mask: np.ndarray | None, step: int = 1) -> np.ndarray:
    """Sigma-clipped median of the unmasked pixels of every row (NaN: too
    few sky pixels); ``step`` > 1 uses every ``step``-th pixel only."""
    n_lines, n_pixels = values.shape
    need = max(20, int(_MIN_SKY_FRACTION * n_pixels / step))
    levels = np.full(n_lines, np.nan)
    for start in range(0, n_lines, _CHUNK):
        block = np.array(values[start:start + _CHUNK, ::step], dtype=np.float32)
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


def _running_median(values: np.ndarray, window: int) -> np.ndarray:
    """Running median, the window truncated at the ends (padding with the
    end value would make the trend there follow that single, banded line)."""
    half = window // 2
    padded = np.pad(np.asarray(values, dtype=np.float32), half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    out = np.empty(values.size, dtype=np.float32)
    for start in range(0, values.size, _CHUNK):
        out[start:start + _CHUNK] = _row_medians(windows[start:start + _CHUNK])[0]
    return out


def _rough_step(values: np.ndarray) -> int:
    return max(1, values.shape[1] // _ROUGH_PIXELS)


def _line_model(values: np.ndarray, mask: np.ndarray | None, scale: int | None,
                step: int = 1) -> np.ndarray:
    """Banding model per row: line levels minus their running median."""
    levels = _line_levels(values, mask, step)
    good = np.isfinite(levels)
    if good.sum() < 10:
        return np.zeros(levels.size, dtype=np.float32)
    lines = np.arange(levels.size)
    levels = np.interp(lines, lines[good], levels[good])
    window = int(scale) if scale else max(31, levels.size // 8)
    window = min(window, levels.size) | 1
    trend = _running_median(levels, window)
    return (levels - trend).astype(np.float32)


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


def remove_banding(
    data: np.ndarray,
    *,
    direction: str = "horizontal",
    scale: int | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract horizontal and / or vertical stripes, keeping the mean level.

    ``direction``: ``"horizontal"`` (stripes along the rows, as displayed),
    ``"vertical"`` (along the columns) or ``"both"``. ``scale`` (lines,
    default an eighth of the image height / width, at least 31): profile
    structure wider than about half of it is kept as gradient, narrower
    bands are removed. ``mask``: pixels kept out of the sky levels (default:
    stars and objects, :func:`.background.source_mask`). Returns the
    corrected image and the subtracted model (median about zero).
    """
    lines = _directions(direction)
    values = np.array(data, dtype=np.float32)
    total = np.zeros_like(values)
    own_mask = mask is None
    if own_mask:
        # a first, unmasked pass (stars are clipped) so that strong bands
        # are not detected as objects and masked away
        rough = values.copy()
        for line in lines:
            view = _oriented(rough, line)
            view -= _line_model(view, None, scale, _rough_step(view))[:, None]
        mask = source_mask(rough, border_background_fraction=_BORDER_SKY_FRACTION)
        del rough
    mask = np.asarray(mask, dtype=bool)
    for line in lines:
        model = _line_model(_oriented(values, line), _oriented(mask, line), scale)
        _oriented(values, line)[...] -= model[:, None]
        _oriented(total, line)[...] += model[:, None]
    return values, total


def banding_strength(data: np.ndarray, direction: str = "horizontal",
                     scale: int | None = None) -> float:
    """Line-to-line scatter of the sky in units of the pixel noise.

    Robust standard deviation of the banding profile (unmasked, stars
    clipped) relative to :func:`line_noise`, minus, in quadrature, what the
    noise of the line medians alone gives. Above :data:`BANDING_HINT_LEVEL`
    the stripes are visible in a stretched image.
    """
    (line,) = _directions(direction)
    values = _oriented(np.asarray(data, dtype=np.float32), line)
    noise = line_noise(values)
    step = _rough_step(values)
    profile = _line_model(values, None, scale, step)
    scatter = 1.4826 * float(np.median(np.abs(profile - np.median(profile))))
    # noise of a median of the line's pixels
    expected = 1.2533 * noise / np.sqrt(len(range(0, values.shape[1], step)))
    return float(np.sqrt(max(scatter**2 - expected**2, 0.0)) / noise)


__all__ = ["BANDING_DIRECTIONS", "BANDING_HINT_LEVEL", "banding_strength", "line_noise",
           "remove_banding"]
