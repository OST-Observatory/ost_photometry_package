"""Alignment mapping in the FITS header of aligned frames.

reduce writes the affine mapping of the reduced (unaligned) frame onto the
grid of the aligned frame; analyze inverts it to get the position of a
source on the sensor (drift, flat-field errors), not on the common grid.

Keywords ``ALGNM11 ALGNM12 ALGNM13 / ALGNM21 ALGNM22 ALGNM23`` are the top
two rows of the 3x3 matrix ``M`` with ``(x_aligned, y_aligned, 1) = M @ (x,
y, 1)``; 0-based pixel indices, x along NAXIS1. A pier flip is part of
``M``. Frames without these keywords (older runs, optical flow) have no
sensor position.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import numpy as np

ALIGN_MATRIX_KEYWORDS: tuple[str, ...] = (
    "ALGNM11", "ALGNM12", "ALGNM13", "ALGNM21", "ALGNM22", "ALGNM23",
)

_COMMENTS = {
    "ALGNM11": "Frame->aligned grid: x' = M11 x + M12 y + M13",
    "ALGNM21": "Frame->aligned grid: y' = M21 x + M22 y + M23",
}


def set_alignment_matrix(meta: MutableMapping[str, Any], matrix) -> None:
    """Write ``matrix`` (3x3 or 2x3) to ``meta``; ``None`` removes the keys."""
    clear_alignment_matrix(meta)
    if matrix is None:
        return
    m = np.asarray(matrix, dtype=float)[:2, :3]
    if m.shape != (2, 3) or not np.all(np.isfinite(m)):
        return
    for key, value in zip(ALIGN_MATRIX_KEYWORDS, m.ravel(), strict=True):
        comment = _COMMENTS.get(key)
        meta[key] = (round(float(value), 9), comment) if comment else round(float(value), 9)


def clear_alignment_matrix(meta: MutableMapping[str, Any]) -> None:
    """Remove the mapping (stacks: a mix of frames has no sensor position)."""
    for key in ALIGN_MATRIX_KEYWORDS:
        if key in meta:
            del meta[key]


def alignment_matrix(header: Mapping[str, Any] | None) -> np.ndarray | None:
    """3x3 mapping frame -> aligned grid from ``header``, ``None`` if absent."""
    if header is None:
        return None
    def number(value):
        #   plain dict meta holds (value, comment) until written
        return float(value[0] if isinstance(value, tuple) else value)

    try:
        values = [number(header[key]) for key in ALIGN_MATRIX_KEYWORDS]
    except (KeyError, TypeError, ValueError):
        return None
    matrix = np.array([values[:3], values[3:], [0.0, 0.0, 1.0]])
    if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix[:2, :2])) < 1e-9:
        return None
    return matrix


def shift_alignment_matrix(meta: MutableMapping[str, Any], x0: float, y0: float) -> None:
    """The aligned grid starts at ``(x0, y0)`` of the old one (crop)."""
    matrix = alignment_matrix(meta)
    if matrix is None:
        return
    matrix[0, 2] -= x0
    matrix[1, 2] -= y0
    set_alignment_matrix(meta, matrix)


def sensor_positions(
    header: Mapping[str, Any] | None, x, y,
) -> tuple[np.ndarray, np.ndarray]:
    """Positions on the reduced frame (sensor) of aligned-grid ``x``, ``y``.

    NaN when the header has no mapping.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    matrix = alignment_matrix(header)
    if matrix is None:
        return np.full(x.shape, np.nan), np.full(y.shape, np.nan)
    inverse = np.linalg.inv(matrix)
    xs = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
    ys = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
    return xs, ys


def pier_flipped(header: Mapping[str, Any] | None) -> float:
    """1.0 when the frame is rotated by more than 90 deg against the
    aligned grid (the other side of the pier after a meridian flip), 0.0
    when not, NaN without a mapping."""
    matrix = alignment_matrix(header)
    if matrix is None:
        return float("nan")
    return 1.0 if matrix[0, 0] + matrix[1, 1] < 0 else 0.0


__all__ = [
    "ALIGN_MATRIX_KEYWORDS",
    "pier_flipped",
    "alignment_matrix",
    "clear_alignment_matrix",
    "sensor_positions",
    "set_alignment_matrix",
    "shift_alignment_matrix",
]
