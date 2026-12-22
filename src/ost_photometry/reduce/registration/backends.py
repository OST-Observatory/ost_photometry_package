"""Alignment backends: one contract for every ``shift_method``.

Every backend puts a frame on the **pixel grid of the reference frame**
(same shape and origin); pixels the frame does not cover are NaN and
masked. The common driver (:func:`align_frame`, used by
:func:`~ost_photometry.reduce.registration.align.align_image_main`) writes
the frames, their header keywords and one transformation YAML per frame,
so a backend only implements

* :meth:`AlignmentBackend.prepare`: group step before the frames are
  applied (translation shifts of all frames and their outlier check, plate
  solutions); returns the transformations found so far and the frames to
  skip,
* :meth:`AlignmentBackend.apply`: one frame onto the reference grid, with
  its :class:`FrameTransform`. Raises :class:`AlignmentFailed` for a frame
  that cannot be aligned (skipped, the run continues).

Backends are plain picklable objects: the frames are applied in worker
processes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.io import fits
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.wcs import WCS
from scipy.ndimage import shift as shift_scipy

from ... import terminal_output
from ...core.alignment_header import set_alignment_matrix, shift_alignment_matrix
from ...core.pixel_masks import (
    fill_masked_pixels,
    resample_mask,
    resample_uncertainty,
    warn_if_mask_too_large,
)
from ...fits_headers import wcs_without_observation_time
from ..storage import cast_like, file_float_dtype
from .accounting import ApplyResult, apply_ok, apply_skipped

#: Header keyword with the backend that aligned a frame.
ALIGN_METHOD_KEYWORD = "ALIGNMTH"


class AlignmentFailed(Exception):
    """A frame cannot be aligned: it is skipped and the run continues."""


@dataclass
class FrameTransform:
    """Mapping of one frame onto the reference grid.

    ``matrix`` maps pixels ``(x, y, 1)`` of the unaligned frame (0-based, x
    along NAXIS1; a pier flip, ``flip``, is part of it) to reference pixels;
    for ``wcs`` an affine fit of the WCS mapping, ``None`` for optical flow.
    It goes into the header of the aligned frame
    (:mod:`ost_photometry.core.alignment_header`) so analyze can recover
    the sensor position. ``dx`` / ``dy`` are the translation in reference
    pixels.
    """

    source: str
    method: str
    dx: float = math.nan
    dy: float = math.nan
    matrix: list[list[float]] | None = None
    flip: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_yaml_dict(self, reference: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "method": self.method,
            "source": Path(self.source).name,
            "reference": Path(reference).name,
            "dx_pix": float(self.dx),
            "dy_pix": float(self.dy),
            "matrix": None if self.matrix is None else [[float(v) for v in row] for row in self.matrix],
            "flip": bool(self.flip),
        }
        out.update(self.extra)
        return out


def translation_matrix(dx: float, dy: float) -> list[list[float]]:
    return [[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]]


def reference_grid(reference_path: str | Path) -> tuple[tuple[int, int], WCS | None]:
    """Shape and celestial WCS of the reference frame (header only)."""
    header = fits.getheader(reference_path)
    shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
    wcs = None
    try:
        candidate = WCS(header)
        if candidate.has_celestial:
            #   without the reference's DATE-OBS / MJD-OBS: this WCS goes onto
            #   every aligned frame and would overwrite their times
            wcs = wcs_without_observation_time(candidate.celestial)
    except Exception:  # noqa: BLE001 - a broken WCS header only loses the WCS
        wcs = None
    return shape, wcs


def _embed(values: np.ndarray, shape: tuple[int, int], fill) -> np.ndarray:
    """``values`` at the origin of an array of ``shape`` (cut or padded)."""
    out = np.full(shape, fill, dtype=np.result_type(values, type(fill)))
    ny, nx = min(shape[0], values.shape[0]), min(shape[1], values.shape[1])
    out[:ny, :nx] = values[:ny, :nx]
    return out


def _place_integer(values: np.ndarray, dy: int, dx: int, shape: tuple[int, int], fill) -> np.ndarray:
    """``values`` moved by whole pixels onto an array of ``shape``."""
    out = np.full(shape, fill, dtype=np.result_type(values, type(fill)))
    src_y0, dst_y0 = max(0, -dy), max(0, dy)
    src_x0, dst_x0 = max(0, -dx), max(0, dx)
    ny = min(values.shape[0] - src_y0, shape[0] - dst_y0)
    nx = min(values.shape[1] - src_x0, shape[1] - dst_x0)
    if ny > 0 and nx > 0:
        out[dst_y0 : dst_y0 + ny, dst_x0 : dst_x0 + nx] = values[src_y0 : src_y0 + ny, src_x0 : src_x0 + nx]
    return out


def translate_onto_grid(
    ccd: CCDData,
    dy: float,
    dx: float,
    shape: tuple[int, int],
    *,
    integer: bool,
) -> CCDData:
    """Move ``ccd`` by ``(dy, dx)`` onto a grid of ``shape``.

    ``integer``: whole-pixel move (rounded), no resampling, so the noise of
    every pixel is kept. Otherwise bilinear sub-pixel shift: masked defects
    are filled first so they do not smear, the variance is resampled, the
    mask moves nearest-neighbour; output pixels with any uncovered
    contribution are NaN and masked.
    """
    data = np.asarray(ccd.data, dtype=float)
    mask = None if ccd.mask is None else np.asarray(ccd.mask, dtype=bool)
    sigma = None if ccd.uncertainty is None else np.asarray(ccd.uncertainty.array, dtype=float)

    if integer:
        iy, ix = int(round(dy)), int(round(dx))
        out_data = _place_integer(data, iy, ix, shape, np.nan)
        covered = _place_integer(np.ones(data.shape, dtype=bool), iy, ix, shape, False)
        out_mask = _place_integer(
            np.zeros(data.shape, dtype=bool) if mask is None else mask, iy, ix, shape, True
        )
        out_sigma = None if sigma is None else _place_integer(sigma, iy, ix, shape, np.nan)
    else:
        filled = fill_masked_pixels(data, mask) if mask is not None and mask.any() else data
        canvas = _embed(filled, shape, np.nan)
        inside = np.isfinite(canvas)
        moved = shift_scipy(np.where(inside, canvas, 0.0), shift=(dy, dx), order=1, cval=0.0)
        weight = shift_scipy(inside.astype(float), shift=(dy, dx), order=1, cval=0.0)
        covered = weight > 1.0 - 1e-6
        out_data = np.where(covered, moved, np.nan)
        source_mask = None if mask is None else _embed(mask, shape, True)
        out_mask = resample_mask(
            source_mask,
            lambda values: shift_scipy(values, shift=(dy, dx), order=0, cval=1.0),
        )
        out_mask = ~covered if out_mask is None else (out_mask | ~covered)
        out_sigma = None
        if sigma is not None:
            out_sigma = resample_uncertainty(
                _embed(sigma, shape, np.nan),
                source_mask,
                lambda values: shift_scipy(values, shift=(dy, dx), order=1, cval=np.nan),
            )
            out_sigma = np.where(covered, out_sigma, np.nan)

    out_mask = np.asarray(out_mask, dtype=bool) | ~covered
    return CCDData(
        out_data,
        mask=out_mask,
        uncertainty=None if out_sigma is None else StdDevUncertainty(out_sigma),
        meta=ccd.meta.copy(),
        unit=ccd.unit,
    )


class AlignmentBackend:
    """Base class; see the module docstring for the contract."""

    name = ""

    def prepare(
        self,
        files: list[str],
        reference_index: int,
        *,
        n_cores_multiprocessing: int | None = None,
        comment: str = "",
        **options: Any,
    ) -> tuple[dict[str, FrameTransform], list[tuple[str, str]]]:
        """Group step before :meth:`apply`: ``({basename: transform},
        [(path, note) of frames to skip])``."""
        return {}, []

    def apply(
        self,
        path: str,
        reference_path: str,
        transform: FrameTransform | None,
    ) -> tuple[CCDData, FrameTransform]:
        raise NotImplementedError


class TranslationBackend(AlignmentBackend):
    """``own`` / ``skimage`` (whole pixels) and ``aa`` (sub-pixel): one
    shift per frame, found for the whole group first so that shift outliers
    can be dropped."""

    def __init__(self, method: str):
        if method not in ("own", "skimage", "aa"):
            raise ValueError(f"Not a translation method: {method!r}")
        self.name = method

    def prepare(self, files, reference_index, *, n_cores_multiprocessing=None, comment="",
                rm_outliers=True, filter_window=25, threshold=10.0, **options):
        from .. import utilities
        from .shifts import calculate_xy_image_shifts

        shifts, flips = calculate_xy_image_shifts(
            files,
            reference_index,
            comment,
            correlation_method=self.name,
            n_cores_multiprocessing=n_cores_multiprocessing,
        )
        if rm_outliers:
            outlier_ids = utilities.detect_outlier(shifts, filter_window=filter_window, threshold=threshold)
            if outlier_ids.size:
                terminal_output.print_to_terminal(
                    "The images with the following IDs will be removed "
                    f"because of not reliable shifts:\n {outlier_ids.ravel()}.",
                    indent=2,
                    style_name="WARNING",
                )
                shifts[:, outlier_ids.ravel()] = np.nan
        transforms: dict[str, FrameTransform] = {}
        skipped: list[tuple[str, str]] = []
        for i, path in enumerate(files):
            dy, dx = float(shifts[0, i]), float(shifts[1, i])
            if not (np.isfinite(dy) and np.isfinite(dx)):
                skipped.append((path, "shift outlier or shift determination failed"))
                continue
            transforms[Path(path).name] = FrameTransform(
                source=Path(path).name, method=self.name, dx=dx, dy=dy, flip=bool(flips[i]),
            )
        return transforms, skipped

    def apply(self, path, reference_path, transform):
        import ccdproc as ccdp

        if transform is None:
            raise AlignmentFailed("no shift determined")
        ccd = CCDData.read(path)
        if transform.flip:
            ccd = ccdp.transform_image(ccd, np.flip, axis=(0, 1))
        shape, ref_wcs = reference_grid(reference_path)
        integer = self.name != "aa"
        out = translate_onto_grid(ccd, transform.dy, transform.dx, shape, integer=integer)
        out.wcs = ref_wcs
        dx = round(transform.dx) if integer else transform.dx
        dy = round(transform.dy) if integer else transform.dy
        matrix = translation_matrix(dx, dy)
        if transform.flip:
            ny, nx = ccd.shape
            matrix = [[-1.0, 0.0, nx - 1 + dx], [0.0, -1.0, ny - 1 + dy], [0.0, 0.0, 1.0]]
        warn_if_mask_too_large(out.mask, label=f"{self.name} shift {Path(path).name}",
                               footprint=~np.isfinite(np.asarray(out.data)))
        return out, FrameTransform(source=Path(path).name, method=self.name, dx=float(dx),
                                   dy=float(dy), matrix=matrix, flip=transform.flip)


class AstroAlignBackend(AlignmentBackend):
    """``aa_true``: astroalign similarity transform per frame."""

    name = "aa_true"

    def apply(self, path, reference_path, transform):
        import astroalign as aa

        from .shifts import astro_align

        current = CCDData.read(path)
        reference = CCDData.read(reference_path)
        try:
            out, similarity = astro_align(reference, current)
        except (aa.MaxIterError, TypeError, ValueError) as exc:
            raise AlignmentFailed(f"{type(exc).__name__}: {exc}") from exc
        tx, ty = (float(v) for v in similarity.translation)
        return out, FrameTransform(
            source=Path(path).name, method=self.name, dx=tx, dy=ty,
            matrix=np.asarray(similarity.params, dtype=float).tolist(),
            extra={"scale": float(similarity.scale), "rotation_rad": float(similarity.rotation)},
        )


class WcsBackend(AlignmentBackend):
    """``wcs``: reproject onto the celestial WCS of the reference (plate
    solutions first; frames ASTAP cannot solve get the WCS of a solved frame
    of the same camera via the star pattern, else they are skipped)."""

    name = "wcs"

    def __init__(self, wcs_method: str = "astap", force_wcs_determination: bool = False):
        self.wcs_method = wcs_method
        self.force_wcs_determination = bool(force_wcs_determination)
        #: working directory of the plate solver
        self.solve_dir: Path | None = None

    def prepare(self, files, reference_index, *, n_cores_multiprocessing=None, comment="",
                output_path=None, **options):
        from ... import style
        from .wcs_align import ensure_celestial_wcs_on_fits, transfer_wcs_from_solved_frames

        reference = files[reference_index]
        self.solve_dir = None if output_path is None else Path(output_path)
        terminal_output.print_to_terminal(f"{comment} WCS reproject (solver={self.wcs_method})", indent=2)
        if not ensure_celestial_wcs_on_fits(reference, output_path, wcs_method=self.wcs_method,
                                            force=self.force_wcs_determination):
            raise RuntimeError(
                f"{style.Bcolors.FAIL}Reference image has no celestial WCS "
                f"({reference}); cannot use shift_method='wcs'. "
                f"Check ASTAP / wcs_method.{style.Bcolors.ENDC}"
            )
        unsolved = [
            path for path in files
            if path != reference and not ensure_celestial_wcs_on_fits(
                path, output_path, wcs_method=self.wcs_method, force=self.force_wcs_determination)
        ]
        _rescued, failed = transfer_wcs_from_solved_frames(
            unsolved, [f for f in files if f not in set(unsolved)]
        )
        #   solved now: the workers must not solve again
        self.force_wcs_determination = False
        return {}, [(path, "no plate solution (ASTAP, star pattern)") for path in failed]

    def apply(self, path, reference_path, transform):
        from .wcs_align import reproject_onto_reference

        out, dx, dy, matrix = reproject_onto_reference(
            path, reference_path, wcs_method=self.wcs_method,
            force_wcs_determination=self.force_wcs_determination, solve_dir=self.solve_dir,
        )
        return out, FrameTransform(source=Path(path).name, method=self.name, dx=dx, dy=dy,
                                   matrix=matrix, extra={"matrix_kind": "affine fit of the WCS mapping"})


class OpticalFlowBackend(AlignmentBackend):
    """``flow``: dense TV-L1 optical flow (not recommended for stacking)."""

    name = "flow"

    def apply(self, path, reference_path, transform):
        from .shifts import optical_flow_align

        try:
            out = optical_flow_align(CCDData.read(reference_path), CCDData.read(path))
        except ValueError as exc:
            raise AlignmentFailed(f"{type(exc).__name__}: {exc}") from exc
        _shape, out.wcs = reference_grid(reference_path)
        return out, FrameTransform(source=Path(path).name, method=self.name)


def make_backend(
    shift_method: str,
    *,
    wcs_method: str = "astap",
    force_wcs_determination: bool = False,
) -> AlignmentBackend:
    """Backend of a ``shift_method`` (see
    :data:`~ost_photometry.reduce.registration.SHIFT_METHODS`)."""
    from ... import style

    if shift_method in ("own", "skimage", "aa"):
        return TranslationBackend(shift_method)
    if shift_method == "aa_true":
        return AstroAlignBackend()
    if shift_method == "wcs":
        return WcsBackend(wcs_method, force_wcs_determination)
    if shift_method == "flow":
        return OpticalFlowBackend()
    raise ValueError(
        f"{style.Bcolors.FAIL}Method {shift_method} not known -> EXIT {style.Bcolors.ENDC}"
    )


def output_file_name(path: str | Path, ccd: CCDData, modify_file_name: bool) -> str:
    if not modify_file_name:
        return Path(path).name
    filter_ = str(ccd.meta["filter"])
    return "combined_trimmed_filter_{}.fit".format(filter_.replace("''", "p"))


def align_frame(
    backend: AlignmentBackend,
    path: str,
    reference_path: str,
    transform: FrameTransform | None,
    output_path: Path,
    output_path_transformation: Path,
    *,
    modify_file_name: bool = False,
    rm_enlarged_keyword: bool = False,
    instrument: str | None = None,
    save_only_transformation: bool = False,
) -> tuple[ApplyResult, str | None]:
    """Align one frame with ``backend``, write it and its YAML.

    Returns the accounting entry and the written file name (``None`` when
    skipped or only the transformation was saved).
    """
    try:
        out, transform = backend.apply(path, reference_path, transform)
    except AlignmentFailed as exc:
        terminal_output.print_to_terminal(
            f"WARNING: Failed to align {Path(path).name}: {exc}. Skip file.",
            style_name="WARNING",
            indent=2,
        )
        return apply_skipped(path, str(exc)), None

    file_name = output_file_name(path, out, modify_file_name)
    written = None
    if not save_only_transformation:
        if instrument is not None and instrument != "":
            out.meta["INSTRUME"] = instrument
        out.meta["trimmed"] = True
        out.meta[ALIGN_METHOD_KEYWORD] = (backend.name, "Alignment backend (shift_method)")
        set_alignment_matrix(out.meta, transform.matrix)
        if rm_enlarged_keyword and "enlarged" in out.meta:
            out.meta.remove("enlarged")
        cast_like(out, file_float_dtype(path))
        out.write(Path(output_path) / file_name, overwrite=True)
        written = file_name

    base_name = Path(file_name).stem
    with open(Path(output_path_transformation) / f"{base_name}.yaml", "w") as handle:
        yaml.safe_dump(transform.to_yaml_dict(reference_path), handle, sort_keys=False)
    return apply_ok(path), written


def common_coverage_box(coverages: list[np.ndarray]) -> tuple[slice, slice] | None:
    """Largest-effort axis-aligned box covered by every frame.

    Starts from the bounding box of the pixels all frames cover and drops
    the edge row or column with the largest uncovered fraction until the box
    is fully covered (exact for pure translations). ``None`` when no pixel
    is covered by all frames.
    """
    common = np.logical_and.reduce([np.asarray(c, dtype=bool) for c in coverages])
    if not common.any():
        return None
    rows = np.flatnonzero(common.any(axis=1))
    cols = np.flatnonzero(common.any(axis=0))
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    while y1 > y0 and x1 > x0:
        box = common[y0:y1, x0:x1]
        if box.all():
            return slice(y0, y1), slice(x0, x1)
        gaps = {
            "top": 1.0 - box[0, :].mean(),
            "bottom": 1.0 - box[-1, :].mean(),
            "left": 1.0 - box[:, 0].mean(),
            "right": 1.0 - box[:, -1].mean(),
        }
        edge = max(gaps, key=gaps.get)
        if edge == "top":
            y0 += 1
        elif edge == "bottom":
            y1 -= 1
        elif edge == "left":
            x0 += 1
        else:
            x1 -= 1
    return None


def crop_to_common_coverage(paths: list[str | Path], *, label: str = "") -> tuple[slice, slice] | None:
    """Crop aligned frames (same grid) to the box all of them cover.

    Coverage is where the data are finite (uncovered pixels are NaN on the
    reference grid; masked defects are filled, not NaN). Files are rewritten
    in place with their WCS shifted by the crop; header ``CROPCOV`` holds
    the box on the reference grid. Returns the box, ``None`` when nothing
    was cropped.
    """
    import ccdproc as ccdp

    paths = [Path(p) for p in paths]
    if not paths:
        return None
    coverages = []
    shapes = set()
    for path in paths:
        data = fits.getdata(path)
        shapes.add(data.shape)
        coverages.append(np.isfinite(data))
    if len(shapes) != 1:
        terminal_output.print_to_terminal(
            f"Common coverage ({label}): frames are not on one grid {sorted(shapes)}; not cropped.",
            indent=2, style_name="WARNING",
        )
        return None
    box = common_coverage_box(coverages)
    if box is None:
        terminal_output.print_to_terminal(
            f"Common coverage ({label}): no pixel is covered by every frame; not cropped.",
            indent=2, style_name="WARNING",
        )
        return None
    ys, xs = box
    shape = next(iter(shapes))
    if (ys.start, ys.stop, xs.start, xs.stop) == (0, shape[0], 0, shape[1]):
        return box
    for path in paths:
        ccd = CCDData.read(path)
        dtype = file_float_dtype(path)
        cropped = ccdp.trim_image(ccd[ys, xs])
        shift_alignment_matrix(cropped.meta, xs.start, ys.start)
        cropped.meta["CROPCOV"] = (
            f"{ys.start}:{ys.stop},{xs.start}:{xs.stop}",
            "Common-coverage crop (y, x)",
        )
        cast_like(cropped, dtype)
        cropped.write(path, overwrite=True)
    terminal_output.print_to_terminal(
        f"Common coverage ({label}): cropped {len(paths)} frame(s) from {shape[1]}x{shape[0]} "
        f"to {xs.stop - xs.start}x{ys.stop - ys.start} px",
        indent=2,
    )
    return box


__all__ = [
    "ALIGN_METHOD_KEYWORD",
    "AlignmentBackend",
    "AlignmentFailed",
    "AstroAlignBackend",
    "FrameTransform",
    "OpticalFlowBackend",
    "TranslationBackend",
    "WcsBackend",
    "align_frame",
    "common_coverage_box",
    "crop_to_common_coverage",
    "make_backend",
    "reference_grid",
    "translate_onto_grid",
]
