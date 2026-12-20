"""Reduction workflow: stack module."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import astropy.units as u
import ccdproc as ccdp
import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData
from astropy.table import Table

from ... import checks, style, terminal_output
from ...core.alignment_header import clear_alignment_matrix
from ...core.parallel import Executor
from ...fits_headers import (
    clear_cosmics_identified,
    cosmics_identified,
    frame_weight,
    mark_cosmics_identified,
)
from .. import utilities
from ..detector_noise import (
    READ_NOISE_KEY,
    SATURATION_KEY,
    stack_noise_values,
    write_noise_header,
)
from ..frame_selection import SUPPORTED_STACK_WEIGHTING
from ..storage import cast_like, file_float_dtype
from ..weighted_combine import combine_images

#: Stack header keywords written from ``stack_meta``: key -> (meta field, comment).
STACK_META_KEYWORDS: dict[str, tuple[str, str]] = {
    "WEIGHTNG": ("weighting", "Stack weighting scheme"),
    "NFRAMES0": ("n_frames_total", "Frames of this filter before selection"),
    "NREJECT": ("n_rejected", "Frames rejected by the quality selection"),
    "NALIGNFL": ("n_align_failed", "Frames that could not be aligned"),
    "FWHMMED": ("fwhm_median", "Median FWHM of stacked frames [pixel]"),
    "FWHMMAX": ("fwhm_max", "Max FWHM of stacked frames [pixel]"),
}


def prepare_stack_weights(
    weights: Sequence[float] | np.ndarray | None,
    stacking_method: str,
    n_images: int,
    *,
    label: str = "",
    indent: int = 2,
) -> np.ndarray | None:
    """Validate per-image weights for the stack.

    Weighted averages go through
    :func:`~ost_photometry.reduce.weighted_combine.weighted_average_combine`
    (ccdproc's weighted average mishandles masked pixels), weighted sums
    through :func:`ccdproc.combine`.

    Returns ``None`` when no weighting is needed (``weights`` is ``None``,
    all weights are equal, or the method is ``median``, which ignores
    weights in ccdproc). For ``sum`` the weights are rescaled so that they
    add up to ``n_images`` and the sum keeps its meaning.
    """
    if weights is None:
        return None
    array = np.asarray(weights, dtype=float).ravel()
    if array.shape[0] != n_images:
        raise ValueError(
            f"{len(array)} stack weights for {n_images} images{' (' + label + ')' if label else ''}"
        )
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError("stack weights must be finite and >= 0")
    if array.size == 0 or np.allclose(array, array[0]):
        return None
    if stacking_method == "median":
        terminal_output.print_to_terminal(
            f"Stack weights ignored{' for ' + label if label else ''}: "
            "ccdproc's median combine does not support weights. Use "
            "stack_method='average' for weighted stacking.",
            indent=indent,
            style_name="WARNING",
        )
        return None
    if stacking_method == "sum":
        total = float(array.sum())
        if total <= 0.0:
            return None
        array = array * (n_images / total)
    return array


def _write_stack_meta(
    image: ccdp.CCDData,
    stack_meta: Mapping[str, object] | None,
    weights: np.ndarray | None,
) -> None:
    meta = dict(stack_meta or {})
    if "weighting" not in meta:
        meta["weighting"] = "none" if weights is None else "custom"
    for key, (field, comment) in STACK_META_KEYWORDS.items():
        if field not in meta or meta[field] is None:
            continue
        value = meta[field]
        if isinstance(value, str):
            image.meta[key] = (value, comment)
        elif isinstance(value, bool | np.bool_ | int | np.integer):
            image.meta[key] = (int(value), comment)
        else:
            number = float(value)
            if np.isfinite(number):
                image.meta[key] = (number, comment)
    if weights is not None and hasattr(image.meta, "add_history"):
        image.meta.add_history(
            f"Weighted stack ({meta['weighting']}): weights "
            f"{float(np.min(weights)):.3f}-{float(np.max(weights)):.3f}, n={weights.size}"
        )


def total_exposure_time(files: Sequence[str]) -> float | None:
    """Sum of ``EXPTIME`` over ``files``; ``None`` if any frame lacks it."""
    total = 0.0
    for file_name in files:
        try:
            value = float(fits.getheader(file_name).get("EXPTIME"))
        except (TypeError, ValueError, OSError):
            return None
        if not np.isfinite(value):
            return None
        total += value
    return total


#: From this many frames the sigma clipping of the stack rejects cosmic rays.
MIN_FRAMES_COSMIC_CLIPPING = 3


def _typical_extinction(filter_: str) -> float:
    """Typical extinction (mag/airmass) of ``filter_``; 0.2 if unknown."""
    from ...analyze.extinction import DEFAULT_EXTINCTION

    coefficients = DEFAULT_EXTINCTION.get(filter_.strip())
    return float(coefficients.k_prime) if coefficients is not None else 0.2


def _write_stack_epoch(
    combined_image: CCDData,
    images: Sequence[str],
    weights: np.ndarray | None,
) -> None:
    """Weighted mid-time and effective airmass of the frames in the stack.

    ``MJD_MID`` / ``DATE-MID`` are the weighted mean of the frames' mid
    times (not the first frame plus half the total exposure, which is wrong
    for frames spread over a night). ``AIRMASS`` is the effective airmass of
    the stack's flux, ``X_eff = -2.5/k · log10(Σ w_i 10^(-0.4 k X_i) / Σ w_i)``
    with the filter's typical extinction ``k`` (the stack averages fluxes,
    not magnitudes; the weighted mean airmass is ~``0.46 k Var(X)`` too
    large). It is used for extinction and scintillation of the stack.
    ``JD`` / ``DATE-OBS`` keep the start of the first frame.
    """
    from astropy.time import Time

    headers = [fits.getheader(name) for name in images]
    w = np.ones(len(headers)) if weights is None else np.asarray(weights, dtype=float)
    mids, airmasses = [], []
    for h in headers:
        try:
            start = float(h["JD"]) if "JD" in h else Time(h["DATE-OBS"], format="fits").jd
            mids.append(start + float(h.get("EXPTIME", 0.0)) / 2.0 / 86400.0)
        except (KeyError, TypeError, ValueError):
            mids.append(np.nan)
        try:
            airmasses.append(float(h["AIRMASS"]))
        except (KeyError, TypeError, ValueError):
            airmasses.append(np.nan)
    mids = np.asarray(mids)
    airmasses = np.asarray(airmasses)
    meta = combined_image.meta
    if np.all(np.isfinite(mids)) and w.sum() > 0:
        jd_mid = float(np.sum(w * mids) / np.sum(w))
        meta["MJD_MID"] = (jd_mid - 2400000.5, "Weighted mean mid-time of the frames")
        meta["DATE-MID"] = Time(jd_mid, format="jd").fits
    if np.all(np.isfinite(airmasses)) and w.sum() > 0:
        k = _typical_extinction(str(headers[0].get("FILTER", "")))
        mean_flux = np.sum(w * 10 ** (-0.4 * k * airmasses)) / np.sum(w)
        meta["AIRMASS"] = (
            float(-2.5 / k * np.log10(mean_flux)),
            "Effective airmass of the stacked flux",
        )
        meta["AIRMSEXK"] = (k, "Extinction [mag/airmass] for the effective airmass")
        meta["AIRMSMIN"] = float(np.min(airmasses))
        meta["AIRMSMAX"] = float(np.max(airmasses))
    elif "AIRMASS" in meta:
        del meta["AIRMASS"]


def _write_stack_noise(
    combined_image: CCDData,
    images: Sequence[str],
    weights: np.ndarray | None,
    method: str = "average",
) -> None:
    """``RDNOISE`` / ``SATLEVEL`` of the stack and its cosmic-ray flag.

    The keywords inherited from the first frame are replaced (or removed
    when a frame lacks them); see
    :func:`~ost_photometry.reduce.detector_noise.stack_noise_values`.
    """
    meta = combined_image.meta
    headers = [fits.getheader(name) for name in images]
    rate_images = combined_image.unit == u.electron / u.s
    read_noise, saturation = stack_noise_values(
        headers,
        weights,
        rate_images=rate_images,
        total_exptime=meta.get("EXPTIME"),
        method=method,
    )
    for key in (READ_NOISE_KEY, SATURATION_KEY):
        if key in meta:
            del meta[key]
    write_noise_header(meta, read_noise, saturation)
    flat_states = {str(h.get("FLATCORR", "")).strip().lower() for h in headers}
    if "none" in flat_states:
        meta["FLATCORR"] = ("none" if flat_states == {"none"} else "partial", "Flat-field correction")
    if len(images) >= MIN_FRAMES_COSMIC_CLIPPING:
        mark_cosmics_identified(meta, handling="clipped")
    elif not all(cosmics_identified(h) for h in headers):
        clear_cosmics_identified(meta)


def _has_uncertainty(file_name: str) -> bool:
    with fits.open(file_name) as hdul:
        return "UNCERT" in hdul


def _flux_scales_for_stack(images: Sequence[str], weights, filter_: str):
    """:func:`~ost_photometry.reduce.quality.frame_flux_scales`, or ``None`` for one frame."""
    from ..quality import frame_flux_scales

    if len(images) < 2:
        return None
    scales = frame_flux_scales(list(images), None if weights is None else np.asarray(weights, float))
    if scales.note:
        terminal_output.print_to_terminal(
            f"Filter {filter_}: flux factors of the frames: {scales.note}.",
            indent=2,
            style_name="WARNING",
        )
    return scales


def _write_stack_scales(image: CCDData, scales, clipped_against_sigma: bool) -> None:
    meta = image.meta
    meta["STKCLIP"] = (
        "ccdclip" if clipped_against_sigma and scales is not None else "mad",
        "Stack clipping method",
    )
    if scales is None:
        return
    meta["SNOISE"] = (round(float(scales.snoise), 4), "Clip tolerance, fraction of star peak")
    meta["NSCLSTAR"] = (int(scales.n_stars), "Stars used for the frame flux factors")
    finite = np.isfinite(scales.transmission)
    if np.any(finite):
        meta["TRANSMIN"] = (round(float(np.min(scales.transmission[finite])), 4),
                            "Lowest frame transmission vs reference")
        meta["FLXSCMAX"] = (round(float(np.max(scales.scale)), 4), "Largest frame flux factor")
        meta["FLXSCMIN"] = (round(float(np.min(scales.scale)), 4), "Smallest frame flux factor")
    if hasattr(meta, "add_history"):
        values = ", ".join(f"{v:.3f}" for v in scales.scale[:40])
        meta.add_history(f"Frame flux factors (reference {scales.reference_index}): {values}"
                         + (" ..." if scales.scale.size > 40 else ""))


def stack_filter_images(
    images_to_combine: list[str],
    stacking_method: str,
    dtype: str | np.dtype | None,
    filter_: str,
    out_path: Path,
    new_target_name: str | None,
    weights: Sequence[float] | np.ndarray | None = None,
    stack_meta: Mapping[str, object] | None = None,
    background: str = "gradient",
) -> str:
    """Combine images for one filter and write the stacked file.

    ``weights`` are per-image (1-D, same order as ``images_to_combine``);
    see :func:`prepare_stack_weights`. ``stack_meta`` fields are written as
    header keywords (:data:`STACK_META_KEYWORDS`). ``N-IMAGES`` is the
    number of images actually combined. ``background``: matching of the
    frames' sky before combining, ``"gradient"`` (level and large-scale
    shape), ``"level"`` or ``"none"`` (``match_background`` of
    :func:`~ost_photometry.reduce.weighted_combine.combine_images`).
    """
    out_path = Path(out_path)
    weight_array = prepare_stack_weights(
        weights, stacking_method, len(images_to_combine), label=f"filter {filter_}"
    )
    scales = _flux_scales_for_stack(images_to_combine, weights, filter_)
    with_sigma = all(_has_uncertainty(name) for name in images_to_combine)
    if not with_sigma:
        terminal_output.print_to_terminal(
            f"Filter {filter_}: frames without UNCERT, the stack clips against the "
            "scatter of the frames (MAD) instead of their own errors.",
            indent=2,
            style_name="WARNING",
        )
    #   σ of the stack propagated from the frames' UNCERT (one frame: its σ;
    #   median: the median's larger variance), not their scatter. Frames are
    #   brought to a common flux level first (scale), then to a common sky
    #   and sky gradient (match_background), and clipped against their own σ
    #   plus a tolerance for seeing differences (snoise × local star peak).
    combined_image = combine_images(
        images_to_combine,
        method=stacking_method,
        weights=weight_array,
        scale=scales.scale if scales is not None else None,
        sigma_clip=True,
        sigma_clip_low_thresh=5,
        sigma_clip_high_thresh=5,
        match_background=background,
        clip_snoise=scales.snoise if (scales is not None and with_sigma) else None,
        clip_snoise_radius=int(np.ceil(2.0 * scales.fwhm_max)) if scales is not None else 0,
        dtype=dtype,
    )
    _write_stack_scales(combined_image, scales, with_sigma)
    utilities.update_header_information(
        combined_image,
        len(images_to_combine),
        new_target_name,
        total_exptime=total_exposure_time(images_to_combine),
    )
    _write_stack_meta(combined_image, stack_meta, weight_array)
    #   the stack inherits the first frame's header; a mix of frames has no
    #   single mapping onto the sensor
    clear_alignment_matrix(combined_image.meta)
    _write_stack_noise(combined_image, images_to_combine, weight_array, stacking_method)
    _write_stack_epoch(combined_image, images_to_combine, weight_array)
    #   Same floating type as the stacked frames (calculation in ``dtype``)
    cast_like(combined_image, file_float_dtype(images_to_combine[0]))
    file_name = "combined_filter_{}.fit".format(filter_.replace("''", "p"))
    combined_image.write(out_path / file_name, overwrite=True)
    return file_name


def weights_for_files(
    files: Sequence[str],
    *,
    quality_table: Table | None = None,
    label: str = "",
    indent: int = 2,
) -> np.ndarray:
    """Per-file stack weights from the ``FRMWGHT`` header keyword.

    Frames without the keyword fall back to ``stack_weight`` in
    ``quality_table`` (matched by basename), else to ``1.0`` with a warning.
    """
    lookup: dict[str, float] = {}
    if quality_table is not None and len(quality_table):
        for name, weight in zip(quality_table["file"], quality_table["stack_weight"], strict=True):
            value = float(weight)
            if np.isfinite(value):
                lookup[Path(str(name)).name] = value
    weights = np.ones(len(files), dtype=float)
    missing: list[str] = []
    for i, file_name in enumerate(files):
        header_weight = frame_weight(fits.getheader(file_name))
        if header_weight is not None:
            weights[i] = header_weight
            continue
        base = Path(str(file_name)).name
        if base in lookup:
            weights[i] = lookup[base]
        else:
            missing.append(base)
    if missing:
        terminal_output.print_to_terminal(
            f"{len(missing)} frame(s){' in ' + label if label else ''} without a stack "
            f"weight (FRMWGHT) use weight 1: {', '.join(missing[:5])}"
            f"{', …' if len(missing) > 5 else ''}",
            indent=indent,
            style_name="WARNING",
        )
    return weights


def stack_meta_for_filter(
    quality_table: Table | None,
    filter_: str,
    *,
    weighting: str,
    stacked_files: Sequence[str] | None = None,
) -> dict[str, object]:
    """Header bookkeeping for one filter from the quality table."""
    meta: dict[str, object] = {"weighting": weighting}
    if quality_table is None or len(quality_table) == 0:
        return meta
    filters = np.asarray([str(f) for f in quality_table["filter"]])
    idx = np.flatnonzero(filters == str(filter_))
    if idx.size == 0:
        return meta
    rejected = np.asarray(quality_table["rejected"], dtype=bool)[idx]
    aligned = np.asarray(quality_table["aligned"], dtype=bool)[idx]
    fwhm = np.asarray(quality_table["fwhm_px"], dtype=float)[idx]
    meta["n_frames_total"] = int(idx.size)
    meta["n_rejected"] = int(np.count_nonzero(rejected))
    if np.any(aligned):
        meta["n_align_failed"] = int(np.count_nonzero(~rejected & ~aligned))
    if stacked_files is not None:
        names = {Path(str(f)).name for f in stacked_files}
        used = np.asarray([Path(str(f)).name in names for f in quality_table["file"][idx]])
    else:
        used = ~rejected
    finite = used & np.isfinite(fwhm)
    if np.any(finite):
        meta["fwhm_median"] = float(np.median(fwhm[finite]))
        meta["fwhm_max"] = float(np.max(fwhm[finite]))
    return meta


def stack_image(
    image_path: Path,
    output_dir: Path,
    image_type_list: list[str],
    stacking_method: str = "average",
    dtype: str | np.dtype | None = None,
    new_target_name: str | None = None,
    debug: bool = False,
    n_cores_multiprocessing: int | None = None,
    stack_weighting: str = "none",
    quality_table: Table | None = None,
    keep_input_frames: bool = False,
    stack_background: str = "gradient",
) -> None:
    """
    Combine images

    Parameters
    ----------
    image_path
        Path to the images

    output_dir
        Path to the directory where the master files should be saved to

    image_type_list
        Header keyword characterizing the image type for which the
        shifts shall be determined

    stacking_method
        Method used for combining the images.
        Possibilities: ``median`` or ``average`` or ``sum``
        Default is ``average`.

    dtype
        The dtype that should be used while combining the images.
        Default is ''None''. -> None is equivalent to float64

    new_target_name
        Name of the target. If not None, this target name will be written
        to the FITS header.
        Default is ``None``.

    debug
        If `True` the intermediate files of the data reduction will not
        be removed.
        Default is ``False``.

    n_cores_multiprocessing
        Worker processes (one per filter). Default is ``None``.

    stack_weighting
        Weighting scheme, see
        :data:`~ost_photometry.reduce.frame_selection.STACK_WEIGHTING`.
        Weights are read from the ``FRMWGHT`` header keyword of every frame
        (fallback: ``quality_table``). Default is ``none``.

    quality_table
        Frame-quality table for header bookkeeping and weight fallback.
        Default is ``None``.

    keep_input_frames
        Keep the aligned input frames after stacking (also implied by
        ``debug``). Default is ``False``.

    stack_background
        Sky matching of the frames before combining: ``gradient`` (level
        and large-scale shape), ``level`` or ``none``; see
        :func:`stack_filter_images`. Default is ``gradient``.
    """
    terminal_output.print_to_terminal("Stack light images...", indent=2)
    if stack_weighting not in SUPPORTED_STACK_WEIGHTING:
        raise ValueError(
            f"stack_weighting must be one of {SUPPORTED_STACK_WEIGHTING}, got {stack_weighting!r}"
        )

    #   Sanitize the provided paths
    file_path = checks.check_pathlib_path(image_path)
    out_path = checks.check_pathlib_path(output_dir)

    #   New image collection for the images
    image_file_collection = utilities.image_file_collection(file_path)

    #   Check if image_file_collection is not empty
    if not image_file_collection.files:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}No FITS files found in {file_path}. "
            f"=> EXIT {style.Bcolors.ENDC}"
        )

    #   Determine filter
    image_type = utilities.get_image_type(
        image_file_collection,
        image_type_list,
    )
    filters: set[str] = set(
        h["filter"] for h in image_file_collection.headers(imagetyp=image_type)
    )

    filter_jobs: list[tuple[str, list[str], np.ndarray | None, dict[str, object]]] = []
    for filter_ in sorted(filters):
        images_to_combine = image_file_collection.files_filtered(
            imagetyp=image_type,
            filter=filter_,
            include_path=True,
        )
        if not images_to_combine:
            continue
        weights = None
        if stack_weighting != "none":
            weights = weights_for_files(
                images_to_combine, quality_table=quality_table, label=f"filter {filter_}"
            )
        meta = stack_meta_for_filter(
            quality_table, filter_, weighting=stack_weighting, stacked_files=images_to_combine
        )
        filter_jobs.append((filter_, list(images_to_combine), weights, meta))

    executor = Executor(
        n_cores_multiprocessing,
        n_tasks=len(filter_jobs),
        add_progress_bar=True,
    )
    for filter_, images_to_combine, weights, meta in filter_jobs:
        executor.schedule(
            stack_filter_images,
            args=(images_to_combine, stacking_method, dtype, filter_, out_path, new_target_name),
            kwargs={"weights": weights, "stack_meta": meta, "background": stack_background},
        )

    if executor.err is not None:
        raise RuntimeError(
            f"\n{style.Bcolors.FAIL}Stacking light images using multiprocessing"
            f" failed :({style.Bcolors.ENDC}"
        )
    executor.wait()

    for filter_, images_to_combine, weights, _meta in filter_jobs:
        text = f"Stacked {len(images_to_combine)} frames in filter {filter_}"
        if weights is not None and not np.allclose(weights, weights[0]):
            text += f" ({stack_weighting} weights {weights.min():.2f}-{weights.max():.2f})"
        terminal_output.print_to_terminal(text, indent=2)

    #   Remove individual reduced images
    if not debug and not keep_input_frames:
        shutil.rmtree(file_path, ignore_errors=True)


__all__ = [
    "STACK_META_KEYWORDS",
    "total_exposure_time",
    "prepare_stack_weights",
    "stack_filter_images",
    "stack_image",
    "stack_meta_for_filter",
    "weights_for_files",
]
