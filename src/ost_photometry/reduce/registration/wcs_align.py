"""Align images by reprojecting onto a shared celestial WCS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData, StdDevUncertainty
from astropy.wcs import WCS

from ... import terminal_output
from ... import utilities as base_utilities
from ...core.pixel_masks import warn_if_mask_too_large
from ...fits_headers import update_path, wcs_from_header, wcs_without_observation_time
from ...wcs import find_wcs_for_image, wcs_maps_distinct_sky_positions
from .accounting import ApplyResult, exception_note


def celestial_wcs_from_ccd(ccd: CCDData) -> WCS | None:
    """Return a celestial WCS from ``ccd``, or ``None`` if none is present."""
    wcs_obj = ccd.wcs
    if wcs_obj is None and ccd.meta is not None:
        try:
            wcs_obj = wcs_from_header(ccd.meta)
        except Exception:
            return None
    if wcs_obj is None:
        return None
    try:
        if not wcs_obj.is_celestial:
            return None
    except Exception:
        return None
    return wcs_obj


def celestial_wcs_from_header(header: fits.Header) -> WCS | None:
    """Celestial WCS of a FITS header, or ``None`` (as :func:`celestial_wcs_from_ccd`)."""
    try:
        wcs_obj = wcs_from_header(header.copy())
        return wcs_obj if wcs_obj.is_celestial else None
    except Exception:  # noqa: BLE001 - a broken WCS header only loses the WCS
        return None


def pixel_offset_on_reference(
    src_wcs: WCS,
    src_shape: tuple[int, ...],
    dst_wcs: WCS,
) -> tuple[float, float]:
    """
    Pixel of the source-image centre on the destination grid, minus the
    source-centre pixel. Same-shape frames: this is the bulk (dx, dy) shift.

    ``(dx, dy)`` uses FITS/WCS pixel axes (x along NAXIS1, y along NAXIS2):
    destination pixel of the source centre minus the source-centre pixel.
    That is **not** the ``ndi.shift`` convention of “how much to shift the
    other image onto the reference”. A source that sits 3 pixels left of
    the reference reports ``dx = +3`` here, because its centre maps to a
    larger x on the destination grid. YAML ``dx_pix`` / ``dy_pix`` follow
    this definition so they stay consistent with the WCS path; do not flip
    the sign silently.
    """
    ny, nx = int(src_shape[0]), int(src_shape[1])
    x0 = (nx - 1) / 2.0
    y0 = (ny - 1) / 2.0
    sky = src_wcs.pixel_to_world(x0, y0)
    x1, y1 = dst_wcs.world_to_pixel(sky)
    return float(x1 - x0), float(y1 - y0)


def affine_on_reference(
    src_wcs: WCS,
    src_shape: tuple[int, ...],
    dst_wcs: WCS,
    n_grid: int = 5,
) -> list[list[float]] | None:
    """Affine 3x3 approximation of the mapping source pixel -> destination pixel.

    Least-squares fit over an ``n_grid`` x ``n_grid`` grid of source pixels
    (0-based, x along NAXIS1) sent through the sky. Distortion beyond an
    affine map is ignored (fine for sensor positions, not for resampling).
    ``None`` when the points do not map.
    """
    ny, nx = int(src_shape[0]), int(src_shape[1])
    gx, gy = np.meshgrid(np.linspace(0, nx - 1, n_grid), np.linspace(0, ny - 1, n_grid))
    gx, gy = gx.ravel(), gy.ravel()
    try:
        x1, y1 = dst_wcs.world_to_pixel(src_wcs.pixel_to_world(gx, gy))
    except (ValueError, TypeError):
        return None
    x1, y1 = np.asarray(x1, dtype=float), np.asarray(y1, dtype=float)
    good = np.isfinite(x1) & np.isfinite(y1)
    if good.sum() < 3:
        return None
    design = np.column_stack([gx[good], gy[good], np.ones(good.sum())])
    row_x = np.linalg.lstsq(design, x1[good], rcond=None)[0]
    row_y = np.linalg.lstsq(design, y1[good], rcond=None)[0]
    return [row_x.tolist(), row_y.tolist(), [0.0, 0.0, 1.0]]


def fits_has_celestial_wcs(path: str | Path) -> bool:
    """True if the primary HDU has a celestial WCS that maps corners apart."""
    path = Path(path)
    with fits.open(path) as hdul:
        header = hdul[0].header
        data = hdul[0].data
    try:
        wcs_obj = wcs_from_header(header)
    except Exception:
        return False
    if not wcs_obj.is_celestial:
        return False
    if data is None:
        return False
    ny, nx = data.shape
    return wcs_maps_distinct_sky_positions(wcs_obj, (nx, ny))


def ensure_celestial_wcs_on_fits(
    path: str | Path,
    output_dir: str | Path,
    *,
    wcs_method: str = "astap",
    force: bool = False,
    indent: int = 2,
) -> bool:
    """
    Solve and persist a celestial WCS on ``path`` if missing.

    Returns ``True`` if the file then has a celestial WCS. ASTAP writes the
    solution in place; astrometry/twirl persist via :func:`find_wcs_for_image`.
    """
    path = Path(path)
    if fits_has_celestial_wcs(path) and not force:
        return True
    if wcs_method == "twirl":
        terminal_output.print_to_terminal(
            "shift_method='wcs' cannot use wcs_method='twirl' (needs star "
            f"positions). Skip WCS solve for {path.name}; use 'astap'.",
            indent=indent,
            style_name="WARNING",
        )
        return False
    image = base_utilities.Image(0, "filter", path, output_dir)
    try:
        with terminal_output.quiet():  # one frame of many: details only
            find_wcs_for_image(
                image,
                method=wcs_method,
                force_wcs_determination=force,
                indent=indent,
            )
    except RuntimeError as exc:
        terminal_output.print_to_terminal(
            f"WCS solve failed for {path.name}: {exc}. Skip this frame.",
            indent=indent,
            style_name="WARNING",
        )
        return False
    return fits_has_celestial_wcs(path)


#: Pixel-area ratios closer to 1 than this are plate-solution noise.
AREA_RATIO_TOLERANCE = 1e-3

#: Solved frames tried as WCS donor of an unsolved frame (closest in time
#: first), and the largest scale difference of a star-pattern match between
#: two frames of the same camera setup (more is a wrong match).
WCS_DONOR_ATTEMPTS = 3
WCS_DONOR_MAX_SCALE_DIFFERENCE = 0.01


def _camera_setup(header: fits.Header) -> tuple:
    """Frames of one camera setup share their pixel grid on the sky."""
    return (
        str(header.get("INSTRUME", "")).strip(),
        int(header.get("NAXIS1", 0) or 0),
        int(header.get("NAXIS2", 0) or 0),
        str(header.get("XBINNING", 1)),
        str(header.get("YBINNING", 1)),
    )


def _header_jd(header: fits.Header) -> float:
    try:
        return float(header["JD"])
    except (KeyError, TypeError, ValueError):
        pass
    try:
        from astropy.time import Time

        return float(Time(str(header["DATE-OBS"]).strip(), format="fits").jd)
    except (KeyError, TypeError, ValueError):
        return float("inf")


def _finite_image(path: Path) -> np.ndarray:
    data = np.asarray(fits.getdata(path, ext=0), dtype=float)
    finite = np.isfinite(data)
    if not finite.all():
        data = np.where(finite, data, np.nanmedian(data) if finite.any() else 0.0)
    return data


def transfer_wcs(path: str | Path, donor_path: str | Path) -> bool:
    """Give ``path`` the celestial WCS of ``donor_path`` (a solved frame of the
    same camera setup), mapped through the star-pattern similarity transform
    between the two frames (astroalign).

    The transform has no shear, so the axes keep the donor's scale and
    orthogonality; distortion terms (SIP) of the donor are dropped (small
    fields). Returns ``True`` when ``path`` then has a celestial WCS.
    """
    import astroalign as aa

    path, donor_path = Path(path), Path(donor_path)
    donor_header = fits.getheader(donor_path)
    donor = wcs_from_header(donor_header).celestial
    if not donor.has_celestial:
        return False
    try:
        transform, _ = aa.find_transform(_finite_image(path), _finite_image(donor_path),
                                         detection_sigma=3)
    except (aa.MaxIterError, TypeError, ValueError):
        return False
    if abs(float(transform.scale) - 1.0) > WCS_DONOR_MAX_SCALE_DIFFERENCE:
        return False

    #   donor pixel (0-based) q = M p + t of this frame's pixel p
    matrix = np.asarray(transform.params[:2, :2], dtype=float)
    shift = np.asarray(transform.params[:2, 2], dtype=float)
    solved = WCS(naxis=2)
    solved.wcs.ctype = [str(c).replace("-SIP", "") for c in donor.wcs.ctype]
    solved.wcs.cunit = donor.wcs.cunit
    solved.wcs.crval = donor.wcs.crval
    solved.wcs.cd = donor.pixel_scale_matrix @ matrix
    solved.wcs.crpix = 1.0 + np.linalg.solve(matrix, np.asarray(donor.wcs.crpix) - 1.0 - shift)
    if donor.wcs.radesys:
        solved.wcs.radesys = donor.wcs.radesys
    if np.isfinite(donor.wcs.equinox):
        solved.wcs.equinox = donor.wcs.equinox

    with fits.open(update_path(path), mode="update") as hdul:
        header = hdul[0].header
        for key in [k for k in header if k.startswith(("CD1_", "CD2_", "PC1_", "PC2_", "CDELT",
                                                        "CROTA", "CRPIX", "CRVAL", "CTYPE",
                                                        "CUNIT", "A_", "B_", "AP_", "BP_"))]:
            header.remove(key, ignore_missing=True, remove_all=True)
        header.update(solved.to_header())
        header["WCSSRC"] = (donor_path.name[:68], "WCS of this frame via star pattern")
    return fits_has_celestial_wcs(path)


def transfer_wcs_from_solved_frames(
    unsolved: list[str],
    candidates: list[str],
    *,
    indent: int = 2,
) -> tuple[list[str], list[str]]:
    """WCS for frames ASTAP could not solve, from solved frames of the same
    camera setup (:func:`transfer_wcs`, the closest in time first). Returns
    ``(rescued, failed)``.
    """
    solved = []
    for name in candidates:
        if fits_has_celestial_wcs(name):
            header = fits.getheader(name)
            solved.append((name, _camera_setup(header), _header_jd(header)))
    rescued: list[str] = []
    failed: list[str] = []
    for name in unsolved:
        header = fits.getheader(name)
        setup, jd = _camera_setup(header), _header_jd(header)
        donors = sorted((s for s in solved if s[1] == setup),
                        key=lambda s: abs(s[2] - jd) if np.isfinite(s[2] - jd) else np.inf)
        if any(transfer_wcs(name, donor) for donor, _setup, _jd in donors[:WCS_DONOR_ATTEMPTS]):
            rescued.append(name)
        else:
            failed.append(name)
    if unsolved:
        terminal_output.print_to_terminal(
            f"{len(unsolved)} frame(s) without a plate solution: {len(rescued)} got the WCS "
            "of a solved frame of the same camera via the star pattern"
            + (f", {len(failed)} skipped (no solved frame of the same camera setup, or no "
               "star match)" if failed else ""),
            indent=indent,
            style_name="WARNING" if failed else "NORMAL",
        )
    return rescued, failed


#: Output pixels per ``reproject_interp`` call. reproject builds its
#: coordinate arrays for the whole output at once (~150 B per pixel, 9 GB
#: for a 61 Mpx QHY600 grid); strips bound that to ~0.15 GB.
REPROJECT_STRIP_PIXELS = 1_000_000


def reproject_in_strips(
    values: np.ndarray,
    src_wcs: WCS,
    target_wcs: WCS,
    target_shape: tuple[int, int],
    order: str = "bilinear",
) -> np.ndarray:
    """``reproject_interp`` of ``values`` onto ``target_wcs`` in row strips
    of the output (same values, bounded memory). NaN outside the source."""
    from reproject import reproject_interp

    ny, nx = (int(n) for n in target_shape)
    rows = max(1, REPROJECT_STRIP_PIXELS // max(nx, 1))
    out = np.empty((ny, nx), dtype=float)
    for y0 in range(0, ny, rows):
        y1 = min(ny, y0 + rows)
        part, _ = reproject_interp(
            (values, src_wcs), target_wcs[y0:y1, :], shape_out=(y1 - y0, nx), order=order,
        )
        out[y0:y1] = part
    return out


def reproject_ccd_onto_wcs(
    ccd: CCDData,
    target_wcs: WCS,
    target_shape: tuple[int, int],
) -> CCDData:
    """Reproject ``ccd`` onto ``target_wcs`` / ``target_shape`` (bilinear).

    Data, mask and σ are reprojected in strips
    (:func:`reproject_in_strips`); the data as ``ccdproc.wcs_project``
    does (bilinear, scaled by the pixel-area ratio, WCS keywords dropped
    from the header).
    """
    from astropy.wcs.utils import proj_plane_pixel_area

    from ...core.pixel_masks import fill_masked_pixels, resample_mask, resample_uncertainty

    src_wcs = celestial_wcs_from_ccd(ccd)
    if src_wcs is None:
        raise ValueError("CCD has no celestial WCS to reproject from.")
    ccd.wcs = src_wcs
    #   The output keeps this frame's time, not that of the target WCS frame
    target_wcs = wcs_without_observation_time(target_wcs)

    #   Bilinear resampling smears every masked defect into its neighbours,
    #   so fill defects with the local median first. The mask is resampled
    #   separately below; ``wcs_project`` would flag every output pixel with
    #   *any* masked contribution (``> 1e-8``) and grow the mask several-fold.
    source_mask = None if ccd.mask is None else np.asarray(ccd.mask, dtype=bool)
    if source_mask is not None and source_mask.any():
        ccd = ccd.copy()
        ccd.data = fill_masked_pixels(ccd.data, source_mask)
        ccd.mask = None

    target_shape = tuple(int(n) for n in target_shape)
    raw = reproject_in_strips(np.asarray(ccd.data), src_wcs, target_wcs, target_shape)
    raw *= float(proj_plane_pixel_area(target_wcs) / proj_plane_pixel_area(src_wcs))
    try:
        from astropy.nddata.ccddata import _generate_wcs_and_update_header

        header, _ = _generate_wcs_and_update_header(ccd.header)
    except ImportError:  # private astropy helper (also used by ccdproc)
        header = ccd.meta.copy()
    projected = CCDData(raw, wcs=target_wcs, header=header, unit=ccd.unit)
    del raw

    def _nearest(values: np.ndarray) -> np.ndarray:
        return reproject_in_strips(values, src_wcs, target_wcs, target_shape, "nearest-neighbor")

    footprint = ~np.isfinite(np.asarray(projected.data, dtype=float))
    warped_mask = resample_mask(source_mask, _nearest)
    projected.mask = footprint if warped_mask is None else (footprint | warped_mask)

    #   wcs_project scales the data by the pixel-area ratio k (flux per pixel);
    #   σ follows as √k·σ, and the per-pixel noise keywords with it. Within
    #   AREA_RATIO_TOLERANCE k is the noise of the plate solutions (same
    #   binning): undone, so frames do not get random flux factors.
    area_ratio = float(proj_plane_pixel_area(target_wcs) / proj_plane_pixel_area(src_wcs))
    if abs(area_ratio - 1.0) < AREA_RATIO_TOLERANCE:
        projected.data = np.asarray(projected.data) / area_ratio
        area_ratio = 1.0
    if ccd.uncertainty is not None:

        def _bilinear(values: np.ndarray) -> np.ndarray:
            return reproject_in_strips(values, src_wcs, target_wcs, target_shape)

        projected.uncertainty = StdDevUncertainty(
            resample_uncertainty(
                np.asarray(ccd.uncertainty.array, dtype=float),
                source_mask,
                _bilinear,
                area_ratio=area_ratio,
            )
        )
    scale_noise_keywords(projected.meta, area_ratio)

    return projected


def scale_noise_keywords(meta, area_ratio: float) -> None:
    """``SATLEVEL`` × k and ``RDNOISE`` × √k after resampling by area ratio k.

    Pixel values scale by k, so saturation does; the read noise follows the
    σ map convention (√k, correct for aperture sums).
    """
    k = float(area_ratio)
    if not np.isfinite(k) or k <= 0 or abs(k - 1.0) < 1e-6:
        return
    if "SATLEVEL" in meta:
        meta["SATLEVEL"] = float(meta["SATLEVEL"]) * k
    if "RDNOISE" in meta:
        meta["RDNOISE"] = float(meta["RDNOISE"]) * np.sqrt(k)
    meta["PIXAREAR"] = (k, "Pixel area ratio of the resampling (new/old)")


def reproject_onto_reference(
    current_image_name: str | Path,
    reference_image_name: str | Path,
    *,
    wcs_method: str = "astap",
    force_wcs_determination: bool = False,
    solve_dir: str | Path | None = None,
) -> tuple[CCDData, float, float, list[list[float]] | None]:
    """One frame reprojected onto the reference grid, its ``(dx, dy)`` and
    the affine approximation of the pixel mapping (:func:`affine_on_reference`).

    Solves missing plate solutions first (``solve_dir``: working directory
    of the solver, default the frame's directory). Raises
    :class:`~ost_photometry.reduce.registration.backends.AlignmentFailed`
    when a frame cannot be aligned.
    """
    from .backends import AlignmentFailed

    current_path = Path(current_image_name)
    reference_path = Path(reference_image_name)
    solve_dir = Path(solve_dir) if solve_dir is not None else current_path.parent

    if not ensure_celestial_wcs_on_fits(
        current_path, solve_dir, wcs_method=wcs_method, force=force_wcs_determination,
    ):
        raise AlignmentFailed("no celestial WCS")
    if not ensure_celestial_wcs_on_fits(
        reference_path, solve_dir, wcs_method=wcs_method, force=force_wcs_determination,
    ):
        terminal_output.print_to_terminal(
            f"Reference image has no WCS ({reference_path.name}); cannot "
            "align with shift_method='wcs'.",
            indent=2,
            style_name="WARNING",
        )
        raise AlignmentFailed("reference has no celestial WCS")

    current_ccd = CCDData.read(current_path)
    #   the reference grid from its header: its data, σ and mask are not
    #   needed (17 B per pixel and worker)
    reference_header = fits.getheader(reference_path)
    reference_shape = (int(reference_header["NAXIS2"]), int(reference_header["NAXIS1"]))
    src_wcs = celestial_wcs_from_ccd(current_ccd)
    dst_wcs = celestial_wcs_from_header(reference_header)
    if src_wcs is None or dst_wcs is None:
        raise AlignmentFailed("missing celestial WCS after solve")

    if current_path.resolve() == reference_path.resolve():
        return current_ccd, 0.0, 0.0, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    try:
        output_image = reproject_ccd_onto_wcs(
            current_ccd,
            dst_wcs,
            reference_shape,
        )
    except (ValueError, TypeError, ImportError) as exc:
        raise AlignmentFailed(exception_note(exc)) from exc
    dx, dy = pixel_offset_on_reference(src_wcs, current_ccd.data.shape, dst_wcs)
    warn_if_mask_too_large(
        getattr(output_image, "mask", None),
        label=f"WCS align {current_path.name}",
        footprint=~np.isfinite(np.asarray(output_image.data, dtype=float)),
    )
    terminal_output.print_to_terminal(
        f"WCS align {current_path.name}: dx={dx:+.2f} pix, dy={dy:+.2f} pix",
        indent=2,
        style_name="DETAIL",
    )
    matrix = affine_on_reference(src_wcs, current_ccd.data.shape, dst_wcs)
    return output_image, float(dx), float(dy), matrix


def apply_wcs_align(
    current_image_name: str,
    reference_image_name: str,
    output_path: Path,
    output_path_transformation: Path,
    *,
    modify_file_name: bool = False,
    rm_enlarged_keyword: bool = False,
    instrument: str | None = None,
    save_only_transformation: bool = False,
    wcs_method: str = "astap",
    force_wcs_determination: bool = False,
) -> ApplyResult:
    """Reproject one science frame onto the reference image WCS and write it.

    Returns ``(basename, success, note)`` for the alignment accounting.
    Same as ``shift_method='wcs'`` in
    :func:`~ost_photometry.reduce.registration.align.align_image_main`.
    """
    from .backends import WcsBackend, align_frame

    backend = WcsBackend(wcs_method, force_wcs_determination)
    backend.solve_dir = Path(output_path)
    result, _written = align_frame(
        backend,
        str(current_image_name),
        str(reference_image_name),
        None,
        Path(output_path),
        Path(output_path_transformation),
        modify_file_name=modify_file_name,
        rm_enlarged_keyword=rm_enlarged_keyword,
        instrument=instrument,
        save_only_transformation=save_only_transformation,
    )
    return result


__all__ = [
    "WCS_DONOR_ATTEMPTS",
    "apply_wcs_align",
    "reproject_onto_reference",
    "celestial_wcs_from_ccd",
    "ensure_celestial_wcs_on_fits",
    "fits_has_celestial_wcs",
    "pixel_offset_on_reference",
    "affine_on_reference",
    "reproject_ccd_onto_wcs",
    "transfer_wcs",
    "transfer_wcs_from_solved_frames",
]
