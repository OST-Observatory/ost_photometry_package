"""Image alignment orchestration."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path

import ccdproc as ccdp
import numpy as np
from astropy.nddata import CCDData

from ... import checks, style, terminal_output
from ...core.parallel import Executor, workers_for_memory
from .. import utilities
from ..frame_selection import GLOBAL_REFERENCE_KEY
from ..image_collection import image_file_collection as make_image_file_collection
from ..storage import float_dtype
from .accounting import AlignmentResult, FilterAlignment, resolve_reference_index
from .backends import align_frame, make_backend, reference_grid
from .backends import crop_to_common_coverage as crop_frames_to_common_coverage

_OBSERVATION_JD = "observation_jd_sort"

#: Peak memory of one alignment worker per pixel of the reference grid
#: (measured: ~100 B for ``wcs`` / ``aa_true`` at the same binning, ~55 B
#: for bin-2 frames on a bin-1 grid; margin included) plus a fixed part.
ALIGN_BYTES_PER_PIXEL = 120.0
ALIGN_BYTES_FIXED = 3.0e8


def alignment_workers(n_cores_multiprocessing: int | None, reference_path) -> int:
    """Workers whose alignment fits into the available memory (61 Mpx
    QHY600 grid: ~7 GB each), at most ``n_cores_multiprocessing``."""
    try:
        (ny, nx), _ = reference_grid(reference_path)
    except (OSError, KeyError, ValueError):
        return workers_for_memory(n_cores_multiprocessing, 0.0)
    return workers_for_memory(
        n_cores_multiprocessing, ALIGN_BYTES_PER_PIXEL * ny * nx + ALIGN_BYTES_FIXED
    )


def _jd_of(value, convert) -> float:
    if value is None or np.ma.is_masked(value):
        return float("nan")
    try:
        jd = float(convert(value))
    except (TypeError, ValueError):
        return float("nan")
    return jd if np.isfinite(jd) else float("nan")


def observation_jds(summary) -> np.ndarray:
    """JD per row of an ``ImageFileCollection`` summary: ``JD``, else
    ``DATE-OBS``, else ``MJD-OBS``; ``inf`` without any (sorted last).
    Values may be text or masked (a JD only in some of the files)."""
    from astropy.time import Time

    sources = (
        ("jd", lambda v: v),
        ("date-obs", lambda v: Time(str(v).strip(), format="fits").jd),
        ("mjd-obs", lambda v: float(v) + 2400000.5),
    )
    out = np.full(len(summary), np.inf)
    for i in range(len(summary)):
        for column, convert in sources:
            if column in summary.colnames:
                jd = _jd_of(summary[column][i], convert)
                if np.isfinite(jd):
                    out[i] = jd
                    break
    return out


def sort_by_observation_time(collection: ccdp.ImageFileCollection) -> None:
    """Sort ``collection`` in place by :func:`observation_jds` (frames of
    different cameras or programs need not all have a JD)."""
    summary = collection.summary
    if summary is not None and len(summary):
        summary[_OBSERVATION_JD] = observation_jds(summary)
        collection.sort(_OBSERVATION_JD)


def align_images(
        image_path: str | Path, output_dir: str | Path,
        image_type_list: list[str], reference_image_index: int | None = 0,
        enlarged_only: bool = False, shift_method: str = 'aa_true',
        n_cores_multiprocessing: int | None = None,
        rm_outliers: bool = True, filter_window: int = 25,
        threshold: int | float = 10., instrument: str | None = None,
        debug: bool = False, image_output_directory: str | None = None,
        transformation_output_directory: str = 'image_transformations',
        save_only_transformation: bool = False,
        terminal_alignment_comment: str | None = None,
        modify_file_name: bool = False,
        align_filter_wise: bool = False,
        wcs_method: str = "astap",
        force_wcs_determination: bool = False,
        reference_file_names: Mapping[str, str] | None = None,
        crop_to_common_coverage: bool = False,
    ) -> AlignmentResult:
    """
    Calculate shift between images and trim those to the save field of
    view

    Parameters
    ----------
    image_path
        Path to the images

    output_dir
        Path to the directory where the master files should be saved to

    image_type_list
        Header keywords characterizing the image type for which the
        shifts shall be determined

    reference_image_index
        ID of the image that should be used as a reference (after sorting
        by observation time). ``None`` means the first image. Ignored for a
        group that has an entry in ``reference_file_names``.
        Default is ``0``.

    reference_file_names
        Reference frame per group, ``{filter: basename}`` when
        ``align_filter_wise`` is ``True``, else
        ``{GLOBAL_REFERENCE_KEY: basename}``. Typically the sharpest frame
        from the frame-quality step. Default is ``None``.

    enlarged_only
        It true the file selection will be restricted to images with a
        header keyword 'enlarged' that is set to True.
        Default is ``False``.

    shift_method
        Alignment backend. Names and roles:
        :data:`~ost_photometry.reduce.registration.SHIFT_METHODS`.
        Default is ``aa_true``.

    n_cores_multiprocessing
        Number of cores to use during calculation of the image shifts.
        Default is ``None``.

    rm_outliers
        If True outliers in the image shifts will be detected and removed.
        Default is ``True``.

    filter_window
        Width of the median filter window
        Default is ``25``.

    threshold
        Difference above the running median above an element is
        considered to be an outlier.
        Default is ``10.``.

    instrument
        The instrument used
        Default is ``None``.

    debug
        If `True` the intermediate files of the data reduction will not
        be removed.
        Default is ``False``.

    image_output_directory
        Directory to store the aligned images.
        Default is ``None``.

    transformation_output_directory
        Directory to store the image transformation matrices.
        Default is ``image_transformations``.

    save_only_transformation
        If ``True'', only the transformation matrix is saved, not the transformed image itself.
        Default is ``False``.

    terminal_alignment_comment
        Text string that is used to label the output.
        Default is ``None``.

    modify_file_name
        It ``True`` the trimmed image will be saved, using a modified file name.
        Default is ``False``.

    align_filter_wise
        If ``True'', only the images that belong to the same filter will be aligned.
        Default is ``False``.

    wcs_method
        Solver used when ``shift_method='wcs'`` and a frame has no celestial
        WCS yet (``astap``, ``astrometry``). Default is ``astap``.

    force_wcs_determination
        Re-solve WCS even if a celestial solution is already in the header.
        Default is ``False``.

    crop_to_common_coverage
        If ``True``, crop the aligned frames of each group (filter, or all
        frames) to the box every frame of the group covers. Default
        ``False``: the full reference grid, uncovered pixels NaN and masked.

    Returns
    -------
    result
        Which frames were aligned and which were skipped, per group.
    """
    #   Sanitize the provided paths
    file_path = checks.check_pathlib_path(image_path)
    out_path = checks.check_pathlib_path(output_dir)
    references = dict(reference_file_names or {})
    result = AlignmentResult()

    #   Set output paths
    if image_output_directory is not None:
        aligned_path = Path(out_path / image_output_directory)
        checks.clear_directory(aligned_path)
    else:
        aligned_path = out_path

    output_path_transformation = out_path / transformation_output_directory
    checks.clear_directory(output_path_transformation)

    #   New image collection for the images
    image_file_collection = make_image_file_collection(file_path)

    #   Check if image_file_collection is not empty
    if not image_file_collection.files:
        raise RuntimeError(
            f"{style.Bcolors.FAIL}No FITS files found in {file_path}. "
            f"=> EXIT {style.Bcolors.ENDC}"
        )

    #   Get image type
    image_type = utilities.get_image_type(
        image_file_collection,
        image_type_list,
    )

    #   Apply image_file_collection filter to the image collection
    #   -> This is necessary so that:
    #       1) the path to the image directory is
    #          added to the file names. This is required for
    #          `align_image_main`.
    #       2) Files like masks are excluded
    ifc_image_type_filtered = image_file_collection.filter(
        imagetyp=image_type,
    )

    #   Sort by time
    sort_by_observation_time(ifc_image_type_filtered)

    if align_filter_wise:
        #   Determine filter
        filters = set(
            h['filter'] for h in ifc_image_type_filtered.headers()
        )

        for filter_ in filters:
            #   Restrict image collection to those images with the correct
            #   filter
            if enlarged_only:
                #   Select only enlarged images
                ifc_filtered = ifc_image_type_filtered.filter(
                    filter=filter_,
                    enlarged=enlarged_only,
                )
            else:
                ifc_filtered = ifc_image_type_filtered.filter(
                    filter=filter_,
                )

            #   Calculate image shifts and trim images accordingly
            outcome = align_image_main(
                ifc_filtered,
                aligned_path,
                output_path_transformation,
                shift_method=shift_method,
                n_cores_multiprocessing=n_cores_multiprocessing,
                reference_image_index=reference_image_index,
                terminal_alignment_comment=f'\tDisplacement for images in filter: {filter_}',
                rm_outliers=rm_outliers,
                filter_window=filter_window,
                instrument=instrument,
                threshold=threshold,
                verbose=debug,
                save_only_transformation=save_only_transformation,
                wcs_method=wcs_method,
                force_wcs_determination=force_wcs_determination,
                reference_file_name=references.get(str(filter_)),
                label=f"filter {filter_}",
                crop_to_common_coverage=crop_to_common_coverage,
            )
            result.add(outcome)
    else:
        if enlarged_only:
            #   Select only enlarged images
            ifc_filtered = ifc_image_type_filtered.filter(
                enlarged=enlarged_only,
            )
        else:
            ifc_filtered = ifc_image_type_filtered

        #   Calculate image shifts and trim images accordingly
        outcome = align_image_main(
            ifc_filtered,
            aligned_path,
            output_path_transformation,
            shift_method=shift_method,
            n_cores_multiprocessing=n_cores_multiprocessing,
            reference_image_index=reference_image_index,
            terminal_alignment_comment=terminal_alignment_comment,
            rm_enlarged_keyword=enlarged_only,
            modify_file_name=modify_file_name,
            rm_outliers=rm_outliers,
            filter_window=filter_window,
            instrument=instrument,
            threshold=threshold,
            verbose=debug,
            save_only_transformation=save_only_transformation,
            wcs_method=wcs_method,
            force_wcs_determination=force_wcs_determination,
            reference_file_name=references.get(GLOBAL_REFERENCE_KEY),
            label="all frames",
            crop_to_common_coverage=crop_to_common_coverage,
        )
        result.add(outcome)

    for outcome in result.per_group.values():
        terminal_output.print_to_terminal(
            outcome.summary_line(),
            indent=2,
            style_name="WARNING" if outcome.skipped else "BOLD",
        )

    #   Remove reduced files if they exist, but only if they are no longer
    #   needed. DO NOT remove files if only enlarged images are aligned, as
    #   this is currently done directly in the output directory, so this would
    #   remove all results. DO NOT remove files when running in debug mode.
    #   Do not remove images if only transformations are saved, so that there
    #   are still reduced images for checking. This will be simplified in a
    #   future release.
    #   Never the directory the aligned frames were written to: aligning the
    #   stacks of the filters reads and writes the output directory itself,
    #   and removing it deleted every result.
    keep_input = file_path.resolve() in {aligned_path.resolve(), *aligned_path.resolve().parents}
    if not debug and not save_only_transformation and not enlarged_only and not keep_input:
        shutil.rmtree(file_path, ignore_errors=True)

    return result


def align_image_main(
        image_file_collection: ccdp.ImageFileCollection, output_path: Path,
        output_path_transformation: Path,
        shift_method: str = 'aa_true',
        n_cores_multiprocessing: int | None = None,
        reference_image_index: int | None = 0,
        terminal_alignment_comment: str | None = None,
        rm_enlarged_keyword: bool = False, modify_file_name: bool = False,
        rm_outliers: bool = True, filter_window: int = 25,
        threshold: int | float = 10., instrument: str | None = None,
        verbose: bool = False, save_only_transformation: bool = False,
        wcs_method: str = "astap",
        force_wcs_determination: bool = False,
        reference_file_name: str | None = None,
        label: str | None = None,
        crop_to_common_coverage: bool = False,
    ) -> FilterAlignment:
    """
    Core steps of the image shift calculations and trimming to a
    common filed of view

    Parameters
    ----------
    image_file_collection
        Image file collection with all images

    output_path
        Path to the output directory

    output_path_transformation
        Path to save the image transformation matrices

    shift_method
        Alignment backend. See
        :data:`~ost_photometry.reduce.registration.SHIFT_METHODS`.
        Default is ``aa_true``.

    n_cores_multiprocessing
        Number of cores to use during calculation of the image shifts.
        Default is ``None``.

    reference_image_index
        ID of the image that should be used as a reference. ``None`` means
        the first image. Ignored when ``reference_file_name`` is given.
        Default is ``0``.

    reference_file_name
        Basename of the reference frame; takes precedence over
        ``reference_image_index``. Default is ``None``.

    label
        Group label used in the alignment summary (e.g. ``filter V``).
        Default is ``None`` (``all frames``).

    terminal_alignment_comment
        Text string that is used to label the output.
        Default is ``None``.

    rm_enlarged_keyword
        It True the header keyword 'enlarged' will be removed.
        Default is ``False``.

    modify_file_name
        It True the trimmed image will be saved, using a modified file
        name.
        Default is ``False``.

    rm_outliers
        If True outliers in the image shifts will be detected and removed.
        Default is ``True``.

    filter_window
        Width of the median filter window
        Default is ``25``.

    threshold
        Difference above the running median above an element is
        considered to be an outlier.
        Default is ``10.``.

    instrument
        The instrument used
        Default is ``None``.

    verbose
        If True additional output will be printed to the console
        Default is ``False``.

    save_only_transformation
        If ``True'', only the transformation matrix is saved, not the transformed image itself.
        Default is ``False``.

    wcs_method
        Solver used when ``shift_method='wcs'``. Default is ``astap``.

    force_wcs_determination
        Re-solve WCS even if a celestial solution is already present.
        Default is ``False``.

    crop_to_common_coverage
        If ``True``, crop the aligned frames of this group to the box that
        every frame covers. Default ``False``: every frame keeps the full
        reference grid, uncovered pixels NaN and masked.

    Returns
    -------
    outcome
        Aligned and skipped frames of this group.
    """
    if terminal_alignment_comment is None:
        terminal_alignment_comment = '\tImage displacement:'
    elif not isinstance(terminal_alignment_comment, str):
        terminal_output.print_to_terminal(
            "The 'terminal_alignment_comment' is not a string as expected. "
            "Set it to the default.",
            indent=2,
            style_name='WARNING',
        )
        terminal_alignment_comment = '\tImage displacement:'

    group_label = label or "all frames"
    files = list(image_file_collection.files)
    if not files:
        return FilterAlignment(label=group_label, reference_file="", n_total=0)

    #   Resolve the reference frame (explicit file wins over the index)
    reference_image_index = resolve_reference_index(
        files, reference_image_index, reference_file_name
    )
    reference_path_name = files[reference_image_index]
    terminal_output.print_to_terminal(
        f"Reference frame ({group_label}): {Path(reference_path_name).name}",
        indent=2,
    )

    #   One backend per method: group step (shifts and their outliers, plate
    #   solutions), then every frame onto the reference grid
    backend = make_backend(
        shift_method,
        wcs_method=wcs_method,
        force_wcs_determination=force_wcs_determination,
    )
    transforms, pre_skipped = backend.prepare(
        files,
        reference_image_index,
        n_cores_multiprocessing=n_cores_multiprocessing,
        comment=terminal_alignment_comment,
        rm_outliers=rm_outliers,
        filter_window=filter_window,
        threshold=threshold,
        output_path=output_path,
    )
    skipped_paths = {str(path) for path, _note in pre_skipped}
    to_apply = [path for path in files if str(path) not in skipped_paths]

    terminal_output.print_to_terminal(
        f"Align {len(to_apply)} frame(s) onto the reference grid ({shift_method})",
        indent=2,
    )
    n_workers = alignment_workers(n_cores_multiprocessing, reference_path_name)
    if n_cores_multiprocessing is not None and 0 < n_workers < n_cores_multiprocessing:
        terminal_output.print_to_terminal(
            f"{n_workers} worker(s) instead of {n_cores_multiprocessing}: the free memory "
            "limits the alignment onto this reference grid",
            indent=2,
        )
    executor = Executor(
        n_workers,
        n_tasks=len(to_apply),
        add_progress_bar=True,
    )
    for current_image_name in to_apply:
        executor.schedule(
            align_frame,
            args=(
                backend,
                current_image_name,
                reference_path_name,
                transforms.get(Path(current_image_name).name),
                output_path,
                output_path_transformation,
            ),
            kwargs={
                'modify_file_name': modify_file_name,
                'rm_enlarged_keyword': rm_enlarged_keyword,
                'instrument': instrument,
                'save_only_transformation': save_only_transformation,
            },
        )

    #   Exit if exceptions occurred
    if executor.err is not None:
        raise RuntimeError(
            f'\n{style.Bcolors.FAIL}Image alignment ({shift_method}) failed. '
            f'It was not possible to recover from this error.'
            f':({style.Bcolors.ENDC}'
        ) from executor.err

    #   Close multiprocessing pool and wait until it finishes
    executor.wait()
    results = [entry[0] for entry in executor.res if entry]
    written = [entry[1] for entry in executor.res if entry and entry[1]]
    outcome = FilterAlignment.from_results(
        group_label, reference_path_name, files, results, pre_skipped=pre_skipped
    )

    if crop_to_common_coverage and written:
        crop_frames_to_common_coverage(
            [Path(output_path) / name for name in written], label=group_label
        )

    return outcome


def make_big_images(
        image_path: str | Path, output_dir: str | Path,
        image_type_list: list[str], combined_only: bool = True,
        set_efault_file_name: bool = False,
    ) -> None:
    """
    Image size unification:
        Find the largest image and use this for all other images

    Parameters
    ----------
    image_path
        Path to the images

    output_dir
        Path to the directory where the master files should be saved to

    image_type_list
        Header keyword characterizing the image type for which the
        shifts shall be determined

    combined_only
        It true the file selection will be restricted to images with a
        header keyword 'combined' that is set to True.
        Default is ``True``.

    set_efault_file_name
        If ``True'', a new filename is created that marks the image as
        enlarged and contains the filter used.
        Default is ``False``.
    """
    #   Sanitize the provided paths
    file_path = checks.check_pathlib_path(image_path)
    out_path = checks.check_pathlib_path(output_dir)

    #   New image collection for the images
    image_file_collection = make_image_file_collection(file_path)

    #   Image list
    image_type = utilities.get_image_type(
        image_file_collection,
        image_type_list,
    )
    img_dict: dict[str, CCDData] = {
        file_name: ccd for ccd, file_name in image_file_collection.ccds(
            imagetyp=image_type,
            return_fname=True,
            combined=combined_only,
        )
    }

    #   Image list
    image_list: list[CCDData] = list(img_dict.values())

    #   File name list
    file_names: list[str] = list(img_dict.keys())

    #   Number of images
    n_images = len(file_names)

    #   Get image dimensions
    image_shape_array_x = np.zeros(n_images, dtype='int')
    image_shape_array_y = np.zeros(n_images, dtype='int')
    for i, current_image in enumerate(image_list):
        #   Original image dimension
        image_shape_array_x[i] = current_image.shape[1]
        image_shape_array_y[i] = current_image.shape[0]

    #   Maximum size
    image_shape_x_max = np.max(image_shape_array_x)
    image_shape_y_max = np.max(image_shape_array_y)

    for i, current_image in enumerate(image_list):
        #   Make big image ans mask
        float_type = float_dtype(current_image) or np.float64
        big_image = np.zeros((image_shape_y_max, image_shape_x_max), dtype=float_type)
        big_mask = np.ones((image_shape_y_max, image_shape_x_max), dtype=bool)
        big_uncertainty = np.zeros((image_shape_y_max, image_shape_x_max), dtype=float_type)

        #   Fill image and mask
        big_image[0:image_shape_array_y[i], 0:image_shape_array_x[i]] = current_image.data
        big_mask[0:image_shape_array_y[i], 0:image_shape_array_x[i]] = current_image.mask
        big_uncertainty[0:image_shape_array_y[i], 0:image_shape_array_x[i]] = current_image.uncertainty.array

        #   Replace
        current_image.data = big_image
        current_image.mask = big_mask
        current_image.uncertainty.array = big_uncertainty

        #   Add Header keyword to mark the file as a Master
        current_image.meta['enlarged'] = True
        current_image.meta.remove('combined')

        #   Get filter
        filter_ = current_image.meta['filter']

        #   Define name and write trimmed image to disk
        if set_efault_file_name:
            file_name = 'combined_enlarged_filter_{}.fit'.format(
                filter_.replace("''", "p")
            )
        else:
            file_name = file_names[i]
        current_image.write(out_path / file_name, overwrite=True)
