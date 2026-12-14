"""Register and stack the reduced lights of a calibration plan per target.

Calibration happened per reduction unit (mount session x electronic
setup); stacking happens per target, camera and filter over all sessions
and nights in which the target was observed. All frames of a target -
every filter and camera - are registered onto one reference grid (the
sharpest frame of the finest pixel scale), so the stacks of one target
line up pixel by pixel.
"""

from __future__ import annotations

import math
import shutil
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData
from astropy.table import Table

from ...archive.cache import safe_name
from ...fits_headers import clear_cosmics_identified, cosmics_identified, update_path
from ...wcs import pointing_from_header
from .. import registration
from ..detector_noise import (
    READ_NOISE_KEY,
    SATURATION_KEY,
    stack_noise_values,
    write_noise_header,
)
from ..frame_selection import (
    GLOBAL_REFERENCE_KEY,
    FrameSelection,
    mark_reference_frames,
    mark_selection,
    merge_alignment_result,
    rank_frames,
    read_quality_table,
    set_string_column,
    stack_weights,
    write_quality_table,
)
from ..grouping.setup_keys import camera_id, filter_name
from ..grouping.targets import normalize_name
from ..quality import (
    measure_directory_quality,
    move_rejected_frames,
    plot_frame_quality,
    write_quality_to_headers,
    write_weights_to_headers,
)
from ..registration.moving_object import (
    align_on_moving_object,
    composite_stack,
    major_body,
    mark_object_stack,
    object_track,
)
from ..storage import cast_like
from ..weighted_combine import BACKGROUND_MATCHING, weighted_average_combine
from .stack import stack_filter_images, stack_meta_for_filter

CAMERA_COMBINATIONS = ("separate", "combine")
LIGHT_TYPES = ["Light Frame", "Light", "LIGHT"]


def _check_stack_settings(settings: StackSettings) -> None:
    if settings.camera_combination not in CAMERA_COMBINATIONS:
        raise ValueError(f"camera_combination must be one of {CAMERA_COMBINATIONS}")
    if settings.stack_background not in BACKGROUND_MATCHING:
        raise ValueError(f"stack_background must be one of {BACKGROUND_MATCHING}, "
                         f"got {settings.stack_background!r}")


@dataclass
class StackSettings:
    frame_selection: Mapping[str, object] | FrameSelection | None = None
    stack_weighting: str = "fwhm"
    stack_method: str = "average"
    #: Sky matching before stacking: "gradient", "level" or "none"
    stack_background: str = "gradient"
    shift_method: str = "wcs"
    wcs_method: str = "astap"
    camera_combination: str = "separate"
    keep_aligned_lights: bool = True
    #: Also register frames the selection rejects (they are not stacked), so
    #: that a later re-stack (:func:`restack_planned`) can loosen the selection
    align_rejected: bool = False
    #: With ``keep_aligned_lights``: False deletes the reduced frame (in
    #: ``reduced/<unit>/``) of every aligned frame, so each is stored once.
    keep_reduced_lights: bool = False
    min_frames: int = 1
    stack_below_min_frames: bool = False
    n_cores_multiprocessing: int | None = None
    dtype: str | None = None
    #: Moving objects: target name -> ephemeris name (minor planet number or
    #: name, comet designation; empty = the target name). Planets and the
    #: Moon are recognised by the target name without an entry. Such a target
    #: gets a second stack on the object in ``<target>/on_object/``.
    moving_objects: Mapping[str, str] = field(default_factory=dict)
    #: Also a composite per object stack in ``<target>/composite/``: the
    #: object (and its moons) from the object stack, stars and sky from the
    #: star stack.
    moving_object_composite: bool = True


def moving_object_for(name: str, settings: StackSettings) -> str | None:
    """Ephemeris name of a target to stack on, or ``None`` (not moving)."""
    wanted = {normalize_name(k): (v or k) for k, v in dict(settings.moving_objects or {}).items()}
    if normalize_name(name) in wanted:
        return str(wanted[normalize_name(name)])
    return name if major_body(name) else None


def stack_on_moving_object(
    quality_table: Table,
    aligned_dir: str | Path,
    stack_dir: str | Path,
    *,
    name: str,
    target_id: str,
    settings: StackSettings,
    log: Callable[[str], None] = print,
) -> list[dict[str, object]]:
    """Second stack of a moving target: the frames aligned on the stars,
    shifted onto the object (:mod:`~ost_photometry.reduce.registration.moving_object`),
    stacked per camera and filter in ``<stack_dir>/on_object/``. With
    ``settings.moving_object_composite`` also composites with the star stacks
    already in ``stack_dir`` (``<stack_dir>/composite/``). Empty (with a
    warning) without an ephemeris; the star stack is not touched."""
    ephemeris_name = moving_object_for(name, settings)
    if ephemeris_name is None:
        return []
    files = [str(f) for f in quality_table["file"]]
    usable = (~np.asarray(quality_table["rejected"], dtype=bool)
              & np.asarray(quality_table["aligned"], dtype=bool))
    object_dir = Path(stack_dir) / "on_object"
    moved_dir = object_dir / "aligned_lights"
    written = set(align_on_moving_object(
        aligned_dir, [f for f, ok in zip(files, usable, strict=True) if ok], moved_dir,
        ephemeris_name,
    ))
    if not written:
        return []
    table = quality_table.copy()
    table["aligned"] = np.array([f in written for f in files], dtype=bool)
    rows = stack_aligned_frames(table, moved_dir, object_dir, name=name, target_id=target_id,
                                settings=settings, log=log)
    track = object_track([moved_dir / f for f in sorted(written)])
    for row in rows:
        mark_object_stack(row["path"], ephemeris_name, track)
        row["target_name"] = f"{name} (on {ephemeris_name})"
    log(f"Target {name}: {len(rows)} stack(s) on {ephemeris_name} written to {object_dir}")
    composites = []
    if settings.moving_object_composite:
        for row in rows:
            relative = Path(row["path"]).relative_to(object_dir)
            star_path = Path(stack_dir) / relative
            if not star_path.is_file():
                continue
            out = composite_stack(star_path, row["path"], Path(stack_dir) / "composite" / relative,
                                  indent=1)
            if out is not None:
                composites.append({**row, "path": str(out),
                                   "target_name": f"{name} (composite on {ephemeris_name})"})
        if composites:
            log(f"Target {name}: {len(composites)} composite(s) written to "
                f"{Path(stack_dir) / 'composite'}")
    if not settings.keep_aligned_lights:
        shutil.rmtree(moved_dir, ignore_errors=True)
    return rows + composites


def _selected_targets(plan: Mapping, wanted: Sequence[str] | None) -> list[tuple[str, dict]]:
    targets = []
    keys = {normalize_name(w) for w in wanted} if wanted else None
    for tid, info in (plan.get("targets") or {}).items():
        if not info.get("stack", True):
            continue
        if keys is not None and normalize_name(tid) not in keys and normalize_name(
            info.get("name")
        ) not in keys:
            continue
        targets.append((tid, dict(info)))
    return targets


def remove_aligned_originals(originals: Mapping[str, str | Path], aligned_dir: str | Path) -> int:
    """Delete the reduced frames whose aligned copy is kept.

    ``originals`` maps the frame names in ``aligned_dir`` to the reduced
    files they were made from. Returns the number removed; frames without
    an aligned copy (alignment failed, rejected) are kept.
    """
    aligned_dir = Path(aligned_dir)
    removed = 0
    for name, original in originals.items():
        original = Path(original)
        if (aligned_dir / name).is_file() and original.is_file():
            original.unlink()
            removed += 1
    return removed


def _reference_file(table: Table) -> str | None:
    """Sharpest kept frame of the camera with the finest pixel scale."""
    if len(table) == 0:
        return None
    kept = ~np.asarray(table["rejected"], dtype=bool)
    fwhm = np.asarray(table["fwhm_px"], dtype=float)
    scale = np.asarray(table["pixel_scale"], dtype=float)
    cameras = np.asarray(table["camera"]).astype(str)
    candidates = np.flatnonzero(kept & np.isfinite(fwhm))
    if candidates.size == 0:
        candidates = np.flatnonzero(kept) if np.any(kept) else np.arange(len(table))
        return str(table["file"][candidates[0]])
    per_camera = {}
    for cam in set(cameras[candidates]):
        values = scale[candidates][cameras[candidates] == cam]
        values = values[np.isfinite(values)]
        per_camera[cam] = float(np.median(values)) if values.size else math.inf
    finest = min(per_camera, key=per_camera.get)
    pool = candidates[cameras[candidates] == finest]
    return str(table["file"][rank_frames(table, pool, key="fwhm_px")[0]])


def combine_camera_stacks(
    paths: Sequence[str | Path], out_path: str | Path, *, cameras: Sequence[str]
) -> Path:
    """Noise-weighted average of per-camera stacks that share one pixel grid.

    Weights are the inverse median variance of each stack (from its
    uncertainty extension, else a robust pixel scatter).
    """
    ccds = [CCDData.read(p) for p in paths]
    weights = []
    for ccd in ccds:
        if ccd.uncertainty is not None:
            var = float(np.nanmedian(np.asarray(ccd.uncertainty.array, dtype=float) ** 2))
        else:
            data = np.asarray(ccd.data, dtype=float)
            var = (1.4826 * float(np.nanmedian(np.abs(data - np.nanmedian(data))))) ** 2
        weights.append(1.0 / var if var > 0 and math.isfinite(var) else 1.0)
    weights = np.asarray(weights) / np.mean(weights)
    combined = weighted_average_combine(ccds, weights, sigma_clip=False)
    combined.meta = ccds[0].meta.copy()
    combined.meta["EXPTIME"] = float(sum(float(c.meta.get("EXPTIME", 0.0)) for c in ccds))
    combined.meta["N-IMAGES"] = int(sum(int(c.meta.get("N-IMAGES", 1)) for c in ccds))
    read_noise, saturation = stack_noise_values(
        [c.meta for c in ccds], weights, rate_images=combined.unit == u.electron / u.s,
        total_exptime=combined.meta["EXPTIME"],
    )
    for key in (READ_NOISE_KEY, SATURATION_KEY):
        if key in combined.meta:
            del combined.meta[key]
    write_noise_header(combined.meta, read_noise, saturation)
    if not all(cosmics_identified(c.meta) for c in ccds):
        clear_cosmics_identified(combined.meta)
    combined.meta["NCAMERAS"] = (len(ccds), "Cameras combined")
    combined.meta["CAMERAS"] = (",".join(cameras)[:68], "Cameras combined")
    combined.meta.add_history(
        "Noise-weighted camera combination: "
        + ", ".join(f"{c}={w:.2f}" for c, w in zip(cameras, weights, strict=True))
    )
    cast_like(combined, ccds[0])
    out_path = Path(out_path)
    combined.write(out_path, overwrite=True)
    return out_path


def stack_aligned_frames(
    quality_table: Table,
    aligned_dir: str | Path,
    stack_dir: str | Path,
    *,
    name: str,
    target_id: str,
    settings: StackSettings,
    log: Callable[[str], None] = print,
) -> list[dict[str, object]]:
    """Stack the kept, aligned frames of one target per camera and filter.

    ``quality_table`` needs ``file``, ``filter``, ``camera``, ``rejected``,
    ``aligned`` and ``stack_weight``. Writes
    ``<stack_dir>/<camera>/combined_filter_<F>.fit`` (and the camera
    combination) and returns the summary rows.
    """
    aligned_dir, target_dir = Path(aligned_dir), Path(stack_dir)
    summary: list[dict[str, object]] = []
    camera_stacks: dict[str, list[tuple[str, Path]]] = {}
    kept = ~np.asarray(quality_table["rejected"], dtype=bool)
    aligned = np.asarray(quality_table["aligned"], dtype=bool)
    files = [str(f) for f in quality_table["file"]]
    cams = np.asarray(quality_table["camera"]).astype(str)
    filters = [filter_name({"filter": f}) for f in quality_table["filter"]]
    for cam in dict.fromkeys(cams):
        for filt in dict.fromkeys(filters):
            idx = [i for i in range(len(files))
                   if cams[i] == cam and filters[i] == filt and kept[i] and aligned[i]
                   and (aligned_dir / files[i]).is_file()]
            if not idx:
                continue
            if len(idx) < settings.min_frames and not settings.stack_below_min_frames:
                log(f"Target {name}, {cam} {filt}: only {len(idx)} frame(s) "
                    f"(min_frames={settings.min_frames}), not stacked.")
                continue
            paths = [str(aligned_dir / files[i]) for i in idx]
            weights = None
            if settings.stack_weighting != "none":
                weights = np.asarray(quality_table["stack_weight"], dtype=float)[idx]
                weights = np.where(np.isfinite(weights), weights, 1.0)
            subset = quality_table[cams == cam]
            meta = stack_meta_for_filter(subset, str(quality_table["filter"][idx[0]]),
                                         weighting=settings.stack_weighting, stacked_files=paths)
            cam_dir = target_dir / cam
            cam_dir.mkdir(parents=True, exist_ok=True)
            file_name = stack_filter_images(
                paths, settings.stack_method, settings.dtype,
                str(quality_table["filter"][idx[0]]), cam_dir, name,
                weights=weights, stack_meta=meta, background=settings.stack_background,
            )
            stack_path = cam_dir / file_name
            with fits.open(stack_path, mode="update") as hdul:
                hdul[0].header["TARGETID"] = (target_id[:68], "Target id (pipeline)")
                hdul[0].header["CAMERA"] = (cam[:68], "Camera id (pipeline)")
                hdul.flush()
            header = fits.getheader(stack_path)
            camera_stacks.setdefault(filt, []).append((cam, stack_path))
            summary.append({
                "target_id": target_id, "target_name": name, "camera": cam, "filter": filt,
                "n_images": int(header.get("N-IMAGES", len(paths))),
                "exposure_s": float(header.get("EXPTIME", float("nan"))),
                "fwhm_median_px": float(header.get("FWHMMED", float("nan"))),
                "path": str(stack_path),
            })

    if settings.camera_combination == "combine":
        for filt, stacks in camera_stacks.items():
            out_path = target_dir / f"combined_filter_{safe_name(filt)}.fit"
            if len(stacks) == 1:
                shutil.copyfile(stacks[0][1], out_path)
            else:
                combine_camera_stacks([p for _, p in stacks], out_path,
                                      cameras=[c for c, _ in stacks])
            header = fits.getheader(out_path)
            summary.append({
                "target_id": target_id, "target_name": name, "camera": "combined",
                "filter": filt, "n_images": int(header.get("N-IMAGES", 0)),
                "exposure_s": float(header.get("EXPTIME", float("nan"))),
                "fwhm_median_px": float("nan"), "path": str(out_path),
            })
    return summary


def add_pointing_hints(directory: str | Path, ra_deg: object, dec_deg: object) -> int:
    """Frames in ``directory`` without a pointing (OBJCTRA/OBJCTDEC, RA/DEC
    or WCS) get ``ra_deg`` / ``dec_deg`` (the target position) as
    OBJCTRA/OBJCTDEC: ASTAP then searches 3 degrees around it instead of
    solving blind (minutes per frame, often in vain for a small field).
    Returns the number of frames changed."""
    from astropy.coordinates import SkyCoord

    try:
        ra, dec = float(ra_deg), float(dec_deg)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if not (math.isfinite(ra) and math.isfinite(dec)):
        return 0
    position = SkyCoord(ra, dec, unit="deg")
    with warnings.catch_warnings():
        #   numpy >= 2.5 inside astropy's vectorised angle formatting: harmless
        warnings.filterwarnings("ignore", message="invalid value encountered in do_format")
        ra_text = position.ra.to_string(unit=u.hourangle, sep=" ", precision=2, pad=True)
        dec_text = position.dec.to_string(unit=u.deg, sep=" ", precision=1, alwayssign=True,
                                          pad=True)
    changed = 0
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() not in (".fit", ".fits", ".fts"):
            continue
        with fits.open(update_path(path), mode="update") as hdul:
            header = hdul[0].header
            if pointing_from_header(header) is not None:
                continue
            header["OBJCTRA"] = (ra_text, "Target position (pipeline): ASTAP search centre")
            header["OBJCTDEC"] = (dec_text, "Target position (pipeline): ASTAP search centre")
            changed += 1
    return changed


def stack_target(
    target_id: str,
    info: Mapping[str, object],
    frames: Table,
    reduced_paths: Mapping[str, str],
    out_dir: str | Path,
    settings: StackSettings,
    *,
    log: Callable[[str], None] = print,
) -> list[dict[str, object]]:
    """Select, register and stack all reduced lights of one target."""
    name = str(info.get("name") or target_id)
    target_dir = Path(out_dir) / "stacks" / safe_name(name)
    light_dir = target_dir / "light"
    if light_dir.exists():
        shutil.rmtree(light_dir)
    light_dir.mkdir(parents=True)

    file_rows: dict[str, dict] = {}
    originals: dict[str, Path] = {}
    for row in frames:
        row = dict(zip(frames.colnames, row, strict=True))
        if str(row.get("target_id")) != target_id:
            continue
        path = reduced_paths.get(str(row["frame_id"]))
        if not path or not Path(path).is_file():
            continue
        link = light_dir / Path(path).name
        link.symlink_to(Path(path).resolve())
        file_rows[link.name] = row
        originals[link.name] = Path(path).resolve()
    if not file_rows:
        log(f"Target {name}: no reduced frames.")
        return []
    hinted = add_pointing_hints(light_dir, info.get("ra"), info.get("dec"))
    if hinted:
        log(f"Target {name}: {hinted} frame(s) without a pointing in the header get the target "
            "position as the ASTAP search centre")

    quality_table = measure_directory_quality(
        light_dir, image_type_list=LIGHT_TYPES,
        n_cores_multiprocessing=settings.n_cores_multiprocessing,
    )
    quality_table["camera"] = np.array(
        [camera_id(file_rows.get(str(f), {})) for f in quality_table["file"]], dtype=str
    )
    group_columns = ("camera", "filter")
    write_quality_to_headers(quality_table, light_dir)
    selection = FrameSelection.from_mapping(settings.frame_selection)
    mark_selection(quality_table, selection, group_columns=group_columns)
    reference = _reference_file(quality_table)
    mark_reference_frames(quality_table, {GLOBAL_REFERENCE_KEY: reference} if reference else {})
    if not settings.align_rejected:
        move_rejected_frames(quality_table, light_dir, target_dir / "rejected_lights")
    quality_table["stack_weight"] = stack_weights(
        quality_table, settings.stack_weighting, group_columns=group_columns
    )
    write_weights_to_headers(quality_table, light_dir)

    result = registration.align_images(
        light_dir, target_dir, LIGHT_TYPES, shift_method=settings.shift_method,
        n_cores_multiprocessing=settings.n_cores_multiprocessing,
        image_output_directory="aligned_lights", align_filter_wise=False,
        reference_file_names={GLOBAL_REFERENCE_KEY: reference} if reference else None,
        wcs_method=settings.wcs_method, instrument=None,
    )
    merge_alignment_result(quality_table, result)
    write_quality_table(quality_table, target_dir / "frame_quality.ecsv")
    plot_frame_quality(quality_table, target_dir, selection=selection, blocking=True)

    aligned_dir = target_dir / "aligned_lights"
    summary = stack_aligned_frames(quality_table, aligned_dir, target_dir, name=name,
                                   target_id=target_id, settings=settings, log=log)
    summary += stack_on_moving_object(quality_table, aligned_dir, target_dir, name=name,
                                      target_id=target_id, settings=settings, log=log)
    if not settings.keep_aligned_lights:
        shutil.rmtree(aligned_dir, ignore_errors=True)
    elif not settings.keep_reduced_lights:
        removed = remove_aligned_originals(originals, aligned_dir)
        if removed:
            log(f"Target {name}: {removed} reduced frame(s) removed, aligned copies kept "
                f"in {aligned_dir}")
    log(f"Target {name}: {len(summary)} stack(s) written to {target_dir}")
    return summary


def stack_planned(
    plan: Mapping,
    frames: Table,
    reduction_report: Table,
    out_dir: str | Path,
    settings: StackSettings | None = None,
    *,
    targets: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Table:
    """Stack every target of the plan (``stack: true``), optionally only ``targets``.

    Writes ``<out>/stacks/<target>/<camera>/combined_filter_<F>.fit`` and the
    overview ``<out>/stacks/summary.ecsv``, which is also returned.
    """
    settings = settings or StackSettings()
    _check_stack_settings(settings)
    reduced = {str(fid): str(path) for fid, status, path in zip(
        reduction_report["frame_id"], reduction_report["status"],
        reduction_report["reduced_path"], strict=True) if str(status) == "reduced"}
    rows: list[dict[str, object]] = []
    for target_id, info in _selected_targets(plan, targets):
        rows.extend(stack_target(target_id, info, frames, reduced, out_dir, settings, log=log))
    return _write_summary(rows, Path(out_dir) / "stacks" / "summary.ecsv")


def _write_summary(rows: Sequence[Mapping[str, object]], path: Path) -> Table:
    names = ("target_id", "target_name", "camera", "filter", "n_images", "exposure_s",
             "fwhm_median_px", "path")
    summary = Table(rows=[[r[n] for n in names] for r in rows], names=names) if rows else Table(
        names=names, dtype=(str, str, str, str, int, float, float, str))
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.write(path, format="ascii.ecsv", overwrite=True)
    return summary


def restack_target(
    target_id: str,
    info: Mapping[str, object],
    out_dir: str | Path,
    restack_dir: str | Path,
    settings: StackSettings,
    *,
    log: Callable[[str], None] = print,
) -> list[dict[str, object]]:
    """Re-stack the registered frames of one target with a new selection / weighting.

    Reads ``<out>/stacks/<target>/frame_quality.ecsv`` and the frames in
    ``aligned_lights/`` (kept by :func:`stack_target` with
    ``keep_aligned_lights``); writes stacks, quality table and QC plots to
    ``<restack_dir>/<target>/``. Nothing is registered again, and frames are
    only excluded, never moved. Frames rejected in step 3 are available only
    if they were registered then (``align_rejected``).
    """
    name = str(info.get("name") or target_id)
    target_dir = Path(out_dir) / "stacks" / safe_name(name)
    aligned_dir = target_dir / "aligned_lights"
    table_path = target_dir / "frame_quality.ecsv"
    if not table_path.is_file() or not aligned_dir.is_dir():
        log(f"Target {name}: no {table_path.name} / aligned_lights in {target_dir} "
            "(run the stacking with keep_aligned_lights first), skipped.")
        return []
    table = read_quality_table(table_path)
    present = {p.name for p in aligned_dir.iterdir() if p.is_file()}
    table = table[np.array([str(f) in present for f in table["file"]], dtype=bool)]
    if len(table) == 0:
        log(f"Target {name}: no registered frames in {aligned_dir}, skipped.")
        return []
    if "camera" not in table.colnames:
        table["camera"] = np.array(["camera"] * len(table), dtype=str)
    group_columns = ("camera", "filter")
    table["rejected"] = np.zeros(len(table), dtype=bool)
    set_string_column(table, "reject_reason", [""] * len(table))
    table["aligned"] = np.ones(len(table), dtype=bool)
    selection = FrameSelection.from_mapping(settings.frame_selection)
    mark_selection(table, selection, group_columns=group_columns)
    table["stack_weight"] = stack_weights(table, settings.stack_weighting,
                                          group_columns=group_columns)
    new_dir = Path(restack_dir) / safe_name(name)
    write_quality_table(table, new_dir / "frame_quality.ecsv")
    plot_frame_quality(table, new_dir, selection=selection, blocking=True)
    n_kept = int(np.count_nonzero(~np.asarray(table["rejected"], dtype=bool)))
    log(f"Target {name}: {n_kept} of {len(table)} registered frames kept "
        f"({selection.describe()}; weighting {settings.stack_weighting})")
    rows = stack_aligned_frames(table, aligned_dir, new_dir, name=name, target_id=target_id,
                                settings=settings, log=log)
    rows += stack_on_moving_object(table, aligned_dir, new_dir, name=name, target_id=target_id,
                                   settings=settings, log=log)
    log(f"Target {name}: {len(rows)} stack(s) written to {new_dir}")
    return rows


def restack_planned(
    plan: Mapping,
    out_dir: str | Path,
    restack_dir: str | Path,
    settings: StackSettings | None = None,
    *,
    targets: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Table:
    """Re-stack every target of the plan from its registered frames.

    Writes ``<restack_dir>/<target>/...`` and ``<restack_dir>/summary.ecsv``
    (also returned). See :func:`restack_target`.
    """
    settings = settings or StackSettings()
    _check_stack_settings(settings)
    rows: list[dict[str, object]] = []
    for target_id, info in _selected_targets(plan, targets):
        rows.extend(restack_target(target_id, info, out_dir, restack_dir, settings, log=log))
    return _write_summary(rows, Path(restack_dir) / "summary.ecsv")


__all__ = [
    "CAMERA_COMBINATIONS",
    "StackSettings",
    "combine_camera_stacks",
    "restack_planned",
    "restack_target",
    "stack_aligned_frames",
    "stack_planned",
    "stack_target",
]
