"""Light curves of an archive object: from the registered frames of the
archive pipeline to the per-filter input of the photometry pipeline.

The archive pipeline (fetch, group, reduce, register; ``stack_planned``
with ``keep_aligned_lights``) leaves every registered light of a target in
``<output>/stacks/<target>/aligned_lights/`` on one pixel grid, all nights,
cameras and filters together, and its quality in ``frame_quality.ecsv``.
:func:`prepare_light_curve_series` links them per filter into
``<series_dir>/<filter>/`` for ``Observation.run_pipeline(...,
extraction_mode="multi")``. One series per filter over all cameras: the
per-image calibration against the catalog (with colour term) and the
differential product take out camera differences.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.table import Table

from .cache import safe_name

#: Order of the filters in summaries and in the photometry run (the first
#: two make the colour of the light-curve step). Others follow by name.
FILTER_ORDER: tuple[str, ...] = ("U", "B", "V", "R", "I", "u", "g", "r", "i", "z")

#: Filters a light curve is usually not made in (narrow band, unfiltered
#: colour cameras); they are skipped unless asked for.
DEFAULT_SKIP_FILTERS: tuple[str, ...] = (
    "Halpha", "Hbeta", "OIII", "SII", "NII", "L", "Lum", "Clear", "RGB", "OSC",
)


def is_unfiltered(name: str) -> bool:
    """Clear / luminance / no filter: broadband without a catalog band."""
    from ..analyze.post_processing.magnitude_systems import UNCALIBRATED_BROADBAND_ALIASES

    return str(name).strip().lower() in UNCALIBRATED_BROADBAND_ALIASES


@dataclass
class FilterSeries:
    """The frames of one filter that enter the light curve."""

    filter: str
    directory: Path
    files: list[str]
    n_nights: int
    cameras: dict[str, int] = field(default_factory=dict)
    jd_first: float = float("nan")
    jd_last: float = float("nan")


def target_directory(output_dir: str | Path, target: str) -> Path:
    """``<output>/stacks/<target>`` of the archive pipeline (safe name)."""
    return Path(output_dir).expanduser() / "stacks" / safe_name(target)


def list_targets(output_dir: str | Path) -> list[str]:
    """Targets with registered frames (``aligned_lights`` and quality table)."""
    stacks = Path(output_dir).expanduser() / "stacks"
    if not stacks.is_dir():
        return []
    return sorted(
        d.name for d in stacks.iterdir()
        if (d / "aligned_lights").is_dir() and (d / "frame_quality.ecsv").is_file()
    )


def _filter_key(name: str) -> tuple[int, str]:
    return (FILTER_ORDER.index(name) if name in FILTER_ORDER else len(FILTER_ORDER), name)


def night_of(jd) -> np.ndarray:
    """Integer night label: a JD day runs from noon to noon UT, so one
    European night has one label."""
    return np.floor(np.asarray(jd, dtype=float)).astype(np.int64)


def select_series_frames(
    quality: Table,
    aligned_dir: str | Path,
    *,
    filters: Sequence[str] | None = None,
    skip_filters: Sequence[str] = DEFAULT_SKIP_FILTERS,
    cameras: Sequence[str] | None = None,
    exclude_cameras: Sequence[str] = (),
    include_rejected: bool = False,
    min_frames: int = 10,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Rows of ``quality`` per filter that enter the light curve.

    A frame enters when it was registered (``aligned``, file present in
    ``aligned_dir``), its quality status is ``ok`` (stars found), it was not
    rejected by the stack selection (unless ``include_rejected``; rejected
    frames are only registered with ``align_rejected``), and its camera is
    wanted. Filters in ``skip_filters`` are left out unless named in
    ``filters``; filters with fewer than ``min_frames`` frames are left
    out. Without ``filters`` and without any other usable filter, the
    unfiltered frames (Clear / L, :func:`is_unfiltered`) are taken. Returns the row indices per filter and the reason per left-out
    filter.
    """
    aligned_dir = Path(aligned_dir)
    n = len(quality)

    def col(name, default):
        return np.asarray(quality[name]) if name in quality.colnames else np.full(n, default)

    files = col("file", "").astype(str)
    filt = col("filter", "").astype(str)
    camera = col("camera", "").astype(str)
    ok = col("aligned", False).astype(bool)
    ok &= col("status", "ok").astype(str) == "ok"
    if not include_rejected:
        ok &= ~col("rejected", False).astype(bool)
    if cameras:
        ok &= np.isin(camera, list(cameras))
    if exclude_cameras:
        ok &= ~np.isin(camera, list(exclude_cameras))
    ok &= np.array([(aligned_dir / f).is_file() for f in files], dtype=bool)

    wanted = None if filters is None else [str(f) for f in filters]
    selected: dict[str, np.ndarray] = {}
    left_out: dict[str, str] = {}
    for name in sorted(set(filt) - {""}, key=_filter_key):
        if wanted is not None and name not in wanted:
            continue
        if wanted is None and name in skip_filters:
            left_out[name] = "narrow band / unfiltered (name it in filters to use it)"
            continue
        idx = np.flatnonzero(ok & (filt == name))
        if idx.size < max(1, int(min_frames)):
            left_out[name] = f"{idx.size} usable frame(s) < min_frames = {min_frames}"
            continue
        selected[name] = idx
    #   Only unfiltered frames (Clear / L): take them rather than nothing
    if wanted is None and not selected:
        for name in sorted(left_out, key=_filter_key):
            if not is_unfiltered(name):
                continue
            idx = np.flatnonzero(ok & (filt == name))
            if idx.size >= max(1, int(min_frames)):
                selected[name] = idx
                del left_out[name]
    for name in wanted or []:
        if name not in selected and name not in left_out:
            left_out[name] = "no frames of this filter"
    return selected, left_out


def _clear_links(directory: Path) -> None:
    """Remove the links of an earlier run; refuse to touch real files."""
    if not directory.exists():
        return
    real = [p.name for p in directory.iterdir() if not p.is_symlink()]
    if real:
        raise FileExistsError(
            f"{directory} holds files that are not links of an earlier series "
            f"({', '.join(real[:3])}{' ...' if len(real) > 3 else ''}); choose another series_dir."
        )
    for p in directory.iterdir():
        p.unlink()


def prepare_light_curve_series(
    target_dir: str | Path,
    series_dir: str | Path,
    **selection,
) -> tuple[list[FilterSeries], dict[str, str]]:
    """Link the registered frames of a target per filter into ``series_dir``.

    ``target_dir`` is ``<output>/stacks/<target>`` of the archive pipeline
    (:func:`target_directory`); ``selection`` goes to
    :func:`select_series_frames`. Writes ``<series_dir>/<filter>/`` (links
    to the registered frames; links of an earlier run are replaced) and
    ``<series_dir>/series_summary.ecsv`` (one row per frame: filter,
    camera, night, JD, exposure, FWHM). Returns the series in
    :data:`FILTER_ORDER` and the reasons for left-out filters.
    """
    from ..reduce.frame_selection import read_quality_table

    target_dir = Path(target_dir).expanduser()
    series_dir = Path(series_dir).expanduser()
    aligned_dir = target_dir / "aligned_lights"
    table_path = target_dir / "frame_quality.ecsv"
    if not table_path.is_file() or not aligned_dir.is_dir():
        raise FileNotFoundError(
            f"No frame_quality.ecsv / aligned_lights in {target_dir}: run the reduction "
            "and registration step with keep_aligned_lights = True first."
        )
    quality = read_quality_table(table_path)
    selected, left_out = select_series_frames(quality, aligned_dir, **selection)

    #   links of an earlier run, also of filters this run leaves out
    if series_dir.is_dir():
        for sub in series_dir.iterdir():
            if sub.is_dir() and not sub.is_symlink():
                _clear_links(sub)
                sub.rmdir()

    series: list[FilterSeries] = []
    rows = []
    jd_all = np.asarray(quality["jd"], dtype=float)
    cams = (np.asarray(quality["camera"]).astype(str) if "camera" in quality.colnames
            else np.full(len(quality), ""))
    for name, idx in selected.items():
        directory = series_dir / safe_name(name)
        directory.mkdir(parents=True, exist_ok=True)
        files = [str(quality["file"][i]) for i in idx]
        for f in files:
            (directory / f).symlink_to((aligned_dir / f).resolve())
        jd = jd_all[idx]
        nights = night_of(jd[np.isfinite(jd)])
        unique_cams, counts = np.unique(cams[idx], return_counts=True)
        series.append(FilterSeries(
            filter=name, directory=directory, files=files,
            n_nights=int(np.unique(nights).size),
            cameras={str(c): int(k) for c, k in zip(unique_cams, counts, strict=True)},
            jd_first=float(np.nanmin(jd)) if np.any(np.isfinite(jd)) else float("nan"),
            jd_last=float(np.nanmax(jd)) if np.any(np.isfinite(jd)) else float("nan"),
        ))
        for i in idx:
            rows.append((
                name, str(quality["file"][i]), str(cams[i]),
                int(night_of(jd_all[i])) if np.isfinite(jd_all[i]) else -1,
                float(jd_all[i]), float(quality["exptime"][i]), float(quality["fwhm_px"][i]),
                bool(quality["rejected"][i]),
            ))
    series_dir.mkdir(parents=True, exist_ok=True)
    summary = Table(
        rows=rows or None,
        names=("filter", "file", "camera", "night", "jd", "exptime", "fwhm_px", "rejected"),
        dtype=(str, str, str, np.int64, float, float, float, bool),
    )
    summary.write(series_dir / "series_summary.ecsv", format="ascii.ecsv", overwrite=True)
    return series, left_out


def series_lines(series: Sequence[FilterSeries], left_out: dict[str, str]) -> list[str]:
    """Terminal lines: frames, nights, cameras and time span per filter."""
    from astropy.time import Time

    lines = []
    for s in series:
        span = ""
        if np.isfinite(s.jd_first):
            first = Time(s.jd_first, format="jd").to_value("iso", subfmt="date")
            last = Time(s.jd_last, format="jd").to_value("iso", subfmt="date")
            span = f", {first} .. {last}"
        cams = ", ".join(f"{c or '?'} {k}" for c, k in s.cameras.items())
        lines.append(f"{s.filter}: {len(s.files)} frames in {s.n_nights} night(s){span} ({cams})")
        if is_unfiltered(s.filter):
            lines.append(f"{s.filter}: unfiltered, no catalog zero point: the light curve is "
                         "relative flux (differential to the ensemble)")
    for name, reason in left_out.items():
        lines.append(f"{name}: left out, {reason}")
    return lines


__all__ = [
    "DEFAULT_SKIP_FILTERS",
    "FILTER_ORDER",
    "FilterSeries",
    "is_unfiltered",
    "list_targets",
    "night_of",
    "prepare_light_curve_series",
    "select_series_frames",
    "series_lines",
    "target_directory",
]
