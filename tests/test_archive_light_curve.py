"""Per-filter light-curve series from the registered frames of the archive pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from ost_photometry.archive.light_curve import (
    list_targets,
    night_of,
    prepare_light_curve_series,
    select_series_frames,
    series_lines,
    target_directory,
)
from ost_photometry.reduce.frame_selection import write_quality_table


def _target(tmp_path, rows):
    """``stacks/<target>`` with frame_quality.ecsv and (empty) registered frames."""
    target_dir = target_directory(tmp_path, "SZ Lyn")
    aligned = target_dir / "aligned_lights"
    aligned.mkdir(parents=True)
    table = Table(rows=rows, names=("file", "filter", "camera", "jd", "aligned", "status", "rejected"))
    table["exptime"] = 30.0
    table["fwhm_px"] = 3.0
    for f, ok in zip(table["file"], table["aligned"], strict=True):
        if ok:
            (aligned / f).write_bytes(b"")
    write_quality_table(table, target_dir / "frame_quality.ecsv")
    return target_dir


def _rows():
    rows = []
    for k in range(12):  # V: 12 frames, two nights, two cameras
        rows.append((f"v{k:02d}.fit", "V", "qhy600m" if k < 8 else "st-8",
                     2459000.6 + (k // 6) + 0.01 * k, True, "ok", False))
    for k in range(12):  # B: two not usable, one rejected
        status = "no_stars" if k == 0 else "ok"
        rows.append((f"b{k:02d}.fit", "B", "qhy600m", 2459000.61 + 0.01 * k, k != 1, status, k == 2))
    for k in range(3):  # R: too few
        rows.append((f"r{k:02d}.fit", "R", "qhy600m", 2459000.7, True, "ok", False))
    for k in range(15):  # Halpha: narrow band
        rows.append((f"h{k:02d}.fit", "Halpha", "qhy600m", 2459000.7, True, "ok", False))
    return rows


def test_frame_selection_per_filter(tmp_path):
    target_dir = _target(tmp_path, _rows())
    from ost_photometry.reduce.frame_selection import read_quality_table

    quality = read_quality_table(target_dir / "frame_quality.ecsv")
    selected, left_out = select_series_frames(quality, target_dir / "aligned_lights", min_frames=5)
    assert list(selected) == ["B", "V"]  # photometric order
    assert len(selected["V"]) == 12
    # B: no stars, not registered, rejected -> 9
    assert len(selected["B"]) == 9
    assert "min_frames" in left_out["R"] and "narrow band" in left_out["Halpha"]

    selected, _ = select_series_frames(quality, target_dir / "aligned_lights", min_frames=5,
                                       include_rejected=True, exclude_cameras=["st-8"])
    assert len(selected["B"]) == 10 and len(selected["V"]) == 8
    selected, left_out = select_series_frames(quality, target_dir / "aligned_lights",
                                              filters=["Halpha", "I"], min_frames=5)
    assert list(selected) == ["Halpha"] and left_out == {"I": "no frames of this filter"}


def test_clear_only_is_taken_with_a_note(tmp_path):
    rows = [(f"c{k:02d}.fit", "Clear", "qhy600m", 2459000.6 + 0.01 * k, True, "ok", False)
            for k in range(12)]
    rows += [(f"h{k:02d}.fit", "Halpha", "qhy600m", 2459000.7, True, "ok", False) for k in range(12)]
    target_dir = _target(tmp_path, rows)
    series, left_out = prepare_light_curve_series(target_dir, tmp_path / "frames", min_frames=5)
    assert [s.filter for s in series] == ["Clear"] and len(series[0].files) == 12
    assert "Clear" not in left_out and "narrow band" in left_out["Halpha"]  # not unfiltered
    assert any("relative flux" in line for line in series_lines(series, left_out))
    # with a broadband filter, Clear stays out unless named
    rows += [(f"v{k:02d}.fit", "V", "qhy600m", 2459000.6, True, "ok", False) for k in range(12)]
    target_dir = _target(tmp_path / "b", rows)
    series, left_out = prepare_light_curve_series(target_dir, tmp_path / "b" / "frames", min_frames=5)
    assert [s.filter for s in series] == ["V"] and "Clear" in left_out


def test_series_links_summary_and_rerun(tmp_path):
    target_dir = _target(tmp_path, _rows())
    series_dir = tmp_path / "light_curve" / "frames"
    series, left_out = prepare_light_curve_series(target_dir, series_dir, min_frames=5)
    v = next(s for s in series if s.filter == "V")
    assert v.n_nights == 2 and v.cameras == {"qhy600m": 8, "st-8": 4}
    links = sorted(p.name for p in (series_dir / "V").iterdir())
    assert len(links) == 12 and all((series_dir / "V" / n).is_symlink() for n in links)
    assert (series_dir / "V" / links[0]).resolve() == (target_dir / "aligned_lights" / links[0]).resolve()
    summary = Table.read(series_dir / "series_summary.ecsv")
    assert len(summary) == 21 and set(summary["filter"]) == {"B", "V"}
    lines = series_lines(series, left_out)
    assert lines[1].startswith("V: 12 frames in 2 night(s), 2020-") and "st-8 4" in lines[1]
    assert any(line.startswith("Halpha: left out") for line in lines)

    # a second run with other cameras replaces the links
    prepare_light_curve_series(target_dir, series_dir, min_frames=3, cameras=["st-8"])
    assert len(list((series_dir / "V").iterdir())) == 4
    assert not (series_dir / "B").exists()  # no st-8 frames in B: old links gone
    # real files in a series directory are never deleted
    (series_dir / "V" / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        prepare_light_curve_series(target_dir, series_dir, min_frames=5)


def test_targets_and_nights(tmp_path):
    _target(tmp_path, _rows())
    (tmp_path / "stacks" / "empty").mkdir()
    assert list_targets(tmp_path) == ["SZ_Lyn"]
    assert list_targets(tmp_path / "missing") == []
    with pytest.raises(FileNotFoundError):
        prepare_light_curve_series(tmp_path / "stacks" / "empty", tmp_path / "x")
    # noon to noon UT: evening and morning of one European night share a label
    assert night_of([2459000.6, 2459000.9, 2459001.2])[0] == night_of([2459000.95])[0]
    assert night_of([2459001.6])[0] == night_of([2459000.6])[0] + 1
    assert np.issubdtype(night_of([1.0]).dtype, np.integer)
