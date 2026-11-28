"""Header updates of frames linked into a stack directory keep the links."""

from __future__ import annotations

import os
import time

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ost_photometry.fits_headers import FRAME_REJECT_REASON_KEY, FRAME_REJECTED_KEY
from ost_photometry.reduce.quality import (
    _update_primary_header,
    move_rejected_frames,
    write_weights_to_headers,
)
from ost_photometry.reduce.workflow.combine import add_pointing_hints
from ost_photometry.wcs import _remove_astap_side_files


def _linked_frame(tmp_path, name="f.fit"):
    reduced = tmp_path / "reduced"
    light = tmp_path / "light"
    reduced.mkdir(exist_ok=True)
    light.mkdir(exist_ok=True)
    fits.writeto(reduced / name, np.zeros((64, 64), dtype=np.float32))
    (light / name).symlink_to(reduced / name)
    return reduced / name, light / name


def test_growing_header_through_a_link_keeps_the_link(tmp_path):
    """astropy rewrites a file whose header grows: through the link that left
    a full copy in place of it (58 GB of copies in a stack directory)."""
    target, link = _linked_frame(tmp_path)
    cards = {f"QC{i:04d}": (float(i), "quality value") for i in range(80)}  # > 1 FITS block
    _update_primary_header(link, cards)
    assert link.is_symlink() and fits.getheader(target)["QC0079"] == 79.0

    assert write_weights_to_headers(Table({"file": ["f.fit"], "stack_weight": [1.2]}), link.parent) == 1
    assert add_pointing_hints(link.parent, 359.33, 56.72) == 1
    assert link.is_symlink()
    header = fits.getheader(target)
    assert header["FRMWGHT"] == 1.2 and "OBJCTRA" in header


def test_rejected_frames_move_as_links(tmp_path):
    target, link = _linked_frame(tmp_path)
    table = Table({"file": ["f.fit"], "rejected": [True], "reject_reason": ["fwhm 9.1 > 6.0"]})
    (moved,) = move_rejected_frames(table, link.parent, tmp_path / "rejected")
    assert moved.is_symlink() and os.path.samefile(moved, target)
    assert not link.exists()
    header = fits.getheader(target)
    assert header[FRAME_REJECTED_KEY] and "fwhm" in header[FRAME_REJECT_REASON_KEY]


def test_astap_side_files_are_removed(tmp_path):
    image = tmp_path / "frame_astap_x1.fit"
    image.write_bytes(b"")
    for suffix in (".bak", ".ini", ".wcs"):
        image.with_suffix(suffix).write_bytes(b"x")
    _remove_astap_side_files(image)
    assert not any(image.with_suffix(s).exists() for s in (".bak", ".ini", ".wcs"))

    #   solved in place: only files written by this run
    old = tmp_path / "frame.ini"
    old.write_text("someone else's")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    started = time.time()
    (tmp_path / "frame.bak").write_bytes(b"x")
    _remove_astap_side_files(tmp_path / "frame.fit", since=started)
    assert old.exists() and not (tmp_path / "frame.bak").exists()
