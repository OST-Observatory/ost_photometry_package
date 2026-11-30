"""Frames processed by other software (float among integer raw frames)."""

from __future__ import annotations

from astropy.table import Table

from ost_photometry.reduce.grouping.plan import processed_frames
from ost_photometry.reduce.workflow.groups import _without_processed_frames


def _frames(rows):
    names = ("file_name", "bitpix", "instrume", "xbinning", "ybinning", "readoutm", "gain", "offset")
    return Table(rows=rows, names=names)


def test_float_frames_among_integer_raw_frames_are_processed():
    """Uranus: Fitswork master darks (BITPIX -32) uploaded as darks next to the
    16-bit raw darks; two of them were even classified as lights."""
    qhy = ("QHY600M", 2, 2, "Normal", 0, 0)
    sbig = ("SBIG STF-8300", 1, 1, "", -1, -1)
    table = _frames([
        ("dark-0001_600s.fit", 16, *qhy),
        ("Masterdark_600s.fit", -32, *qhy),
        ("Masterdark_1p7s.fit", -32, *qhy),
        ("not-downloaded.fit", 0, *qhy),
        ("float-raw-only.fit", -32, *sbig),  # a setup with float frames only: raw
    ])
    assert list(processed_frames(table)) == [False, True, True, False, False]
    assert not processed_frames(table[:0]).any()


def test_masters_leave_processed_frames_out():
    rows = [{"file_name": "dark-0001_600s.fit", "bitpix": 16},
            {"file_name": "Masterdark_600s.fit", "bitpix": -32},
            {"file_name": "dark-0002_600s.fit", "bitpix": 16}]
    kept, dropped = _without_processed_frames(rows)
    assert [r["file_name"] for r in kept] == ["dark-0001_600s.fit", "dark-0002_600s.fit"]
    assert [r["file_name"] for r in dropped] == ["Masterdark_600s.fit"]
    float_only = [{"file_name": "a.fit", "bitpix": -32}, {"file_name": "b.fit", "bitpix": -32}]
    assert _without_processed_frames(float_only) == (float_only, [])
    assert _without_processed_frames([]) == ([], [])
