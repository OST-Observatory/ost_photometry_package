"""Calibration requests for OST_OCS (``reduce.grouping.requests``)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from astropy.table import Table

from ost_photometry.reduce.grouping.plan import MISSING_COLUMNS, uncertain_settings
from ost_photometry.reduce.grouping.requests import (
    REQUEST_FORMAT,
    calibration_requests,
    write_calibration_requests,
)

QHY = {"readoutm": "High Gain Mode 16BIT", "gain": 56, "offset": 25, "set_temp": -15.0}


def test_uncertain_settings():
    assert uncertain_settings(QHY, "qhy600m") == []
    # MaxIm DL: exposure-tab label instead of the driver mode; GAIN is the driver setting
    assert uncertain_settings({**QHY, "readoutm": "Normal"}, "qhy600m") == ["readout_mode"]
    # no READOUTM: unknown for a camera with modes, fine for one without
    assert uncertain_settings({**QHY, "readoutm": ""}, "qhy600m") == ["readout_mode"]
    assert uncertain_settings({**QHY, "readoutm": ""}, "asi2600mm") == []
    # only the measured sensor temperature
    assert uncertain_settings({**QHY, "set_temp": float("nan"), "ccd_temp": -14.8},
                              "qhy600m") == ["set_temp"]
    assert uncertain_settings({**QHY, "offset": None}, "qhy600m") == ["offset"]
    assert uncertain_settings({}, "unknown")[0] == "camera"


def _missing(*rows):
    table = Table(names=MISSING_COLUMNS,
                  dtype=(str, str, str, str, str, float, float, str, float, float, int, bool,
                         str, str, str, str))
    for row in rows:
        table.add_row(row)
    return table


ROWS = (
    ("dark", "qhy600m", "QHY600M", "CDK20", "3x3", 56.0, 25.0, "High Gain Mode 16BIT", -15.0,
     300.0, 20, True, "", "U02_a;U03_b", "no darks", "qhy600m|3x3|high_gain|g56|o25|t-15"),
    ("bias", "qhy600m", "QHY600M", "CDK20", "1x1", 0.0, 5.0, "Normal", float("nan"),
     0.0, 50, False, "readout_mode;set_temp", "U01_c", "no bias",
     "qhy600m|1x1|unknown|g0|o5|t-"),
    ("dark", "qhy600m", "QHY600M", "CDK20", "3x3", 56.0, 25.0, "High Gain Mode 16BIT", -15.0,
     0.125, 20, True, "", "MF_1", "darks for the flat exposures",
     "qhy600m|3x3|high_gain|g56|o25|t-15"),
)


def test_calibration_requests_fields():
    data = calibration_requests(_missing(*ROWS), workspace="ws", tool="test 1.0",
                                created=datetime(2026, 12, 18, 10, 15, tzinfo=UTC))
    assert data["format"] == REQUEST_FORMAT and data["schemaVersion"] == 1
    assert data["createdUtc"] == "2026-12-18T10:15:00Z"
    assert data["source"] == {"tool": "test 1.0", "workspace": "ws"}
    dark, bias, flat_dark = data["requests"]

    assert dark == {
        "id": "dark-qhy600m-3x3-high-gain-g56-o25-t-15-300s",
        "kind": "dark", "camera": "qhy600m", "instrume": "QHY600M", "binning": [3, 3],
        "readoutMode": "High Gain Mode 16BIT", "gain": 56, "offset": 25, "setTempC": -15.0,
        "exposureSeconds": 300.0, "frames": 20, "required": True, "uncertain": [],
        "reason": "no darks", "neededFor": ["U02_a", "U03_b"],
        "setupKey": "qhy600m|3x3|high_gain|g56|o25|t-15",
    }
    # placeholder mode -> null; unknown values null and listed as uncertain
    assert bias["readoutMode"] is None and bias["setTempC"] is None
    assert bias["uncertain"] == ["readoutMode", "setTempC"] and bias["gain"] == 0
    assert bias["exposureSeconds"] == 0.0 and bias["binning"] == [1, 1]
    assert flat_dark["id"].endswith("-0.125s") and flat_dark["exposureSeconds"] == 0.125
    ids = [r["id"] for r in data["requests"]]
    assert len(set(ids)) == len(ids)
    assert all(len(i) <= 120 and set(i) <= set("abcdefghijklmnopqrstuvwxyz0123456789._-")
               for i in ids)
    json.dumps(data, allow_nan=False)  # no NaN in the file


def test_calibration_requests_old_table_and_duplicate_ids():
    """ECSV files without column ``uncertain``: unknown values still marked."""
    table = _missing(ROWS[1], ROWS[1])
    table.remove_column("uncertain")
    first, second = calibration_requests(table)["requests"]
    assert first["readoutMode"] is None
    assert first["uncertain"] == ["readoutMode", "setTempC"]
    assert second["id"] == first["id"] + "-2"
    # no READOUTM: unknown for the QHY600M (selectable modes), fine for an ASI
    table["readout_mode"] = ""
    table["camera"] = ["qhy600m", "asi2600mm"]
    qhy, asi = calibration_requests(table)["requests"]
    assert qhy["uncertain"] == ["readoutMode", "setTempC"]
    assert asi["uncertain"] == ["setTempC"] and asi["readoutMode"] is None


def test_write_calibration_requests(tmp_path):
    path = tmp_path / "out" / "calibration_requests.json"
    data = write_calibration_requests(_missing(), path, tool="test")
    assert data["requests"] == []
    assert json.loads(path.read_text()) == data
    assert [p.name for p in path.parent.iterdir()] == ["calibration_requests.json"]
